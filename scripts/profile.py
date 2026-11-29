#!/usr/bin/env python3
"""Role D profiling script -- run by Role A on the benchmark machine.

Usage (run from the repo root after building bin/bench):
    python scripts/profile.py --round 1          # 26 Nov: radix_naive, merge_naive
    python scripts/profile.py --round 2          # 28 Nov: radix_opt, merge_opt
    python scripts/profile.py --round 3          # 29 Nov: all four + thrust
    python scripts/profile.py --only radix_naive --ncu-n 1048576   # ad hoc

Produces profiles/round<R>_<timestamp>.zip -- send that file back to Role D.

What it does for every target of the round:
  1. Nsight Systems: timeline + per-kernel time summary at n = --nsys-n (default 2^24)
  2. Nsight Compute: per-launch metrics at n = --ncu-n (default 2^22)
  3. Writes summary.csv / summary.md with the metrics used in the report
  4. Records machine spec (nvidia-smi, nvcc --version, CPU, OS)

Works on Linux and Windows (pure Python stdlib). On Windows, ncu needs GPU
performance counters enabled: NVIDIA Control Panel -> Desktop -> Enable Developer
Settings -> Developer -> Manage GPU Performance Counters -> "Allow access to all users"
(or run the terminal as Administrator).
"""
import argparse
import csv
import datetime as dt
import glob
import io
import os
import platform
import shutil
import subprocess
import sys
import zipfile

ROUNDS = {  # sort ids from `bin/bench --list`
    1: ["radix_naive", "merge_naive"],
    2: ["radix_opt", "merge_opt"],
    3: ["radix_naive", "radix_opt", "merge_naive", "merge_opt", "thrust"],
}
BENCH = os.path.join("bin", "bench.exe" if platform.system() == "Windows" else "bench")
# ncu: one timed rep, no warm-up -> run() is called twice (kernel-only + e2e pass of the
# harness); summarize_ncu() keeps the first. nsys: a few reps to see steady state.
DEFAULT_CMD = "{bench} --algo {id} --sizes {n} --dist {dist} --reps {reps} --warmup {warmup} --no-check"

# Each metric answers a specific question in the report.
METRICS = [
    "gpu__time_duration.sum",                                  # time per launch
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",      # memory-bound?
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",        # compute-bound?
    "dram__bytes.sum.per_second", "dram__bytes.sum",           # achieved DRAM bandwidth / traffic
    "sm__warps_active.avg.pct_of_peak_sustained_active",       # achieved occupancy
    "smsp__thread_inst_executed_per_inst_executed.ratio",      # active threads/warp (32 = ideal) -> merge tail levels
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",          # store sectors ...
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",         # ... per request (4 = coalesced u32, 32 = scattered) -> radix scatter
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum",       # global atomics -> naive histogram
    "l1tex__t_requests_pipe_lsu_mem_global_op_red.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",      # shared-mem bank conflicts -> opt versions
]
SECTIONS = ["SpeedOfLight", "Occupancy", "LaunchStats", "MemoryWorkloadAnalysis"]


def find_tool(env, patterns):
    if os.environ.get(env):
        return os.environ[env]
    for p in patterns:          # newest matching install first, then PATH
        hits = sorted(h for h in glob.glob(os.path.expanduser(p)) if os.path.isfile(h))
        if hits:
            return hits[-1]
        if shutil.which(p):
            return shutil.which(p)
    return None


def run(cmd, log, check=True, shell=False):
    print(">>", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, shell=shell)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"$ {cmd}\n{p.stdout}\n")
    if check and p.returncode != 0:
        print(p.stdout[-3000:])
        sys.exit(f"command failed (exit {p.returncode}); see {log}")
    return p.stdout


def num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def machine_info(out):
    lines = [f"date: {dt.datetime.now().isoformat()}",
             f"os: {platform.platform()}",
             f"cpu: {platform.processor() or platform.machine()}",
             f"python: {sys.version.split()[0]}"]
    for cmd in (["nvidia-smi"], ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,clocks.max.sm,power.limit",
                                 "--format=csv"], ["nvcc", "--version"]):
        try:
            lines.append("$ " + " ".join(cmd) + "\n" +
                         subprocess.run(cmd, capture_output=True, text=True).stdout)
        except FileNotFoundError:
            lines.append(f"$ {' '.join(cmd)}: not found")
    if platform.system() == "Linux":
        lines.append(subprocess.run("lscpu | head -20; free -h", shell=True,
                                    capture_output=True, text=True).stdout)
    elif platform.system() == "Windows":
        lines.append(subprocess.run("wmic cpu get name & wmic computersystem get totalphysicalmemory",
                                    shell=True, capture_output=True, text=True).stdout)
    open(os.path.join(out, "machine.txt"), "w", encoding="utf-8").write("\n".join(lines))


def summarize_ncu(raw_csv_text, tag):
    rows = list(csv.reader(io.StringIO(raw_csv_text)))
    start = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
    head, data = rows[start], rows[start + 2:]      # row start+1 holds units
    col = {h: i for i, h in enumerate(head)}

    def g(r, k):
        return num(r[col[k]]) if k in col and col[k] < len(r) else None

    data = [r for r in data if len(r) >= len(head) // 2]
    # The harness calls run() twice per rep (kernel-only, then end-to-end). If the launch
    # sequence is two identical halves, keep only the first invocation.
    names = [r[col["Kernel Name"]] for r in data]
    h = len(names) // 2
    if len(names) % 2 == 0 and h and names[:h] == names[h:]:
        data = data[:h]
    out = []
    for i, r in enumerate(data):
        st_s, st_r = g(r, METRICS[7]), g(r, METRICS[8])
        ld_s, ld_r = g(r, METRICS[9]), g(r, METRICS[10])
        out.append({
            "target": tag, "launch": i,
            "kernel": short_name(r[col["Kernel Name"]]),
            "grid": r[col["launch__grid_size"]] if "launch__grid_size" in col else "",
            "block": r[col["launch__block_size"]] if "launch__block_size" in col else "",
            "time_us": (g(r, "gpu__time_duration.sum") or 0) / 1e3,   # base unit = ns
            "dram_pct": g(r, METRICS[1]), "sm_pct": g(r, METRICS[2]),
            "dram_GBps": (g(r, METRICS[3]) or 0) / 1e9,
            "occupancy_pct": g(r, METRICS[5]),
            "threads_per_warp": g(r, METRICS[6]),
            "st_sectors_per_req": st_s / st_r if st_s and st_r else None,
            "ld_sectors_per_req": ld_s / ld_r if ld_s and ld_r else None,
            "atomic_reqs": (g(r, METRICS[11]) or 0) + (g(r, METRICS[12]) or 0),
            "smem_bank_conflicts": g(r, METRICS[13]),
        })
    return out


def short_name(k):
    """'void ns::Foo<T, ...>(args)' -> 'Foo'"""
    k = k.replace("<unnamed>::", "").replace("(anonymous namespace)::", "")
    k = k.split("(")[0].split("<")[0].strip()
    return k.split()[-1].split("::")[-1] if k else k


def fmt(v):
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:,.2f}" if abs(v) < 1e6 else f"{v:,.0f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, choices=ROUNDS)
    ap.add_argument("--only", help="comma-separated sort ids (overrides --round), e.g. radix_naive,thrust")
    ap.add_argument("--bench", default=BENCH, help=f"harness binary (default {BENCH})")
    ap.add_argument("--cmd", default=DEFAULT_CMD,
                    help="command template; placeholders {bench} {id} {n} {dist} {reps} {warmup}")
    ap.add_argument("--dist", default="uniform")
    ap.add_argument("--ncu-n", type=int, default=1 << 22)
    ap.add_argument("--nsys-n", type=int, default=1 << 24)
    ap.add_argument("--launch-count", type=int, default=400,
                    help="max kernel launches ncu profiles per target")
    ap.add_argument("--skip-nsys", action="store_true")
    ap.add_argument("--skip-ncu", action="store_true")
    a = ap.parse_args()
    if not a.round and not a.only:
        ap.error("give --round or --only")

    ncu = find_tool("NCU", ["~/.local/bin/ncu-20*", "/opt/nvidia/nsight-compute/*/ncu", "ncu"])
    nsys = find_tool("NSYS", ["~/.local/bin/nsys-20*", "/opt/nvidia/nsight-systems/*/bin/nsys", "nsys"])
    if not a.skip_ncu and not ncu:
        sys.exit("ncu not found: set NCU=/path/to/ncu or pass --skip-ncu")
    if not a.skip_nsys and not nsys:
        sys.exit("nsys not found: set NSYS=/path/to/nsys or pass --skip-nsys")

    targets = a.only.split(",") if a.only else ROUNDS[a.round]
    if not os.path.isfile(a.bench):
        sys.exit(f"{a.bench} not found: build first (make / build.ps1) or pass --bench")
    listing = subprocess.run([a.bench, "--list"], capture_output=True, text=True).stdout
    ready = {l.split()[0] for l in listing.splitlines() if l.rstrip().endswith("ready")}
    if missing := [t for t in targets if t not in ready]:
        print(f"WARNING: not implemented in this build, skipped: {missing}\n{listing}")
        targets = [t for t in targets if t in ready]
        if not targets:
            sys.exit("nothing to profile")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    out = os.path.join("profiles", f"round{a.round or 0}_{stamp}")
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, "log.txt")
    machine_info(out)
    with open(log, "a") as f:
        f.write(f"ncu={ncu}\nnsys={nsys}\nargs={vars(a)}\n")

    summary = []
    for tag in targets:
        print(f"\n===== {tag} =====", flush=True)
        if not a.skip_nsys:
            cmd = a.cmd.format(bench=a.bench, id=tag, n=a.nsys_n, dist=a.dist, reps=3, warmup=1)
            rep = os.path.join(out, f"{tag}_nsys")
            run(f'"{nsys}" profile -t cuda,nvtx --force-overwrite true -o "{rep}" {cmd}', log, shell=True)
            txt = run(f'"{nsys}" stats --force-export=true --report cuda_gpu_kern_sum --format csv "{rep}.nsys-rep"',
                      log, check=False, shell=True)
            i = txt.find("Time (%)")                 # drop nsys progress lines
            open(os.path.join(out, f"{tag}_nsys_kernsum.csv"), "w").write(txt[i:] if i >= 0 else txt)
        if not a.skip_ncu:
            cmd = a.cmd.format(bench=a.bench, id=tag, n=a.ncu_n, dist=a.dist, reps=1, warmup=0)
            rep = os.path.join(out, f"{tag}_ncu")
            secs = " ".join(f"--section {s}" for s in SECTIONS)
            run(f'"{ncu}" {secs} --metrics {",".join(METRICS)} --launch-count {a.launch_count} '
                f'-f -o "{rep}" {cmd}', log, shell=True)
            raw = run(f'"{ncu}" -i "{rep}.ncu-rep" --csv --page raw --print-units base', log, shell=True)
            open(os.path.join(out, f"{tag}_ncu_raw.csv"), "w", encoding="utf-8").write(raw)
            summary += summarize_ncu(raw, tag)

    if summary:
        keys = list(summary[0])
        with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(summary)
        with open(os.path.join(out, "summary.md"), "w") as f:
            f.write(f"# Profiling {'round ' + str(a.round) if a.round else a.only}  (ncu n={a.ncu_n}, dist={a.dist})\n\n")
            f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
            for r in summary:
                f.write("| " + " | ".join(fmt(r[k]) for k in keys) + " |\n")
        print(open(os.path.join(out, "summary.md")).read())

    zpath = out + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for fp in glob.glob(os.path.join(out, "*")):
            z.write(fp, os.path.join(os.path.basename(out), os.path.basename(fp)))
    print(f"\nDONE -> send {zpath} to Role D (Gim)")


if __name__ == "__main__":
    main()
