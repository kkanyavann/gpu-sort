#!/usr/bin/env python3
"""Role D analysis: benchmark CSV(s) -> medians, crossover points, report figures.

    python analysis/analyze.py results/*.csv --out figures/

Input schema (team contract):
    algo, version, n, distribution, run_id, kernel_ms, e2e_ms, correct

Outputs (in --out):
    medians.csv            median kernel/e2e per (impl, n, distribution)
    crossover.csv          smallest n where a GPU impl beats a CPU ref and stays ahead
    speedup_table.csv      speedups at selected n (for the report tables)
    summary.md             all of the above as markdown + correctness check
    fig_runtime.pdf/png    runtime vs n (uniform), e2e and kernel-only panels
    fig_speedup.pdf/png    speedup vs std::sort, e2e and kernel-only
    fig_opt.pdf/png        naive vs optimized per algorithm (before/after)
    fig_dist.pdf/png       runtime per input distribution at a fixed n
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---- implementation identity: fixed color per family, style per CPU/GPU/version ----
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
IMPLS = {  # key: (label, color, linestyle, marker, filled)
    "std_sort":    ("std::sort (CPU)",    GRAY,   "--", "s", True),
    "cpu_radix":   ("Radix (CPU)",        BLUE,   "--", "^", False),
    "cpu_merge":   ("Merge (CPU)",        ORANGE, "--", "v", False),
    "thrust":      ("thrust::sort (GPU)", AQUA,   "-",  "D", True),
    "radix_naive": ("Radix naive (GPU)",  BLUE,   "-",  "o", False),
    "radix_opt":   ("Radix opt (GPU)",    BLUE,   "-",  "o", True),
    "merge_naive": ("Merge naive (GPU)",  ORANGE, "-",  "s", False),
    "merge_opt":   ("Merge opt (GPU)",    ORANGE, "-",  "s", True),
}
CPU = {"std_sort", "cpu_radix", "cpu_merge"}
GPU = [k for k in IMPLS if k not in CPU]
SAME_ALGO_CPU = {"radix_naive": "cpu_radix", "radix_opt": "cpu_radix",
                 "merge_naive": "cpu_merge", "merge_opt": "cpu_merge"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984",
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.5,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
COL_W = 3.5  # IEEE single column, inches


def classify(algo, version):
    a, v = str(algo).lower(), str(version).lower()
    if "std" in a:
        return "std_sort"
    if "thrust" in a:
        return "thrust"
    fam = "radix" if "radix" in a else "merge" if "merge" in a else None
    if fam is None:
        return None
    if "cpu" in a or "cpu" in v:
        return f"cpu_{fam}"
    return f"{fam}_naive" if "naive" in v or "base" in v else f"{fam}_opt"


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df.columns = [c.strip().lower() for c in df.columns]
    need = {"algo", "version", "n", "distribution", "run_id", "kernel_ms", "e2e_ms", "correct"}
    if missing := need - set(df.columns):
        sys.exit(f"CSV missing columns: {missing}")
    df["impl"] = [classify(a, v) for a, v in zip(df.algo, df.version)]
    if unknown := df.loc[df.impl.isna(), ["algo", "version"]].drop_duplicates().values.tolist():
        print("WARNING: unrecognised algo/version rows ignored:", unknown)
    df = df.dropna(subset=["impl"])
    for c in ("kernel_ms", "e2e_ms"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # CPU has no transfer: one number serves as both kernel and e2e
    cpu = df.impl.isin(CPU)
    df.loc[cpu, "e2e_ms"] = df.loc[cpu, "e2e_ms"].fillna(df.loc[cpu, "kernel_ms"])
    df.loc[cpu, "kernel_ms"] = df.loc[cpu, "e2e_ms"]
    return df


def crossover(med, gpu, ref, metric, dist="uniform"):
    """Smallest n where gpu < ref and gpu stays faster for every larger tested n."""
    g = med[(med.impl == gpu) & (med.distribution == dist)].set_index("n")[metric]
    r = med[(med.impl == ref) & (med.distribution == dist)].set_index("n")["e2e_ms"]
    common = sorted(set(g.index) & set(r.index))
    if not common:
        return None, "no data"
    faster = [g[n] < r[n] for n in common]
    if not faster[-1]:
        return None, "never (slower at largest n)"
    i = len(faster)
    while i > 0 and faster[i - 1]:
        i -= 1
    return common[i], ("faster at all tested n" if i == 0 else f"previous tested n={common[i-1]}")


def pow2_axis(ax):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda x, _: f"$2^{{{int(round(np.log2(x)))}}}$" if x > 0 and abs(np.log2(x) - round(np.log2(x))) < 1e-6 else ""))


def line(ax, d, impl, y):
    lab, c, ls, mk, filled = IMPLS[impl]
    d = d.sort_values("n")
    ax.plot(d.n, d[y], ls=ls, color=c, marker=mk, label=lab,
            markerfacecolor=c if filled else "white", markeredgecolor=c, markeredgewidth=0.9)


def pow2_only(d):
    return d[(d.n & (d.n - 1)) == 0]


def fig_runtime(med, out, dist):
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.4), sharey=True)
    for ax, metric, title in zip(axes, ("e2e_ms", "kernel_ms"),
                                 ("End-to-end (incl. H2D/D2H)", "Kernel only")):
        for impl in IMPLS:
            d = pow2_only(med[(med.impl == impl) & (med.distribution == dist)])
            if len(d):
                line(ax, d, impl, metric)
        pow2_axis(ax)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("n (keys)")
    axes[0].set_ylabel("median time (ms)")
    shared_legend(fig, axes[0])
    save(fig, out, "fig_runtime")


def fig_speedup(med, out, dist):
    ref = med[(med.impl == "std_sort") & (med.distribution == dist)].set_index("n")["e2e_ms"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.3), sharey=True)
    for ax, metric, title in zip(axes, ("e2e_ms", "kernel_ms"),
                                 ("Speedup vs std::sort, end-to-end", "Speedup vs std::sort, kernel only")):
        for impl in GPU:
            d = pow2_only(med[(med.impl == impl) & (med.distribution == dist)]).copy()
            d = d[d.n.isin(ref.index)]
            if len(d):
                d["s"] = ref.loc[d.n].values / d[metric].values
                line(ax, d, impl, "s")
        ax.axhline(1, color="#0b0b0b", lw=0.8)
        ax.text(0.01, 1, " GPU faster ↑", transform=ax.get_yaxis_transform(),
                va="bottom", ha="left", fontsize=6.5, color="#52514e")
        pow2_axis(ax)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("n (keys)")
    axes[0].set_ylabel("speedup (×, >1 = GPU faster)")
    shared_legend(fig, axes[0])
    save(fig, out, "fig_speedup")


def fig_opt(med, out, dist):
    fams = [f for f in ("radix", "merge") if {f"{f}_naive", f"{f}_opt"} <= set(med.impl)]
    if not fams:
        return
    fig, axes = plt.subplots(1, len(fams), figsize=(COL_W * len(fams), 2.3),
                             squeeze=False)
    for ax, f in zip(axes[0], fams):
        naive = pow2_only(med[(med.impl == f"{f}_naive") & (med.distribution == dist)]).set_index("n")
        opt = pow2_only(med[(med.impl == f"{f}_opt") & (med.distribution == dist)]).set_index("n")
        for impl in (f"{f}_naive", f"{f}_opt"):
            line(ax, pow2_only(med[(med.impl == impl) & (med.distribution == dist)]), impl, "kernel_ms")
        common = sorted(set(naive.index) & set(opt.index))
        if common:
            n = common[-1]
            s = naive.kernel_ms[n] / opt.kernel_ms[n]
            ax.text(0.03, 0.70, f"optimized is {s:.1f}× faster at n=$2^{{{int(np.log2(n))}}}$",
                    transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
        pow2_axis(ax)
        ax.set_yscale("log")
        ax.set_title(f"{f.capitalize()} sort: naive vs optimized (kernel only)")
        ax.set_xlabel("n (keys)")
        ax.set_ylabel("median time (ms)")
        ax.legend(loc="upper left", frameon=False)
    save(fig, out, "fig_opt")


def fig_dist(med, out, n):
    d = med[med.n == n]
    dists = sorted(d.distribution.unique(), key=lambda s: (s != "uniform", s))
    impls = [i for i in IMPLS if i in set(d.impl)]
    if not impls or len(dists) < 2:
        return
    fig, ax = plt.subplots(figsize=(COL_W * 2, 2.3))
    w = 0.8 / len(impls)
    x = np.arange(len(dists))
    for k, impl in enumerate(impls):
        lab, c, ls, mk, filled = IMPLS[impl]
        v = [d[(d.impl == impl) & (d.distribution == ds)].kernel_ms.median() for ds in dists]
        ax.bar(x + (k - (len(impls) - 1) / 2) * w, v, w * 0.9, label=lab,
               color=c if filled else "white", edgecolor=c, linewidth=0.9,
               hatch=None if filled else "////" if ls == "-" else "....")
    ax.set_xticks(x, dists)
    ax.set_yscale("log")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("median time (ms)\nGPU kernel only / CPU")
    ax.set_title(f"Sensitivity to input distribution, n = $2^{{{int(np.log2(n))}}}$" if n & (n - 1) == 0
                 else f"Sensitivity to input distribution, n = {n:,}")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, out, "fig_dist")


def shared_legend(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=4, frameon=False)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".pdf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--dist", default="uniform", help="distribution used for runtime/speedup plots")
    ap.add_argument("--dist-n", type=int, help="n for the distribution plot (default: largest common n)")
    a = ap.parse_args()
    paths = [p for g in a.csv for p in glob.glob(g)]
    os.makedirs(a.out, exist_ok=True)
    df = load(paths)
    md = [f"# Benchmark summary\n\nfiles: {', '.join(paths)}\n"]

    # ---- correctness ----
    bad = df[df.correct != 1]
    if len(bad):
        b = bad.groupby(["impl", "n", "distribution"]).size().reset_index(name="failed_runs")
        md.append("## ❌ CORRECTNESS FAILURES\n\n" + b.to_markdown(index=False) + "\n")
        print("CORRECTNESS FAILURES:\n", b.to_string(index=False))
    else:
        md.append(f"## Correctness\n\nAll {len(df)} runs correct (matches std::sort).\n")
    good = df[df.correct == 1]

    # ---- medians ----
    med = (good.groupby(["impl", "n", "distribution"])
               .agg(kernel_ms=("kernel_ms", "median"), e2e_ms=("e2e_ms", "median"),
                    runs=("run_id", "count"), e2e_min=("e2e_ms", "min"), e2e_max=("e2e_ms", "max"))
               .reset_index())
    med["transfer_pct"] = np.where(med.impl.isin(CPU), np.nan,
                                   100 * (med.e2e_ms - med.kernel_ms) / med.e2e_ms)
    med.to_csv(os.path.join(a.out, "medians.csv"), index=False)
    # harness default: 5 timed runs per GPU case, 3 per CPU case
    few = med[med.runs < np.where(med.impl.isin(CPU), 3, 5)]
    if len(few):
        md.append(f"⚠️ {len(few)} configs have fewer timed runs than the harness default "
                  f"(GPU 5, CPU 3).\n")

    # ---- crossover ----
    rows = []
    for g in GPU:
        for ref in ("std_sort", SAME_ALGO_CPU.get(g)):
            if ref is None or g not in set(med.impl) or ref not in set(med.impl):
                continue
            for metric in ("kernel_ms", "e2e_ms"):
                n, note = crossover(med, g, ref, metric, a.dist)
                rows.append({"gpu": g, "vs_cpu": ref, "timing": metric.replace("_ms", ""),
                             "crossover_n": n, "log2_n": None if n is None else round(np.log2(n), 2),
                             "note": note})
    cx = pd.DataFrame(rows)
    if len(cx):
        cx["crossover_n"] = cx.crossover_n.astype("Int64")
    cx.to_csv(os.path.join(a.out, "crossover.csv"), index=False)
    if len(cx):
        md.append(f"## Crossover points ({a.dist})\n\n" + cx.to_markdown(index=False) + "\n")

    # ---- speedup table at selected sizes ----
    u = med[med.distribution == a.dist]
    ref = u[u.impl == "std_sort"].set_index("n").e2e_ms
    ns = sorted(n for n in u.n.unique() if n & (n - 1) == 0)
    pick = [n for n in ns if int(np.log2(n)) in (10, 15, 20, 24, 27)] or ns[-3:]
    sp = []
    for g in GPU:
        gi = u[u.impl == g].set_index("n")
        for n in pick:
            if n in gi.index and n in ref.index:
                sp.append({"impl": g, "n": f"2^{int(np.log2(n))}",
                           "kernel_ms": gi.kernel_ms[n], "e2e_ms": gi.e2e_ms[n],
                           "speedup_kernel_vs_std": ref[n] / gi.kernel_ms[n],
                           "speedup_e2e_vs_std": ref[n] / gi.e2e_ms[n],
                           "transfer_pct_of_e2e": gi.transfer_pct[n]})
    spd = pd.DataFrame(sp)
    spd.to_csv(os.path.join(a.out, "speedup_table.csv"), index=False)
    if len(spd):
        md.append("## Speedup vs std::sort\n\n" + spd.to_markdown(index=False, floatfmt=".3g") + "\n")
    for f in ("radix", "merge"):
        nv, op = u[u.impl == f"{f}_naive"].set_index("n"), u[u.impl == f"{f}_opt"].set_index("n")
        c = sorted(set(nv.index) & set(op.index))
        if c:
            md.append(f"- **{f} opt vs naive** (kernel) at n=2^{int(np.log2(c[-1]))}: "
                      f"{nv.kernel_ms[c[-1]] / op.kernel_ms[c[-1]]:.2f}×\n")

    # ---- figures ----
    fig_runtime(med, a.out, a.dist)
    fig_speedup(med, a.out, a.dist)
    fig_opt(med, a.out, a.dist)
    dn = a.dist_n or max((n for n in med.n.unique()
                          if med[med.n == n].distribution.nunique() == med.distribution.nunique()), default=None)
    if dn:
        fig_dist(med, a.out, dn)

    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
