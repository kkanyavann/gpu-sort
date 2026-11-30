# GPU-Accelerated Parallel Sorting: Radix Sort vs. Merge Sort

CPE 393 GPU Programming, final project (KMUTT).

## Project goal

We implement two sorting algorithms on the GPU with CUDA, Radix Sort
(non-comparison) and Merge Sort (comparison), each as a naive and an optimized
version. We compare them against single-threaded CPU baselines and
`thrust::sort` on 32-bit unsigned integer keys from 2^10 to 2^27 elements, to
answer three questions:

1. At what input size does the GPU start to beat the CPU, and why?
2. Which algorithm maps better to the GPU, and under which conditions?
3. What bottleneck does each optimization remove, and how much faster is it,
   with profiler evidence?

## Team and contributions

| Student ID | Name | Role | Contribution |
|---|---|---|---|
| 66070501004 | Kanyavan Tayaniphan | A | Repository, build, input generator, correctness checker, CPU baselines, Thrust reference, benchmark harness |
| 66070501089 | Ratchapol Mankongdee | B | GPU radix sort, naive and optimized |
| 66070501077 | Nipitpon Pakmaruek | C | GPU merge sort, naive and optimized |
| 66070501009 | Jiraphan Sakpisuttipong | D | Profiling, analysis, report |

## Requirements

| | Used for the reported results | Minimum |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB GDDR6 | Any NVIDIA GPU; about 2 GB free VRAM for 2^27 keys |
| CPU / RAM | AMD Ryzen 7 7840HS, 16 GB | 8 GB RAM for 2^27 keys |
| OS | Windows 11 | Windows 10/11 or Linux |
| Driver | NVIDIA 610.88 | A driver that supports the installed CUDA Toolkit |
| Software | CUDA Toolkit 13.3 (nvcc, Thrust included), MSVC Build Tools | CUDA 11.6+ (for `-arch=native`), C++17 compiler |

The driver and CUDA versions are recorded with every run in `results/*.nvidia-smi.txt`
and `results/*.nvcc.txt`.

## Build

**Windows** (needs Visual Studio Build Tools with the C++ workload):

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1              # detects the GPU architecture
powershell -ExecutionPolicy Bypass -File build.ps1 -Arch sm_89  # or choose it
```

**Linux / WSL:**

```bash
make              # or: make ARCH=sm_89
```

Both produce `bin/bench` (`bin\bench.exe` on Windows).

## Verify correctness

```bat
bin\bench.exe --test                      :: Windows (cmd or PowerShell), every implemented sort
bin\bench.exe --test --algo radix_naive   :: one sort
```

```bash
bin/bench --test                          # Linux
```

`--test` runs every sort on 18 sizes (1 to 2^20, including sizes that are not
powers of two, such as 1000003) and 4 input distributions (uniform random,
already sorted, reverse sorted, many duplicates). Each output is compared
element by element with `std::sort` on the same input. Keys are integers, so
the comparison is exact, with no tolerance. The program exits with code 1 if
any case fails and prints the first mismatching index.

## Reproduce the benchmarks

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1     # Windows
./scripts/run_all.sh                                            # Linux
```

The script builds, runs `--test`, saves `nvidia-smi` and `nvcc --version`
output, then benchmarks every implemented sort on sizes 2^10 to 2^27 and all
four distributions. CPU sorts (3 reps, 1 warm-up) and GPU sorts (10 reps,
3 warm-ups) run as two separate passes into the same CSV: in one mixed pass the
GPU idles during the long CPU sorts, lowers its clocks, and the first GPU reps
come out several times slower. Results go to `results/bench_<date>.csv`, and the exact
command line and GPU details go to `results/bench_<date>.csv.env.txt`.
For a quicker run: `scripts\run_all.ps1 -MaxLog2 24`.

Before the final run: plug in the laptop, set the Windows power mode to
*Best performance* (Settings → System → Power & battery), set NitroSense to
Performance, and close other programs that use the GPU. The power mode matters:
in *Best power efficiency* the CPU sorts ran about 30–34% slower, while the
GPU times did not change.

### Final results (report numbers)

The numbers in the report come from one run on 30 Nov 2026, commit `d843e3c`,
RTX 4060 Laptop GPU, Windows power mode *Best performance*, on AC power:

| File | Contents |
|---|---|
| `results/bench_20261130_0013.csv` | full benchmark, 2^10..2^27, all distributions, every rep |
| `results/bench_20261130_0013.csv.env.txt`, `.nvidia-smi.txt`, `.nvcc.txt` | command lines, GPU, driver and CUDA versions |
| `profiles/round3_20261130_0025.zip` | profiling round 3 (all four GPU sorts + Thrust), same build |
| `figures/` | `analysis/analyze.py` output for that CSV |

**Changes from earlier numbers.** If you copied numbers or figures from a run
before 30 Nov, replace them with the files above:

1. **Thrust timing.** `thrust::sort` no longer calls `cudaMalloc`/`cudaFree`
   inside the timed region (custom allocator, see Timing method). Its
   `kernel_ms` is lower than in early runs and is now timed the same way as our
   own sorts. An Nsight Systems trace confirms that all allocations happen
   before the first sort kernel and all frees after the last one.
2. **GPU reps.** GPU sorts now use 10 timed reps after 3 warm-ups (was 5 after
   1), in a separate pass from the CPU sorts (see above). Medians at
   2^20..2^24 changed by up to several times where the old runs had slow reps.
3. **CPU power mode.** Earlier runs used the *Best power efficiency* mode, so
   their CPU times are about 1.5× too slow and every speedup against a CPU
   baseline was too high.

### Timing method

- **GPU `kernel_ms`**: CUDA events around the sort only. The input is already in
  device memory; it is restored from an untouched device copy before every
  run, outside the timed region.
- **GPU `e2e_ms`**: CUDA events around host-to-device copy, sort, and
  device-to-host copy, using pinned host memory.
- **CPU**: `std::chrono::steady_clock` around the sort. There is no transfer,
  so `kernel_ms` equals `e2e_ms`.
- `bench` defaults: 1 untimed warm-up, then 5 timed runs for GPU sorts and 3
  for CPU sorts. `run_all` uses 3 warm-ups and 10 timed runs for GPU sorts.
  The console shows the median; the CSV keeps every run.
- Every timed run is also checked against `std::sort`.
- Inputs are generated with SplitMix64 from a fixed seed (42), so every machine
  sorts the same keys.
- Every GPU sort, including `thrust::sort`, gets its scratch memory from the
  harness, allocated once outside the timed region. By default `thrust::sort`
  would call `cudaMalloc`/`cudaFree` inside the call; we pass it a custom
  allocator (`thrust::cuda::par(alloc)`) that hands out the harness workspace
  instead, so no timing includes memory allocation.

### CSV format

```
algo,version,n,distribution,run_id,kernel_ms,e2e_ms,correct
radix,naive,1048576,uniform,0,1.234567,2.345678,1
```

| Column | Values |
|---|---|
| algo | `std_sort`, `radix`, `merge`, `thrust` |
| version | `cpu`, `naive`, `opt`, `lib` |
| n | number of keys |
| distribution | `uniform`, `sorted`, `reverse`, `dup` (16 distinct values) |
| run_id | 0 .. reps-1 |
| kernel_ms, e2e_ms | milliseconds, see Timing method |
| correct | 1 if the output matched `std::sort` |

## Command-line reference

Shown in Linux form; on Windows type `bin\bench.exe` instead of `bin/bench`.

```
bin/bench --list                 all sorts and whether they are implemented
bin/bench --info                 GPU name, compute capability, VRAM, CUDA versions
bin/bench --algo radix_naive,thrust --sizes 16:24 --dist all --reps 5 --out results/x.csv
```

| Option | Meaning |
|---|---|
| `--algo LIST` | sort ids from `--list`, comma-separated, or `all` (default: all implemented) |
| `--sizes LIST` | `10:27` = powers of two 2^10..2^27, `2^24` = one power of two, a plain number = exactly that many keys; mix with commas (default `10:20`) |
| `--dist LIST` | `uniform,sorted,reverse,dup` or `all` (default `uniform`) |
| `--reps N` / `--cpu-reps N` | timed runs per GPU / CPU case (default 5 / 3) |
| `--warmup N` | untimed runs before timing (default 1) |
| `--cpu-max-log2 K` | skip CPU sorts above 2^K |
| `--seed S` | input seed (default 42) |
| `--out FILE` | append rows to a CSV file |
| `--no-check` | skip the correctness check (profiling runs) |
| `--test` | correctness suite (see above) |

If an input does not fit in free VRAM, the GPU sorts for that size are skipped
with a message instead of crashing.

## Profiling

`scripts/profile.py` runs Nsight Systems and Nsight Compute on the sorts of one
profiling round, collects the metrics used in the report and zips everything
with the machine specs (Role A runs it on the benchmark machine and sends the
zip to Role D):

```bash
python scripts/profile.py --round 1      # radix_naive, merge_naive
python scripts/profile.py --round 2      # radix_opt, merge_opt
python scripts/profile.py --round 3      # all four + thrust (final before/after)
python scripts/profile.py --only radix_naive --ncu-n 1048576   # one sort, ad hoc
```

Output: `profiles/round<R>_<time>.zip` with the `.ncu-rep` / `.nsys-rep` files,
raw CSVs, `summary.md` (one row per kernel launch: time, DRAM throughput,
achieved occupancy, active threads per warp, global store sectors per request,
atomics, shared-memory bank conflicts) and `machine.txt`. The tools are found
on `PATH` or set with `NCU=...` / `NSYS=...`. On Windows, `ncu` is usually on
`PATH` but `nsys` is not, so set it first (adjust the version folder):

```powershell
$env:NSYS = "C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe"
python scripts/profile.py --round 3
```

Also on Windows, first allow GPU
performance counters: NVIDIA Control Panel → Desktop → Enable Developer
Settings → Developer → Manage GPU Performance Counters → *Allow access to all
users*.

## Analysis and figures

```bash
pip install pandas matplotlib tabulate
python analysis/analyze.py results/bench_<date>.csv --out figures/
```

Pass only the CSV of one run. `results/` already holds our final run
(`bench_20261130_0013.csv`), so `results/bench_*.csv` would mix your run with
ours and take the median over both machines.

Writes `summary.md` (correctness check, crossover points, speedup table),
`medians.csv`, `crossover.csv`, `speedup_table.csv` and the report figures
`fig_runtime`, `fig_speedup`, `fig_opt`, `fig_dist` (PDF and PNG, sized for an
IEEE column). The crossover point is the smallest tested n where the GPU sort
is faster and stays faster for every larger n.

### Manual profiling

Profile one sort at one size, without the correctness check:

```powershell
ncu --set full -o profiles\radix_naive_2p24 bin\bench.exe --algo radix_naive --sizes 2^24 --reps 1 --warmup 0 --no-check
nsys profile -o profiles\radix_naive_2p24 bin\bench.exe --algo radix_naive --sizes 2^24 --reps 3 --no-check
```

The build uses `-lineinfo`, so Nsight Compute can show source lines.

## Repository layout

```
include/
  sort_api.h        interface every sort implements (SortAlgo)
  cuda_check.cuh    CUDA_CHECK, CUDA_CHECK_LAUNCH, div_up
  data_gen.h        input distributions
  checker.h         comparison with std::sort
src/
  bench.cu          benchmark harness and --test driver
  registry.cpp      list of all sorts
  common/           data_gen.cpp, checker.cpp
  cpu/cpu_sorts.cpp std::sort, CPU radix (4 bits/pass), CPU bottom-up merge
  gpu/thrust_sort.cu
  gpu/radix_naive.cu, radix_opt.cu, merge_naive.cu, merge_opt.cu
scripts/            run_all.ps1, run_all.sh, profile.py (Nsight, Role D)
analysis/           analyze.py (medians, crossover, figures)
results/            benchmark CSVs and environment logs
```

## Adding your sort (team notes)

Each GPU sort lives in its own file in `src/gpu/` and fills in one `SortAlgo`:

```cpp
size_t radix_naive_ws(size_t n);                              // scratch bytes you need
void radix_naive_run(uint32_t* d_keys, size_t n, void* d_ws); // sort d_keys in place
extern const SortAlgo RADIX_NAIVE = {"radix_naive", "radix", "naive", Backend::GPU,
                                     /*implemented=*/false, radix_naive_ws, radix_naive_run};
```

Rules:

1. Sort `d_keys[0..n)` in place, ascending. The result must end up in `d_keys`.
2. Do not call `cudaMalloc`, `cudaFree` or `cudaDeviceSynchronize` inside
   `run()`. Return the scratch size you need from `*_ws()`; the harness
   allocates it once, outside the timed region, and passes it as `d_ws`.
3. Launch on the default stream and put `CUDA_CHECK_LAUNCH();` after each
   launch.
4. It must work for any `n >= 1`, including sizes that are not powers of two.
5. When `bin/bench --test --algo <your id>` passes, set `implemented` to
   `true` and open a pull request.

Work on your own branch (`radix`, `merge`, ...) and merge into `main` through
a pull request. Do not change `include/sort_api.h` or the CSV format without
telling the team.

## Credits

- Thrust and CUB, part of the NVIDIA CUDA Toolkit (CCCL), used as the
  library reference.
- SplitMix64 pseudo-random generator, Sebastiano Vigna (public domain).
