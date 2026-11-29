# Profiler findings: predictions vs. measurements

For B (radix), C (merge) and D (report). The design notes
(`radix_sort_design.md`, `merge_sort_design.md`) list the bottlenecks and
profiler signatures we *expected* before any profile was run on the benchmark
machine. This file checks each prediction against the measured profiles, so
that Sections III and IV can cite measured values.

Nothing here asks for code changes. A prediction that did not hold is still
useful in the report: "we expected X, the profiler showed Y, because Z".

## Data

| Source | What | Where |
|---|---|---|
| Round 3 (`scripts/profile.py --round 3`) | all four sorts + Thrust, ncu at n = 2^22, nsys at 2^24, uniform | `profiles/round3_20261130_0025.zip` |
| Supplement (this file) | ncu `--set full` at n = 2^24, as the design notes asked; radix also on `dup`; merge_opt step 1 alone (commit `e2b9f38`) | `profiles/supplement_20261130_0056/summary.md`, `per_launch.csv` |

Both use the same build as the final benchmark (commit `4492fa1`), except
merge_opt step 1, which was built from `e2b9f38` and passed `--test` (72/72).
The `.ncu-rep` files (250–325 MB each) are too large for git; ask A for them.

Metrics below are per kernel, averaged over that kernel's launches.
"Sectors per request" for 4-byte accesses: 4 = fully coalesced, 32 = every
thread in a different sector. Stall values are ncu "warps stalled per issued
instruction".

## Radix sort (B)

Kernel time at n = 2^24, one sort:

| | radix_naive | radix_opt |
|---|---|---|
| uniform | 15.7 ms (40 launches) | 7.0 ms (20 launches) |
| dup | 40.8 ms | 5.6 ms |
| DRAM traffic (uniform) | 1,661 MB | 812 MB |

| Prediction (radix_sort_design.md) | Measured | Verdict |
|---|---|---|
| Stage 1: global atomic contention in `histogram_naive` | `histogram_naive` is **62%** of naive time (9.7 of 15.7 ms) on uniform; 4.2 M global atomics per sort; top stalls `drain` 92 and `long_scoreboard` 79 | ✅ Confirmed. It is the largest bottleneck, larger than the scatter |
| Atomic stalls spike on `dup` input | `histogram_naive` goes from 9.7 ms (uniform) to 35.5 ms (dup), 3.6×; `drain` stall 92 → 155 | ✅ Confirmed |
| radix_opt Stage 1 uses shared-memory atomics, insensitive to `dup` | 0 global atomics; `count_tiles` 1.20 ms on both uniform and dup | ✅ Confirmed |
| Stage 3: naive scatter stores poorly coalesced | `scatter_naive` stores: 16.2 sectors/request (uniform) | ✅ Confirmed |
| radix_opt scatter stores near ideal (~4) after local sort | `scatter_tiles` stores: 6.6 (uniform), 4.9 (dup) | ✅ Mostly. Much better than 16.2, not quite 4 |
| 4 passes instead of 8: about 50% less DRAM traffic | 1,661 → 812 MB (−51%) | ✅ Confirmed |

Not predicted, worth a sentence:
- `scatter_tiles` has 35 M shared-memory bank conflicts (uniform) and 49%
  achieved occupancy (naive scatter: 88%). That is the cost of the local sort
  in shared memory, and the main remaining inefficiency.
- `count_tiles` writes its per-tile counters with 32 sectors/request. It is
  only 17% of radix_opt time, so it matters little.
- Round 3 (n = 2^22) reported 10.9 store sectors/request for radix_opt. That
  was an average over all kernels, including `count_tiles` (32). Use the
  per-kernel value above.

## Merge sort (C)

Kernel time at n = 2^24, one sort:

| | merge_naive | merge_opt step 1 only | merge_opt (steps 1+2) |
|---|---|---|---|
| time | 28.7 ms (24 launches) | 23.8 ms (14 launches) | 10.2 ms (27 launches) |
| DRAM traffic | 3,602 MB | 2,416 MB | 1,670 MB |
| speedup vs naive | 1.0× | 1.2× | 2.8× |

| Prediction (merge_sort_design.md) | Measured | Verdict |
|---|---|---|
| Naive time per level grows with `w` | 513 µs at the first level, 2,351 µs at the last (24 levels) | ✅ Confirmed |
| Opt time per level about flat | `merge_tiles`: 502–509 µs for all 13 levels | ✅ Confirmed |
| Naive is latency bound: top stall Long Scoreboard | `merge_level` top stall `long_scoreboard` (11.8) | ✅ Confirmed |
| Naive global loads poorly coalesced (binary search) | **2.5** sectors/request, i.e. better than coalesced | ❌ Not confirmed. Likely cause, not verified: the threads of a warp search the same partner run and their first probes hit the same addresses, so many loads are broadcasts |
| Naive scattered stores | 7.7 sectors/request | ✅ Confirmed |
| Opt global accesses close to ideal | `merge_tiles` loads 4.1, stores 4.0 | ✅ Confirmed |
| Opt DRAM throughput higher | 126 → 164 GB/s (round 3 at 2^22: 32% → 51% of peak) | ✅ Confirmed |
| Opt: lower Long Scoreboard, barrier / shared stalls instead | `merge_tiles` top stall still `long_scoreboard` (11.5) | ❌ Not confirmed |
| Opt has shared-memory bank conflicts | 129 M (117 M in `merge_tiles`, 13 M in `block_sort`) | ✅ Confirmed |
| Launches at 2^24: naive 24, opt 1 + 2×13 = 27 | 24 and 27 | ✅ Confirmed |

Not predicted, worth a sentence:
- **Step 1 alone gives only 1.2×.** It replaces the first 11 global levels with
  one `block_sort` (2.8 ms). Because naive levels get more expensive as `w`
  grows, those 11 levels were the cheapest ones (7.7 ms in total). Almost all
  of the 2.8× comes from step 2 (merge path), which makes the expensive late
  levels flat.
- `merge_partition` has 28 load sectors/request and a very high
  `long_scoreboard` stall (160), but it is only 8% of merge_opt time.

## Suggested use

- **Section III-A / III-B:** keep the predictions as the motivation for each
  optimization, then quote the measured value. Where the verdict is ❌, say so
  and give the explanation.
- **Section IV:** the strongest evidence for each optimization:
  - radix: histogram 62% of naive time, and 0 global atomics after the change
  - merge: per-level time grows from 513 to 2,351 µs in naive and is flat in opt,
    with the step 1 vs step 2 split
- **Limitations:** bank conflicts in both optimized sorts, and the 49%
  occupancy of `scatter_tiles`.
