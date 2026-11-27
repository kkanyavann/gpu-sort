# Role C plan: GPU merge sort (naive + optimized)

Owner: Nipitpon Pakmaruek (C). Deadline: **Wed 2 Dec 2026** (repo + report + presentation).
Files: `src/gpu/merge_naive.cu`, `src/gpu/merge_opt.cu`. Branch: `merge`.

## 0. What is needed before writing code

Development happens in **WSL2 (Ubuntu)**, building with `make` in `/mnt/d/intern/gpu-sort`.

| Item | Status (27 Nov) | Action |
|---|---|---|
| CUDA Toolkit | WSL Ubuntu: CUDA 12.4 (`/usr/bin/nvcc`), compute-sanitizer | none. `make` builds, `bin/bench --test` passes 288/288 on the existing sorts |
| Nsight Systems (`nsys` 2023.4) | Works in WSL | none |
| Nsight Compute (`ncu` 2024.1) | **Blocked**: `ERR_NVGPUCTRPERM`, no access to GPU performance counters | On Windows: NVIDIA Control Panel > Desktop > Enable Developer Settings, then Developer > Manage GPU Performance Counters > "Allow access to all users". Needed only for the profiling step (section 3). |
| Git | Commit from Windows git. WSL git shows every file modified (CRLF line endings) | Do not commit from inside WSL |
| GPU | RTX 2050 Laptop, sm_86, 16 SMs, **4 GB** VRAM (~3.3 GB free), 48 KiB shared mem/block | Enough for dev and 2^27 keys |
| Machine for reported numbers | README says RTX 4060 Laptop (Kanyavan's) | Final benchmark + ncu profiles must be run there, so the numbers match the other sorts. Ask A/D to run them, or run on that laptop. |

## 1. Contract (from `include/sort_api.h` and the README)

- `run(d_keys, n, d_ws)` sorts `d_keys[0..n)` ascending in place, device pointers.
- No `cudaMalloc` / `cudaFree` / `cudaDeviceSynchronize` in `run()`; scratch comes from `*_ws(n)`.
- Default stream, `CUDA_CHECK_LAUNCH()` after every launch.
- Any `n >= 1`, including non-powers of two (the test suite uses 1000003) and the
  `dup` distribution (16 distinct values: tie handling must be exact).
- When `bin/bench --test --algo <id>` passes, set `implemented = true`.

## 2. Naive version (`merge_naive`): the baseline

Bottom-up merge sort, one kernel launch per level, everything in global memory.

- Level with run width `w` (1, 2, 4, ... < n): runs `[2kw, 2kw+w)` (A) and
  `[2kw+w, 2kw+2w)` (B), clipped to `n`. A run with no partner is copied as is.
- **One thread per input element.** Thread for element `x` at index `i` in run A
  finds its rank in B with a binary search and writes to
  `out[runStart + (i - aStart) + rank]`.
  - Element of A: `rank = lower_bound(B, x)`; element of B: `rank = upper_bound(A, x)`.
    This asymmetric tie rule gives every output slot exactly one writer, so
    duplicates are handled correctly (and the sort is stable).
- Ping-pong between `d_keys` and the workspace (n keys). If the number of levels
  is odd, the result is in the workspace: `cudaMemcpyAsync` device-to-device back.
- Use `size_t` for indices and clip run ends with `min(start + w, n)` so the
  arithmetic never overflows (32-bit would fit up to 2^27, but 64-bit costs nothing here).
- Workspace: `n * sizeof(uint32_t)`. Block size 256, grid `div_up(n, 256)`.

Expected bottlenecks (to confirm with the profiler, this is what the opt version targets):
1. `ceil(log2 n)` full passes over global memory (27 passes at 2^27).
2. Each thread does a binary search of `log2 w` **dependent, scattered** global loads:
   poor coalescing (many sectors per request), latency bound.
3. Scattered writes: the output index depends on the rank.
4. 27 kernel launches; at small `n` launch overhead dominates (relevant for
   "when does the GPU beat the CPU").

## 3. Profile the naive version (before writing opt)

```powershell
ncu --set full -o profiles\merge_naive_2p24 bin\bench.exe --algo merge_naive --sizes 2^24 --reps 1 --warmup 0 --no-check
nsys profile -o profiles\merge_naive_2p24 bin\bench.exe --algo merge_naive --sizes 2^24 --reps 3 --no-check
```

Record per kernel/level: duration, DRAM throughput (% of peak), L1/L2 sectors
per request (global load efficiency), achieved occupancy, warp stall reasons
(expect "long scoreboard"). From nsys: time per level, and launch gaps.

## 4. Optimized version (`merge_opt`)

Start from the naive code and change only what the profile points at, in two steps,
measuring after each step so the report can show the effect of each one.

**Step 1: block-local sort in shared memory (removes the first ~10-11 global passes).**
- Each block loads a tile of `T` keys (e.g. 256 threads x 8 keys = 2048) coalesced
  into shared memory, sorts it there (merge-based in shared memory, same rank
  trick as the naive version), writes it back coalesced. Pad the last tile with
  `UINT32_MAX` and do not write the padding.
- Global levels then start at `w = T` instead of `w = 1`: 27 global passes -> ~16 at 2^27.

**Step 2: merge-path partitioning for the global levels (fixes scattered loads + imbalance).**
- Partition kernel: for every output tile of `T` elements, binary-search the merge-path
  diagonal once (one thread per tile) and store the split points in the workspace.
- Merge kernel: each block loads its A slice and B slice **coalesced** into shared memory,
  each thread finds its own sub-diagonal in shared memory, merges `T/threads` items
  sequentially, writes the output tile coalesced.
- Global traffic per level drops to about one coalesced read + one coalesced write per key;
  all binary searches run in shared memory.
- Workspace: `n` keys + `(n/T + 1)` split indices.

Same correctness rules as naive (tie rule, tail runs, copy-back on odd level count).

If time is short, Step 1 alone already counts as "one targeted optimization with a
rationale"; Step 2 is the bigger win at large `n`.

## 5. Verification

- `bin/bench --test --algo merge_naive` and `--algo merge_opt`: 18 sizes x 4 distributions,
  exact compare against `std::sort`. Must pass before `implemented = true`.
- Extra manual check of edge sizes: 1, 2, 3, T-1, T, T+1, 2^20+1.
- Compute Sanitizer once on a small size: `compute-sanitizer bin\bench.exe --algo merge_opt --sizes 1000003 --reps 1`.

## 6. Benchmark and hand-off to D (Ratchapol)

- `bin\bench.exe --algo merge_naive,merge_opt,thrust,cpu_merge --sizes 10:27 --dist all --out results\merge_<date>.csv`
  (final run on the RTX 4060 machine with `scripts\run_all.ps1`).
- ncu reports for naive vs opt at 2^24 in `profiles\`.
- A short design note for the report: kernel design, thread/block mapping,
  what each optimization removes, before/after table with the profiler metrics from section 3.
- One or two slides for the presentation; be ready to explain why merge sort is
  slower than radix sort on the GPU (comparisons, `log n` passes vs a fixed 4-8 passes).

## 7. Timeline

| Date | Work |
|---|---|
| Fri 27 Nov | Toolchain checked (done); `merge_naive` written and passing `--test`; enable GPU counters for ncu |
| Sat 28 Nov | Profile naive; opt Step 1 passing `--test`, measure |
| Sun 29 Nov | opt Step 2 passing `--test`, measure, profile opt |
| Mon 30 Nov | PR `merge` -> `main`; final numbers on the RTX 4060 machine; notes to D |
| Tue 1 Dec | Slides, rehearse Q&A, help with the report |
| Wed 2 Dec | Submission |

## 8. What I (Claude) will do vs. what needs you

- **Claude:** write both kernels, run `--test`, profile and benchmark on this laptop,
  write the design note, commit on the `merge` branch locally. **No push** until you say so.
- **You:** enable GPU performance counter access in the NVIDIA Control Panel (a Windows
  system setting, needed for ncu); decide
  when to push / open the PR; run (or get A to run) the final numbers on the RTX 4060.
