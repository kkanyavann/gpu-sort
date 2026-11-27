# GPU merge sort: design note (Role C, for the report and slides)

Author: Nipitpon Pakmaruek (C). Code: `src/gpu/merge_naive.cu`, `src/gpu/merge_opt.cu`.
For D (Jiraphan, profiling and report): this covers the kernel design, thread/block mapping, the two
optimizations with their rationale, and what to look for in the profiles. All
numbers in the report must come from the RTX 4060 run, not from this note.

## 1. Problem

Sort `n` 32-bit unsigned keys on the GPU, in place, ascending, `n` from 2^10 to 2^27.
Merge sort is the **comparison-based** algorithm of the project (radix sort is the
non-comparison one). Bottom-up merge sort fits the GPU because every level is one
big data-parallel step: all pairs of runs can be merged at the same time.

Both versions:
- Run `ceil(log2 n)` levels. At the level with run width `w`, the runs `[s, s+w)` (A) and
  `[s+w, s+2w)` (B), clipped to `n`, are merged into `[s, s+2w)`.
- Alternate between `d_keys` and one workspace buffer of `n` keys. If the last level writes
  into the workspace, one device-to-device copy brings the result back.
- Use the same **tie rule**: equal keys from A go before equal keys from B. Every output slot
  then has exactly one writer (no races, exact with duplicates), and the sort is stable.
- Work for any `n >= 1`. Inputs that are not a power of two give short or missing B runs.
  A run with no partner is copied unchanged.

## 2. Baseline: `merge_naive`

**Mapping:** one kernel launch per level, **one thread per key**, 256 threads per block,
`ceil(n/256)` blocks.

The thread holding key `x` at index `i` computes where `x` goes in the merged run:

```
x in A:  out = start + (i - start) + #{ b in B : b <  x }   // lower_bound in B
x in B:  out = start + (i - mid)   + #{ a in A : a <= x }   // upper_bound in A
```

The count is a binary search over the partner run **in global memory**.
- Work: `O(log w)` per key per level, so `O(n log^2 n)` in total.
- Global passes: `ceil(log2 n)` full read+write passes (24 at 2^24, 27 at 2^27).

Expected bottlenecks (hypotheses that the profiles should confirm or reject):
1. **Many global passes.** Every level reads and writes all `n` keys.
2. **Binary search in global memory.** Each thread makes up to `log2 w` (up to 26)
   *dependent* loads at data-dependent addresses. Each load waits for the one before it,
   so the kernel should be latency bound. Expect stalls on memory dependencies
   ("long scoreboard") and poorly coalesced loads.
3. **Scattered stores.** The output index depends on the rank, so neighbouring threads
   write to unrelated addresses.
4. **Later levels cost more.** The search depth grows with `w`, so per-level kernel time
   should *increase* from level to level. The nsys timeline should show this.
5. **Launch overhead at small `n`.** There is one launch per level, and at 2^10 the kernels
   are tiny. This matters for "at what size does the GPU beat the CPU".

## 3. Optimized: `merge_opt`

The algorithm and the tie rule stay the same as the baseline, so the comparison is fair.
Two changes, committed separately so each can be measured on its own:

| Step | Commit | Targets bottleneck |
|---|---|---|
| 1. Shared-memory block sort | `e2b9f38` | 1 (passes over global memory at small `w`) |
| 2. Merge-path partitioned global merges | `8772083` | 2, 3, 4 (global binary search, scattered access) |

### Step 1: block-local sort in shared memory

- **Mapping:** one block of 256 threads per **tile of T = 2048 keys** (8 keys per thread).
- The block loads its tile into shared memory with coalesced reads. The last tile is padded
  with `UINT32_MAX`.
- It runs the first 11 merge levels (`w = 1 .. 1024`) entirely in shared memory, using the
  same rank formula as the baseline, with `__syncthreads()` between levels and two shared
  buffers (16 KB per block).
- It writes the sorted tile back with coalesced stores, skipping the padding. Because the
  sort is stable, the padding stays behind any real `UINT32_MAX` keys.
- **Effect:** the first 11 global passes become 1. Global levels start at `w = 2048`:
  13 global levels at 2^24 instead of 24, and 16 at 2^27 instead of 27.

### Step 2: merge-path partitioning for the global levels (`w >= 2048`)

Each level's output is cut into tiles of T = 2048 keys. Since `2w` is a multiple of T,
a tile never crosses a run boundary.

1. **`merge_partition`** (one thread per output tile). The first `d` outputs of
   `merge(A, B)` take some number of keys from A and the rest from B. One binary search along
   the "merge path" diagonal finds how many come from A, using the same A-first tie rule.
   The split point is stored in the workspace (`n/2048 + 1` extra `uint32_t`).
   This costs `n/2048` searches per level instead of `n`.
2. **`merge_tiles`** (one block of 256 threads per output tile):
   - The block reads its two split points and loads its A slice and B slice, at most
     2048 keys together, into shared memory with **coalesced** reads.
   - Each thread finds its own sub-diagonal (output `8*tid`) with a binary search in
     **shared memory**, then merges 8 keys sequentially.
   - The 2048 outputs go to a shared buffer and are written back with **coalesced** stores.

**Effect:** per global level, global traffic is about one coalesced read and one coalesced
write per key. Every per-key search now runs in shared memory, and the work per level is
`O(n)` instead of `O(n log w)`. Per-level time should be roughly **constant** across
levels instead of growing.

**Rough check, not for the report.** On the development laptop (RTX 2050, VRAM clock
stuck at 800 MHz, GPU shared with other work), Step 1 gave about 1.2x over the baseline.
Step 1+2 gave about 2-2.5x over the baseline at 2^20-2^27. Step 1 helps little because most
of the baseline's time is in the late, deep-search levels, which only Step 2 fixes.

## 4. What to look for in the profiles (RTX 4060)

Profile at 2^24 (`--reps 1 --warmup 0 --no-check`, commands in `merge_sort_plan.md` §3):
`merge_naive`, `merge_opt` at `e2b9f38` (Step 1 only), and `merge_opt` at `HEAD`.

| Where in Nsight | merge_naive (expected) | merge_opt Step 2 (expected) |
|---|---|---|
| nsys timeline, time per level | grows with `w` | about flat across levels |
| ncu Memory Workload Analysis: global load sectors per request | high (scattered) | close to ideal (coalesced) |
| ncu Memory Workload Analysis: DRAM throughput, % of peak | low, since it is latency bound | higher, closer to bandwidth bound |
| ncu Warp State Statistics: top stall reason | Stall Long Scoreboard (waiting on global loads) | lower long scoreboard; barrier/shared-memory stalls show up instead |
| ncu Source Counters: uncoalesced global accesses | flagged on the binary-search load and the store | few or none |
| ncu shared memory bank conflicts | n/a (no shared memory) | present (see limitations) |
| Number of kernel launches at 2^24 | 24 | 1 + 2x13 = 27, but each one does far less work per key |

If a profile does not match a row above, say so in the report and use the measured value.
These are predictions, not results.

## 5. Limitations and trade-offs (for the report and the Q&A)

- **Merge sort vs radix sort.** Merge sort needs `log2 n` levels, which grow with `n`.
  Radix sort needs a fixed `32 / bits` passes (4-8). Merge sort also compares keys and
  branches on data, while radix sort only counts digits. So radix sort (and `thrust::sort`,
  which uses CUB's radix sort for `uint32_t`) should stay faster for plain integer keys.
  Merge sort's advantages: it works for any comparable key type with a custom comparator,
  and it is stable.
- **Shared-memory bank conflicts in `merge_tiles`.** Each thread writes 8 consecutive outputs,
  so in each step threads write 8 words apart, and the merge reads data-dependent addresses.
  A fix would be a register-based merge with a transposed store. Not done, because of time.
- **`block_sort` does `O(T log^2 T)` work** (a rank search per key per level). A sorting
  network inside each thread's registers for the first levels would cut that.
- **T = 2048 and 256 threads were not tuned.** They were chosen to fit 16 KB of shared
  memory per block with good occupancy.
- **Small `n`:** launch overhead dominates both versions below about 2^14.
- **Timing:** `kernel_ms` excludes transfers. `e2e_ms` includes the host-to-device and
  device-to-host copies over PCIe, which add the same cost to every GPU sort.
- **Scope:** keys only (no key-value pairs), and 32-bit unsigned integers only.

## 6. Verification

- `bin/bench --test --algo merge_naive` and `--algo merge_opt`: 18 sizes x 4 distributions
  (uniform, sorted, reverse, 16-value duplicates), exact element-by-element comparison with
  `std::sort`. 72/72 pass for both.
- Extra sizes around the tile boundaries: 1, 2, 3, 2047, 2048, 2049, 4095, 4097,
  2^20+1, all distributions. All pass.
- `compute-sanitizer` memcheck (1000003 and 2049 keys, duplicates) and racecheck: 0 errors,
  0 hazards.

## 7. Suggested slide (one)

**"GPU merge sort: from global binary search to merge path"**
- Left: the baseline. One thread per key, binary search in global memory,
  `log2 n` global passes, latency bound.
- Middle: Step 1. Sort 2048-key tiles in shared memory, which removes 11 global passes.
- Right: Step 2. One search per 2048-key tile, coalesced loads into shared memory,
  and the merge done in shared memory.
- Bottom: before/after kernel time at 2^24 and 2^27 from the RTX 4060 CSV, plus the
  sectors-per-request and stall-reason change from ncu.
