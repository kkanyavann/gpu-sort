# GPU Radix Sort Design Note (Role B)

Owner: Ratchapol Mankongdee (Role B)
Files: `include/radix_scan.cuh`, `src/gpu/radix_naive.cu`, `src/gpu/radix_opt.cu`

This note summarizes the implementation, thread/block mapping, optimization steps, expected profiler signatures, and verification results for the report (Section III-A and Section IV).

---

## 1. Shared Building Block: Device-Wide Exclusive Scan (`include/radix_scan.cuh`)

Both `radix_naive` and `radix_opt` use the exact same recursive reduce-then-scan implementation (`exclusive_scan`) for Stage 2 of every radix pass. Keeping the scan identical ensures that timing and profiler comparisons isolate the histogram and scatter optimizations.

- **Block tile**: 256 threads x 4 counters = 1024 counters per block (`scan_tiles`).
- **Intra-block scan**: warp-level inclusive shuffle scan (`__shfl_up_sync`) followed by a single-warp scan over the 8 warp totals in shared memory (`block_exclusive_scan`).
- **Multi-block recursion**: if `m > 1024`, tile totals are written to scratch memory, scanned recursively, and added back via `add_tile_offsets`.
- **Workspace**: pre-allocated once by the harness via `scan_tmp_elems(counters)`; zero dynamic allocations inside `run()`.

---

## 2. Baseline: `radix_naive` (`src/gpu/radix_naive.cu`)

Least-Significant-Digit (LSD) radix sort processing **4 bits per pass** (`kRadix = 16`), **8 passes** for 32-bit unsigned keys. Keys ping-pong between `d_keys` and the workspace buffer; since 8 is even, the final sorted output lands back in `d_keys` without an extra copy.

Each pass runs three stages over blocks of `kBlock = 256` threads (1 key per thread, `nb = ceil(n / 256)` blocks):

1. **`histogram_naive`**: after zeroing the counter array with `cudaMemsetAsync`, each thread extracts its 4-bit digit `d = (key >> shift) & 15` and executes `atomicAdd(&hist[d * nb + blockIdx.x], 1u)` directly in global memory. Counters are stored in **digit-major** layout `[digit][block]`.
2. **`exclusive_scan`**: scans all `16 * nb` counters in place so `hist[d * nb + b]` holds the exact global output offset where block `b` begins writing keys with digit `d`.
3. **`scatter_naive`**: computes each key's stable local rank among earlier keys in the same block with the same digit:
   - Intra-warp rank via `__match_any_sync(0xffffffffu, d)` and `__popc` on lower lanes.
   - Inter-warp prefix via shared memory `s_cnt[8][16]`.
   - Writes directly to global memory: `out[offsets[d * nb + blockIdx.x] + rank] = key`.

### Bottlenecks targeted by `radix_opt`
1. **Global atomic contention in Stage 1**: up to 256 threads per block contend on the same 16 global counters (especially severe on low-entropy `dup` inputs where many threads hit the exact same address).
2. **Uncoalesced scattered global stores in Stage 3**: threads within a warp hold different digits and jump across up to 16 distant output regions, generating many memory sectors per store instruction.
3. **High pass count (8 passes)**: every pass reads `n` keys twice (histogram + scatter) and writes `n` keys once, totaling `24n` key memory accesses across 8 passes, plus fine-grained `16 * ceil(n / 256)` scan counters.

---

## 3. Optimized Version: `radix_opt` (`src/gpu/radix_opt.cu`)

We optimize the baseline in two incremental steps so each optimization's impact can be measured independently:

### Step 1: Coarse 4096-Key Tiles + Privatized Shared-Memory Histogram + Block-Local Counting Sort Before Scatter (4 bits/pass)
- **Thread/tile mapping**: `kThreads = 256`, `kItems = 16` keys per thread (`kTile = 4096` keys per block, 16x coarser than naive). This immediately shrinks the global histogram array and scan problem size by **16x** (`nt = ceil(n / 4096)`) and eliminates `cudaMemsetAsync` because `count_tiles` overwrites every counter unconditionally.
- **Privatized per-warp shared-memory histograms (`count_tiles`)**: each warp accumulates counts into its own `s_hist[warp][kRadix]` table in shared memory using fast shared atomics, reducing contention across warps. Threads then sum across the 8 warps and write one coalesced value per `(digit, tile)` to global memory.
- **Block-local counting sort in shared memory (`scatter_tiles`)**:
  - Keys are loaded in striped coalesced order (`base + k * 256 + tid`) across `k = 0..15` rounds.
  - In each round, intra-warp peer matching (`__match_any_sync`) + per-warp counts (`s_warp`) + running round totals (`s_run`) give every key its exact stable rank `0 .. count(d)-1` within the 4096-key tile.
  - Threads scan the tile's digit counts (`block_exclusive_scan`) to find `s_start[d]` in shared memory and reorder all 4096 keys into `s_tile[4096]` in **contiguous digit order**.
  - Finally, consecutive threads read consecutive sorted keys `s_tile[j]` and write to `out[s_base[d] + (j - s_start[d])]`. Adjacent threads now write to adjacent global addresses (except at the rare bucket boundary), turning scattered global writes into **coalesced** global stores.

*(To build Step 1 alone for ablation benchmarking, checkout commit `4dbebab` or set `constexpr int kBits = 4;` in `src/gpu/radix_opt.cu`.)*

### Step 2: Wider 8-Bit Radix (`kBits = 8`, `kRadix = 256`, 4 passes)
- Widening the digit from 4 bits to 8 bits cuts the number of passes in half (**8 passes -> 4 passes**), halving global key reads and writes from `24n` to `12n` elements.
- Because Step 1 already coarsened tiles to 4096 keys, 256 buckets per tile still average 16 keys per bucket and keep the global counter array small (`256 * ceil(n / 4096) = n / 16` counters, identical in size to naive's `16 * ceil(n / 256)`!).
- Shared memory per block in `scatter_tiles`:
  - `s_tile`: `4096 * 4 B = 16 KiB`
  - `s_warp`: `8 * 256 * 4 B = 8 KiB`
  - `s_run`, `s_start`, `s_base`, `s_wsum`: `~3 KiB`
  - Total `~27 KiB` per block, fitting comfortably inside the 48 KiB default per-block shared memory on Turing/Ampere/Ada (`sm_75`–`sm_89`).

---

## 4. What to Look For in Nsight Profiles (RTX 4060, Role D)

Commands for Role A / Role D on the benchmark machine (2^24 keys):

```powershell
ncu --set full -o profiles\radix_naive_2p24 bin\bench.exe --algo radix_naive --sizes 2^24 --reps 1 --warmup 0 --no-check
ncu --set full -o profiles\radix_opt_2p24   bin\bench.exe --algo radix_opt   --sizes 2^24 --reps 1 --warmup 0 --no-check
nsys profile -o profiles\radix_naive_2p24   bin\bench.exe --algo radix_naive --sizes 2^24 --reps 3 --no-check
nsys profile -o profiles\radix_opt_2p24     bin\bench.exe --algo radix_opt   --sizes 2^24 --reps 3 --no-check
```

| Metric / View | `radix_naive` (expected) | `radix_opt` (expected) |
|---|---|---|
| `nsys` passes & kernel launches | 8 passes (`memset` + `histogram` + scan + `scatter`) | 4 passes (`count_tiles` + scan + `scatter_tiles`, no `memset`) |
| Stage 1 (`histogram_naive` vs `count_tiles`) | Global atomic stalls / L2 atomic serialization (spikes on `dup` input) | Shared-memory atomics per warp; higher memory bandwidth utilization, insensitive to `dup` |
| Stage 3 global store coalescing (`L1/TEX sectors per global store`) | High sectors/request (up to 16 scattered streams per warp) | Near ideal (~4 sectors per 32-thread 4B store) due to shared-memory pre-sorting |
| Total DRAM bytes read + written | ~2x higher (8 passes over keys) | ~50% lower (4 passes over keys) |

---

## 5. Sanity Verification & Dev Timings (Tesla T4 on Colab — Not for Reported Tables)

Verified on Tesla T4 (`sm_75`, CUDA 13.0) before opening the PR:
- `bin/bench --test --algo radix_naive,radix_opt`: **144/144 PASS** (18 sizes including non-powers-of-two like `1000003`, across `uniform`, `sorted`, `reverse`, `dup`), plus Step 1 (`kBits = 4`): **72/72 PASS**.
- Extra boundary sizes (`1, 2, 255, 256, 257, 4095, 4096, 4097, 8191, 8193, 1048577, 16777217` x 4 distributions): **0 failures**.
- `compute-sanitizer --tool memcheck` (`1000003`, `4097`, `uniform` & `dup`): **0 errors**.
- `compute-sanitizer --tool racecheck` (`70000`, `uniform` & `dup`): **0 hazards**.

Rough same-GPU kernel medians (`kernel_ms`, Tesla T4 — **Role A's RTX 4060 run produces the official report numbers**):

| Input (`n = 2^24`) | `radix_naive` | `radix_opt` Step 1 (4-bit) | `radix_opt` Step 1+2 (8-bit) | `thrust::sort` |
|---|---:|---:|---:|---:|
| `uniform` | 26.29 ms | 17.71 ms (1.48x) | **9.55 ms (2.75x)** | 4.40 ms |
| `sorted` | 26.50 ms | 17.50 ms (1.51x) | **8.64 ms (3.07x)** | 3.77 ms |
| `reverse` | 26.48 ms | 13.13 ms (2.02x) | **8.87 ms (2.99x)** | 3.73 ms |
| `dup` (16 values) | 45.51 ms | 13.43 ms (3.39x) | **7.76 ms (5.86x)** | 2.98 ms |

Key observations for the report:
1. **`dup` input exposes global atomic contention in `radix_naive`**: naive slows down from 26.5 ms to 45.5 ms because threads collide on a handful of global histogram counters; Step 1's per-warp shared-memory histogram completely removes that penalty (3.39x speedup from Step 1 alone).
2. **Step 1 + Step 2 compound cleanly**: Step 1 fixes atomic contention and uncoalesced scatter (~1.5x–3.4x), and Step 2 halves the pass count from 8 to 4 for another ~1.8x–2.0x speedup, reaching **2.75x–5.86x** over `radix_naive`.
3. **Remaining gap to `thrust::sort` (~2.2x)**: Thrust dispatches to CUB's `DeviceRadixSort` (Onesweep), which fuses global prefix computation into a single decoupled look-back pass (eliminating the separate `count_tiles` read pass and global scan launches, cutting key traffic from `3n` to `2n` per pass).

---

## 6. Limitations & Trade-Offs (for Section III-A / V and Q&A)

- **Three kernels per pass vs single-pass Onesweep**: each pass reads keys twice (`count_tiles` + `scatter_tiles`) and writes once (`3n` per pass), whereas CUB Onesweep reads once and writes once (`2n` per pass) using chained tile look-back. We chose reduce-then-scan to avoid forward-progress deadlock hazards across GPU architectures while keeping stage timings easy to inspect in Nsight.
- **Shared-memory capacity limits tile size and radix width**: 8-bit radix with 4096-key tiles uses ~27 KiB of shared memory per block (1 block per SM on 48 KiB default configurations). Going to 16-bit radix (`kRadix = 65536`) would exceed shared memory.
- **Fixed key type**: LSD radix sort relies on bitwise digit extraction (`uint32_t` here; signed integers or IEEE-754 floats require sign/exponent bit-flipping transformations, and arbitrary structs with custom comparators require comparison sorts like Merge Sort).
