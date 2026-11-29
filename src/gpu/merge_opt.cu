// merge_opt.cu -- GPU merge sort, optimized version
// Owner: C (Nipitpon Pakmaruek)
//
// Same bottom-up merge sort and the same tie rule as merge_naive (equal keys
// from the left run go first, so every output slot has one writer and the
// sort is stable). Two optimizations, each measured on its own:
//
// Step 1 -- block-local sort in shared memory.
//   merge_naive spends its first log2(T) levels (w = 1 .. T/2) making full
//   passes over global memory. Here each block loads one tile of T = 2048 keys
//   coalesced into shared memory, runs those 11 levels in shared memory, and
//   writes the sorted tile back coalesced: 11 global passes become 1.
//   The global levels then start at w = T: at 2^27 that is 1 block-sort pass +
//   16 merge levels = 17 passes over global memory instead of 27.
//   The last, partial tile is padded with UINT32_MAX. Because the sort is
//   stable, the padding (which sits after every real key) stays behind any
//   real UINT32_MAX keys and is simply not written back.
//
// Step 2 -- merge-path partitioning for the global levels (w >= T).
//   In merge_naive every thread binary-searches the partner run in global
//   memory: log2(w) dependent, scattered loads per key (up to 26), plus a
//   scattered store. Here the output of each level is cut into tiles of T keys.
//   - merge_partition: one thread per output tile finds, with one binary
//     search along the merge-path diagonal, how many of the tile's keys come
//     from run A (the rest come from B). Split points go to the workspace.
//   - merge_tiles: one block per output tile loads its A slice and B slice
//     coalesced into shared memory; each thread finds its own 8-key
//     sub-diagonal in shared memory and merges 8 keys sequentially; the
//     output tile is written back coalesced.
//   Per level, global traffic is now about one coalesced read and one
//   coalesced write per key, and all per-key searches run in shared memory.
//   Tiles never cross a run boundary because 2w is a multiple of T.
#include <cstdint>

#include "cuda_check.cuh"
#include "sort_api.h"

namespace {

constexpr int kThreads = 256;               // threads per block
constexpr int kItems   = 8;                 // keys per thread
constexpr int kTile    = kThreads * kItems; // 2048 keys per block tile

// Number of elements in a[0..len) that are < x (strict) or <= x (!strict).
template <typename Idx>
__device__ __forceinline__ Idx rank_in(const uint32_t* a, Idx len, uint32_t x, bool strict) {
    Idx lo = 0, hi = len;
    while (lo < hi) {
        Idx mid = (lo + hi) >> 1;
        uint32_t v = a[mid];
        bool go_right = strict ? (v < x) : (v <= x);
        if (go_right) lo = mid + 1;
        else          hi = mid;
    }
    return lo;
}

// ---- Step 1: sort each tile of kTile keys in shared memory -------------------
__global__ void __launch_bounds__(kThreads)
block_sort(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, size_t n) {
    __shared__ uint32_t buf[2][kTile];

    size_t base = blockIdx.x * size_t(kTile);
    int valid = static_cast<int>(min(size_t(kTile), n - base));

    // Coalesced load; pad the tail with the largest key.
    for (int k = 0; k < kItems; ++k) {
        int i = k * kThreads + threadIdx.x;
        buf[0][i] = (i < valid) ? in[base + i] : UINT32_MAX;
    }
    __syncthreads();

    int s = 0;  // index of the buffer holding the current runs
    for (int w = 1; w < kTile; w *= 2) {
        const uint32_t* src = buf[s];
        uint32_t* dst = buf[s ^ 1];
        for (int k = 0; k < kItems; ++k) {
            int i = k * kThreads + threadIdx.x;
            int start = i & ~(2 * w - 1);
            int mid = start + w;
            uint32_t x = src[i];
            int pos = (i < mid) ? (i - start) + rank_in(src + mid, w, x, /*strict=*/true)
                                : (i - mid) + rank_in(src + start, w, x, /*strict=*/false);
            dst[start + pos] = x;
        }
        __syncthreads();
        s ^= 1;
    }

    // Coalesced store of the real keys only.
    for (int k = 0; k < kItems; ++k) {
        int i = k * kThreads + threadIdx.x;
        if (i < valid) out[base + i] = buf[s][i];
    }
}

// ---- Step 2: merge-path partitioned global levels ---------------------------

// Merge path with A priority on ties: the number of keys taken from A among
// the first `diag` outputs of merge(A[0..la), B[0..lb)).
template <typename Idx>
__device__ __forceinline__ Idx merge_path(const uint32_t* a, Idx la, const uint32_t* b, Idx lb,
                                          Idx diag) {
    Idx lo = diag > lb ? diag - lb : 0;
    Idx hi = diag < la ? diag : la;
    while (lo < hi) {
        Idx m = (lo + hi) >> 1;
        if (a[m] <= b[diag - 1 - m]) lo = m + 1;  // a[m] is among the first diag outputs
        else                         hi = m;
    }
    return lo;
}

// Bounds of the merged run that contains global output position g at width w.
struct Run { size_t start, mid, end; };
__device__ __forceinline__ Run run_of(size_t g, size_t n, size_t w) {
    size_t start = g & ~(2 * w - 1);
    return {start, min(start + w, n), min(start + 2 * w, n)};
}

// One thread per output tile: split[t] = keys of tile t that come before it from A.
__global__ void merge_partition(const uint32_t* __restrict__ in, uint32_t* __restrict__ split,
                                size_t n, size_t w, size_t tiles) {
    size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (t >= tiles) return;
    size_t g = t * kTile;
    Run r = run_of(g, n, w);
    split[t] = static_cast<uint32_t>(merge_path(in + r.start, r.mid - r.start,
                                                in + r.mid, r.end - r.mid, g - r.start));
}

// One block per output tile of kTile keys.
__global__ void __launch_bounds__(kThreads)
merge_tiles(const uint32_t* __restrict__ in, uint32_t* __restrict__ out,
            const uint32_t* __restrict__ split, size_t n, size_t w) {
    __shared__ uint32_t s_in[kTile];
    __shared__ uint32_t s_out[kTile];

    size_t t = blockIdx.x;
    size_t g = t * kTile;
    Run r = run_of(g, n, w);
    size_t la_run = r.mid - r.start;
    size_t d0 = g - r.start;                        // tile's diagonal range in this run
    size_t d1 = min(g + kTile, r.end) - r.start;
    size_t a0 = split[t];
    size_t a1 = (r.start + d1 == r.end) ? la_run : split[t + 1];
    size_t b0 = d0 - a0, b1 = d1 - a1;
    int la = static_cast<int>(a1 - a0);
    int lb = static_cast<int>(b1 - b0);
    int total = la + lb;

    // Coalesced load: A slice then B slice, side by side in shared memory.
    const uint32_t* ga = in + r.start + a0;
    const uint32_t* gb = in + r.mid + b0;
    for (int i = threadIdx.x; i < total; i += kThreads)
        s_in[i] = (i < la) ? ga[i] : gb[i - la];
    __syncthreads();

    // Each thread merges kItems outputs starting at its own diagonal.
    const uint32_t* sa = s_in;
    const uint32_t* sb = s_in + la;
    int d = min(static_cast<int>(threadIdx.x) * kItems, total);
    int dend = min(d + kItems, total);
    int ai = merge_path(sa, la, sb, lb, d);
    int bi = d - ai;
    for (; d < dend; ++d) {
        bool take_a = (bi >= lb) || (ai < la && sa[ai] <= sb[bi]);
        s_out[d] = take_a ? sa[ai++] : sb[bi++];
    }
    __syncthreads();

    // Coalesced store.
    for (int i = threadIdx.x; i < total; i += kThreads)
        out[g + i] = s_out[i];
}

size_t merge_opt_ws(size_t n) {
    // Second key buffer for the ping-pong, then one split point per output tile.
    return n * sizeof(uint32_t) + (div_up(n, kTile) + 1) * sizeof(uint32_t);
}

void merge_opt_run(uint32_t* d_keys, size_t n, void* d_workspace) {
    uint32_t* src = d_keys;
    uint32_t* dst = static_cast<uint32_t*>(d_workspace);
    uint32_t* split = static_cast<uint32_t*>(d_workspace) + n;
    size_t tiles = div_up(n, kTile);

    block_sort<<<static_cast<unsigned>(tiles), kThreads>>>(src, dst, n);
    CUDA_CHECK_LAUNCH();
    { uint32_t* t = src; src = dst; dst = t; }

    for (size_t w = kTile; w < n; w *= 2) {
        merge_partition<<<static_cast<unsigned>(div_up(tiles, 256)), 256>>>(src, split, n, w, tiles);
        CUDA_CHECK_LAUNCH();
        merge_tiles<<<static_cast<unsigned>(tiles), kThreads>>>(src, dst, split, n, w);
        CUDA_CHECK_LAUNCH();
        uint32_t* t = src; src = dst; dst = t;
    }
    if (src != d_keys) {
        CUDA_CHECK(cudaMemcpyAsync(d_keys, src, n * sizeof(uint32_t),
                                   cudaMemcpyDeviceToDevice));
    }
}

}  // namespace

extern const SortAlgo MERGE_OPT = {"merge_opt", "merge", "opt", Backend::GPU, /*implemented=*/true, merge_opt_ws, merge_opt_run};
