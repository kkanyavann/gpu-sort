// merge_opt.cu -- GPU merge sort, optimized version
// Owner: C (Nipitpon Pakmaruek)
//
// Same bottom-up merge sort and the same tie rule as merge_naive (equal keys
// from the left run go first, so every output slot has one writer and the
// sort is stable). Optimization, Step 1:
//
// Step 1 -- block-local sort in shared memory.
//   merge_naive spends its first log2(T) levels (w = 1 .. T/2) making full
//   passes over global memory. Here each block loads one tile of T = 2048 keys
//   coalesced into shared memory, runs those 11 levels in shared memory, and
//   writes the sorted tile back coalesced: 11 global passes become 1.
//   The global levels then start at w = T (16 global passes instead of 27 at 2^27).
//   The last, partial tile is padded with UINT32_MAX. Because the sort is
//   stable, the padding (which sits after every real key) stays behind any
//   real UINT32_MAX keys and is simply not written back.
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

// ---- Global levels (w >= kTile): same kernel as merge_naive -----------------
__global__ void merge_level(const uint32_t* __restrict__ in, uint32_t* __restrict__ out,
                            size_t n, size_t w) {
    size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (i >= n) return;

    size_t start = i & ~(2 * w - 1);
    size_t mid   = min(start + w, n);
    size_t end   = min(start + 2 * w, n);
    uint32_t x = in[i];

    size_t pos = (i < mid) ? (i - start) + rank_in(in + mid, end - mid, x, true)
                           : (i - mid) + rank_in(in + start, mid - start, x, false);
    out[start + pos] = x;
}

size_t merge_opt_ws(size_t n) {
    return n * sizeof(uint32_t);  // second buffer for the ping-pong
}

void merge_opt_run(uint32_t* d_keys, size_t n, void* d_workspace) {
    uint32_t* src = d_keys;
    uint32_t* dst = static_cast<uint32_t*>(d_workspace);

    block_sort<<<static_cast<unsigned>(div_up(n, kTile)), kThreads>>>(src, dst, n);
    CUDA_CHECK_LAUNCH();
    { uint32_t* t = src; src = dst; dst = t; }

    unsigned grid = static_cast<unsigned>(div_up(n, 256));
    for (size_t w = kTile; w < n; w *= 2) {
        merge_level<<<grid, 256>>>(src, dst, n, w);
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
