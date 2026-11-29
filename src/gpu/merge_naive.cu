// merge_naive.cu -- GPU merge sort, naive version (the baseline)
// Owner: C (Nipitpon Pakmaruek)
//
// Bottom-up merge sort with one kernel launch per level, everything in global
// memory. At the level with run width w, the runs [s, s+w) (A) and
// [s+w, s+2w) (B), clipped to n, are merged into [s, s+2w) of the other
// buffer. The two buffers (d_keys and the workspace) swap roles every level.
//
// Thread mapping: one thread per input element. The thread holding x finds
// where x lands in the merged run, from its own index in its run plus its rank
// in the partner run, found with a binary search in global memory:
//   x from A: rank = number of B elements <  x   (lower_bound)
//   x from B: rank = number of A elements <= x   (upper_bound)
// The asymmetric tie rule puts equal keys from A before equal keys from B, so
// every output slot gets exactly one writer (and the sort is stable). A run
// with no partner (B empty) gets rank 0 and is copied unchanged.
//
// Known costs, which merge_opt targets:
//   - ceil(log2 n) full passes over global memory (27 at 2^27).
//   - log2(w) dependent, scattered global loads per thread in the binary
//     search: poorly coalesced and latency bound.
//   - Scattered writes, since the output index depends on the rank.
//   - One launch per level, which dominates at small n.
#include "cuda_check.cuh"
#include "sort_api.h"

namespace {

constexpr int kBlock = 256;

// Number of elements in a[0..len) that are < x (strict) or <= x (!strict).
__device__ __forceinline__ size_t rank_in(const uint32_t* a, size_t len, uint32_t x,
                                          bool strict) {
    size_t lo = 0, hi = len;
    while (lo < hi) {
        size_t mid = (lo + hi) >> 1;
        uint32_t v = a[mid];
        bool go_right = strict ? (v < x) : (v <= x);
        if (go_right) lo = mid + 1;
        else          hi = mid;
    }
    return lo;
}

// One merge level: run width w (a power of two), in -> out.
__global__ void merge_level(const uint32_t* __restrict__ in, uint32_t* __restrict__ out,
                            size_t n, size_t w) {
    size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (i >= n) return;

    size_t start = i & ~(2 * w - 1);              // start of the merged run (w is a power of 2)
    size_t mid   = min(start + w, n);             // end of A, start of B
    size_t end   = min(start + 2 * w, n);         // end of B
    uint32_t x = in[i];

    size_t pos;
    if (i < mid) {  // x is in A
        pos = (i - start) + rank_in(in + mid, end - mid, x, /*strict=*/true);
    } else {        // x is in B
        pos = (i - mid) + rank_in(in + start, mid - start, x, /*strict=*/false);
    }
    out[start + pos] = x;
}

size_t merge_naive_ws(size_t n) {
    return n * sizeof(uint32_t);  // second buffer for the ping-pong
}

void merge_naive_run(uint32_t* d_keys, size_t n, void* d_workspace) {
    uint32_t* src = d_keys;
    uint32_t* dst = static_cast<uint32_t*>(d_workspace);
    unsigned grid = static_cast<unsigned>(div_up(n, kBlock));

    for (size_t w = 1; w < n; w *= 2) {
        merge_level<<<grid, kBlock>>>(src, dst, n, w);
        CUDA_CHECK_LAUNCH();
        uint32_t* t = src; src = dst; dst = t;
    }
    // After an odd number of levels the sorted keys are in the workspace.
    if (src != d_keys) {
        CUDA_CHECK(cudaMemcpyAsync(d_keys, src, n * sizeof(uint32_t),
                                   cudaMemcpyDeviceToDevice));
    }
}

}  // namespace

extern const SortAlgo MERGE_NAIVE = {"merge_naive", "merge", "naive", Backend::GPU, /*implemented=*/true, merge_naive_ws, merge_naive_run};
