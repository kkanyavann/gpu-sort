// radix_naive.cu -- GPU radix sort, naive version (the baseline)
// Owner: B (Ratchapol Mankongdee)
//
// LSD radix sort, 4 bits per pass, 8 passes for 32-bit keys. Keys ping-pong
// between d_keys and a second buffer in the workspace; 8 is even, so the
// sorted keys end up back in d_keys. Each pass has three stages:
//
//   1. histogram_naive: one thread per key, blocks of 256 keys. Every thread
//      does atomicAdd(1) on its block's counter for its digit, directly in
//      global memory. Counters are stored digit-major, hist[d * nb + b], so
//      that one exclusive scan over the whole array gives the output offsets.
//   2. exclusive_scan (radix_scan.cuh): hist[d * nb + b] becomes the number of
//      keys with a smaller digit, plus the number of keys with digit d in the
//      blocks before b, i.e. where block b starts writing digit d.
//   3. scatter_naive: each thread finds its rank among the keys of its block
//      that have the same digit and come before it (keeps the sort stable,
//      which LSD radix sort needs), then writes its key straight to
//      out[hist[d * nb + b] + rank].
//
// Rank inside a block: __match_any_sync gives the lanes of the warp with the
// same digit; the rank is the number of those lanes below this one, plus the
// count of that digit in the earlier warps of the block (from shared memory).
//
// Known costs, which radix_opt targets:
//   - Global atomics in stage 1: up to 256 threads hit the same 16 counters.
//   - Scattered stores in stage 3: a warp writes into up to 16 unrelated
//     places in the output, so stores are poorly coalesced.
//   - 8 passes, each reading the keys twice and writing them once.
#include "cuda_check.cuh"
#include "radix_scan.cuh"
#include "sort_api.h"

namespace {

constexpr int kBits = 4;
constexpr int kRadix = 1 << kBits;  // 16 digit values
constexpr int kBlock = 256;         // keys (= threads) per block
constexpr int kWarps = kBlock / 32;

__global__ void __launch_bounds__(kBlock)
histogram_naive(const uint32_t* __restrict__ keys, uint32_t* __restrict__ hist, size_t n,
                int shift, unsigned nb) {
    size_t i = size_t(blockIdx.x) * kBlock + threadIdx.x;
    if (i >= n) return;
    unsigned d = (keys[i] >> shift) & (kRadix - 1);
    atomicAdd(&hist[size_t(d) * nb + blockIdx.x], 1u);
}

__global__ void __launch_bounds__(kBlock)
scatter_naive(const uint32_t* __restrict__ in, uint32_t* __restrict__ out,
              const uint32_t* __restrict__ offsets, size_t n, int shift, unsigned nb) {
    __shared__ uint32_t s_cnt[kWarps][kRadix];  // keys per (warp, digit)
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    size_t i = size_t(blockIdx.x) * kBlock + tid;
    bool valid = i < n;
    uint32_t key = valid ? in[i] : 0u;
    // Threads past the end take a digit no real key has, so they never match
    // a real key. They must stay until __match_any_sync (all 32 lanes).
    int d = valid ? int((key >> shift) & (kRadix - 1)) : kRadix;

    if (tid < kWarps * kRadix) (&s_cnt[0][0])[tid] = 0;
    __syncthreads();

    unsigned peers = __match_any_sync(0xffffffffu, d);
    unsigned rank = __popc(peers & ((1u << lane) - 1));  // same digit, lower lane
    if (valid && rank == 0) s_cnt[warp][d] = __popc(peers);
    __syncthreads();

    if (!valid) return;
    for (int w = 0; w < warp; ++w) rank += s_cnt[w][d];  // same digit, earlier warps
    out[offsets[size_t(d) * nb + blockIdx.x] + rank] = key;
}

size_t radix_naive_ws(size_t n) {
    size_t counters = size_t(kRadix) * div_up(n, kBlock);
    // second key buffer + histogram/offsets + scan scratch
    return (n + counters + scan_tmp_elems(counters)) * sizeof(uint32_t);
}

void radix_naive_run(uint32_t* d_keys, size_t n, void* d_workspace) {
    const unsigned nb = static_cast<unsigned>(div_up(n, kBlock));
    const size_t counters = size_t(kRadix) * nb;
    uint32_t* alt = static_cast<uint32_t*>(d_workspace);
    uint32_t* hist = alt + n;
    uint32_t* scan_tmp = hist + counters;

    uint32_t* src = d_keys;
    uint32_t* dst = alt;
    for (int shift = 0; shift < 32; shift += kBits) {
        CUDA_CHECK(cudaMemsetAsync(hist, 0, counters * sizeof(uint32_t)));
        histogram_naive<<<nb, kBlock>>>(src, hist, n, shift, nb);
        CUDA_CHECK_LAUNCH();
        exclusive_scan(hist, counters, scan_tmp);
        scatter_naive<<<nb, kBlock>>>(src, dst, hist, n, shift, nb);
        CUDA_CHECK_LAUNCH();
        uint32_t* t = src; src = dst; dst = t;
    }
    // 32 / kBits = 8 passes (even): the sorted keys are back in d_keys.
}

}  // namespace

extern const SortAlgo RADIX_NAIVE = {"radix_naive", "radix", "naive", Backend::GPU, /*implemented=*/true, radix_naive_ws, radix_naive_run};
