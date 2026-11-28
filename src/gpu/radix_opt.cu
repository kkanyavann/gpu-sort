// radix_opt.cu -- GPU radix sort, optimized version
// Owner: B (Ratchapol Mankongdee)
//
// Same LSD radix sort as radix_naive (histogram -> exclusive scan -> stable
// scatter, digit-major counters, the same scan from radix_scan.cuh). Changes,
// each aimed at one cost of the naive version and measured on its own:
//
// Step 1 -- tiles + shared-memory histogram + block-local sort before scatter.
//   Each block owns a tile of kTile = 256 threads x 16 keys = 4096 keys.
//   - count_tiles counts the tile's digits with shared-memory atomics in one
//     sub-histogram per warp, then writes one counter per digit to global
//     memory. The naive version did one global atomic per key.
//   - scatter_tiles loads the tile (coalesced), computes every key's stable
//     rank inside the tile, and first writes the keys into shared memory in
//     digit order (a local counting sort). Then consecutive threads read
//     consecutive sorted keys and store them to the output. Keys with the same
//     digit go to consecutive addresses, so the stores are coalesced, instead
//     of every warp writing into up to 16 unrelated places.
//   - The tiles are 16x larger than the naive 256-key blocks, so there are
//     16x fewer counters to scan.
//
// Step 2 -- 8 bits per pass instead of 4 (kBits below).
//   4 passes instead of 8: the keys are read twice and written once per pass,
//   so this halves global memory traffic for the keys. It costs 256 instead
//   of 16 counters per tile (the tiles are big enough to keep the scan small:
//   n/16 counters) and 8 KiB of shared memory for the per-warp counts.
//
// Rank inside a tile (stable): key k of thread t sits at tile index
// k * kThreads + t (striped, so loads and stores are coalesced). Keys are
// ranked in rounds k = 0..kItems-1. In each round, rank = keys with the same
// digit in earlier rounds (s_run) + in earlier warps of this round (s_warp) +
// in lower lanes of this warp (__match_any_sync). That is exactly the number
// of earlier keys in the tile with the same digit.
#include "cuda_check.cuh"
#include "radix_scan.cuh"
#include "sort_api.h"

namespace {

constexpr int kBits = 4;                 // Step 1: 4 bits/pass (8 passes)
constexpr int kRadix = 1 << kBits;       // digit values per pass
constexpr int kThreads = 256;            // block_exclusive_scan needs exactly 256
constexpr int kWarps = kThreads / 32;
constexpr int kItems = 16;               // keys per thread
constexpr int kTile = kThreads * kItems; // 4096 keys per block
static_assert(32 % kBits == 0 && (32 / kBits) % 2 == 0,
              "an even number of passes leaves the result in d_keys");
static_assert(kRadix <= kThreads, "the tile scan gives one digit per thread");

__device__ __forceinline__ int digit_of(uint32_t key, int shift) {
    return int((key >> shift) & (kRadix - 1));
}

// Stage 1: hist[d * nt + t] = number of keys with digit d in tile t.
__global__ void __launch_bounds__(kThreads)
count_tiles(const uint32_t* __restrict__ keys, uint32_t* __restrict__ hist, size_t n, int shift,
            unsigned nt) {
    __shared__ uint32_t s_hist[kWarps][kRadix];  // one sub-histogram per warp
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const size_t base = size_t(blockIdx.x) * kTile;

    for (int j = tid; j < kWarps * kRadix; j += kThreads) (&s_hist[0][0])[j] = 0;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
        size_t i = base + k * kThreads + tid;
        if (i < n) atomicAdd(&s_hist[warp][digit_of(keys[i], shift)], 1u);
    }
    __syncthreads();
    for (int d = tid; d < kRadix; d += kThreads) {
        uint32_t sum = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += s_hist[w][d];
        hist[size_t(d) * nt + blockIdx.x] = sum;
    }
}

// Stage 3: stable local sort of the tile in shared memory, then coalesced scatter.
__global__ void __launch_bounds__(kThreads)
scatter_tiles(const uint32_t* __restrict__ in, uint32_t* __restrict__ out,
              const uint32_t* __restrict__ offsets, size_t n, int shift, unsigned nt) {
    __shared__ uint32_t s_tile[kTile];           // the tile in digit order
    __shared__ uint32_t s_warp[kWarps][kRadix];  // this round: keys per (warp, digit)
    __shared__ uint32_t s_run[kRadix];           // earlier rounds: keys per digit
    __shared__ uint32_t s_start[kRadix];         // where digit d starts in s_tile
    __shared__ uint32_t s_base[kRadix];          // where digit d of this tile goes in out
    __shared__ uint32_t s_wsum[8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const unsigned lower_lanes = (1u << lane) - 1;
    const size_t base = size_t(blockIdx.x) * kTile;

    for (int j = tid; j < kWarps * kRadix; j += kThreads) (&s_warp[0][0])[j] = 0;
    for (int d = tid; d < kRadix; d += kThreads) s_run[d] = 0;

    uint32_t key[kItems];
    uint32_t rank[kItems];
    int dig[kItems];
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
        size_t i = base + k * kThreads + tid;
        bool valid = i < n;
        key[k] = valid ? in[i] : 0u;
        dig[k] = valid ? digit_of(key[k], shift) : kRadix;  // past the end: matches no real key
        __syncthreads();  // s_warp cleared and s_run updated by the previous round

        unsigned peers = __match_any_sync(0xffffffffu, dig[k]);
        unsigned r = __popc(peers & lower_lanes);
        if (valid && r == 0) s_warp[warp][dig[k]] = __popc(peers);
        __syncthreads();

        if (valid) {
            r += s_run[dig[k]];
            for (int w = 0; w < warp; ++w) r += s_warp[w][dig[k]];
        }
        rank[k] = r;
        __syncthreads();  // everyone has read s_run / s_warp for this round

        for (int d = tid; d < kRadix; d += kThreads) {  // the owner of column d folds and clears it
            uint32_t sum = 0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                sum += s_warp[w][d];
                s_warp[w][d] = 0;
            }
            s_run[d] += sum;
        }
    }
    __syncthreads();  // s_run[d] = keys with digit d in this tile

    uint32_t cnt = tid < kRadix ? s_run[tid] : 0u;
    uint32_t total;
    uint32_t start = block_exclusive_scan(cnt, s_wsum, &total);
    if (tid < kRadix) {
        s_start[tid] = start;
        s_base[tid] = offsets[size_t(tid) * nt + blockIdx.x];
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < kItems; ++k)  // local counting sort into shared memory
        if (dig[k] < kRadix) s_tile[s_start[dig[k]] + rank[k]] = key[k];
    __syncthreads();

    for (int j = tid; j < int(total); j += kThreads) {  // coalesced scatter, in digit order
        uint32_t x = s_tile[j];
        int d = digit_of(x, shift);
        out[s_base[d] + (j - s_start[d])] = x;
    }
}

size_t radix_opt_ws(size_t n) {
    size_t counters = size_t(kRadix) * div_up(n, kTile);
    // second key buffer + histogram/offsets + scan scratch
    return (n + counters + scan_tmp_elems(counters)) * sizeof(uint32_t);
}

void radix_opt_run(uint32_t* d_keys, size_t n, void* d_workspace) {
    const unsigned nt = static_cast<unsigned>(div_up(n, kTile));
    const size_t counters = size_t(kRadix) * nt;
    uint32_t* alt = static_cast<uint32_t*>(d_workspace);
    uint32_t* hist = alt + n;
    uint32_t* scan_tmp = hist + counters;

    uint32_t* src = d_keys;
    uint32_t* dst = alt;
    for (int shift = 0; shift < 32; shift += kBits) {
        count_tiles<<<nt, kThreads>>>(src, hist, n, shift, nt);  // writes every counter, no memset
        CUDA_CHECK_LAUNCH();
        exclusive_scan(hist, counters, scan_tmp);
        scatter_tiles<<<nt, kThreads>>>(src, dst, hist, n, shift, nt);
        CUDA_CHECK_LAUNCH();
        uint32_t* t = src; src = dst; dst = t;
    }
    // Even number of passes: the sorted keys are back in d_keys.
}

}  // namespace

extern const SortAlgo RADIX_OPT = {"radix_opt", "radix", "opt", Backend::GPU, /*implemented=*/true, radix_opt_ws, radix_opt_run};
