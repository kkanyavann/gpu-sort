// radix_scan.cuh -- device-wide exclusive prefix scan of uint32_t counters.
// Owner: B (Ratchapol Mankongdee)
//
// Used by radix_naive.cu and radix_opt.cu for stage 2 of every radix pass
// (histogram counts -> output offsets). Both versions use this same scan, so
// the naive/opt comparison measures only the histogram and scatter changes.
//
// Method: reduce-then-scan, applied recursively.
//   1. scan_tiles: each block scans one tile of kScanTile counters in shared
//      memory (in place, exclusive) and writes the tile total to tmp[].
//   2. If there was more than one tile, scan the tile totals the same way
//      (recursion), then add_tile_offsets adds each tile's offset back.
// Scratch: scan_tmp_elems(m) uint32_t values, passed in by the caller from
// the harness workspace (no cudaMalloc inside the timed region).
//
// Everything is inside an unnamed namespace so each .cu file that includes
// this header gets its own private copy (no duplicate-symbol link errors).
#pragma once

#include <cstddef>
#include <cstdint>

#include "cuda_check.cuh"

namespace {

constexpr int kScanThreads = 256;  // block_exclusive_scan assumes exactly 8 warps
constexpr int kScanItems = 4;
constexpr int kScanTile = kScanThreads * kScanItems;  // 1024 counters per block

// Exclusive scan of one value per thread across a 256-thread block.
// Returns the exclusive prefix of `v`; *total receives the block sum.
// Must be called by every thread of the block (contains __syncthreads).
// s_wsum must point to 8 uint32_t in shared memory.
__device__ __forceinline__ uint32_t block_exclusive_scan(uint32_t v, uint32_t* s_wsum,
                                                         uint32_t* total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    uint32_t x = v;  // inclusive scan inside the warp
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        uint32_t t = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += t;
    }
    __syncthreads();  // s_wsum may still be read by a previous call
    if (lane == 31) s_wsum[warp] = x;
    __syncthreads();
    if (warp == 0) {  // scan the 8 warp totals
        uint32_t y = lane < 8 ? s_wsum[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            uint32_t t = __shfl_up_sync(0xffffffffu, y, o);
            if (lane >= o) y += t;
        }
        if (lane < 8) s_wsum[lane] = y;
    }
    __syncthreads();
    *total = s_wsum[7];
    return (warp ? s_wsum[warp - 1] : 0u) + x - v;
}

// Exclusive scan of each kScanTile-sized tile of data[0..m), in place.
// tile_sums[blockIdx.x] = sum of the tile (skipped if tile_sums is null).
__global__ void __launch_bounds__(kScanThreads)
scan_tiles(uint32_t* __restrict__ data, size_t m, uint32_t* __restrict__ tile_sums) {
    __shared__ uint32_t s[kScanTile];
    __shared__ uint32_t s_wsum[8];
    const size_t base = size_t(blockIdx.x) * kScanTile;
    const int tid = threadIdx.x;

#pragma unroll
    for (int k = 0; k < kScanItems; ++k) {  // coalesced load
        size_t j = base + k * kScanThreads + tid;
        s[k * kScanThreads + tid] = j < m ? data[j] : 0u;
    }
    __syncthreads();

    uint32_t v[kScanItems];  // each thread owns kScanItems consecutive counters
    uint32_t sum = 0;
#pragma unroll
    for (int k = 0; k < kScanItems; ++k) {
        v[k] = s[tid * kScanItems + k];
        sum += v[k];
    }
    uint32_t total;
    uint32_t run = block_exclusive_scan(sum, s_wsum, &total);  // syncs: all reads above are done
#pragma unroll
    for (int k = 0; k < kScanItems; ++k) {
        s[tid * kScanItems + k] = run;
        run += v[k];
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < kScanItems; ++k) {  // coalesced store
        size_t j = base + k * kScanThreads + tid;
        if (j < m) data[j] = s[k * kScanThreads + tid];
    }
    if (tile_sums && tid == 0) tile_sums[blockIdx.x] = total;
}

// data[tile t] += offsets[t]
__global__ void __launch_bounds__(kScanThreads)
add_tile_offsets(uint32_t* __restrict__ data, size_t m, const uint32_t* __restrict__ offsets) {
    const size_t base = size_t(blockIdx.x) * kScanTile;
    const uint32_t add = offsets[blockIdx.x];
#pragma unroll
    for (int k = 0; k < kScanItems; ++k) {
        size_t j = base + k * kScanThreads + threadIdx.x;
        if (j < m) data[j] += add;
    }
}

// Scratch (in uint32_t elements) needed to scan m counters.
inline size_t scan_tmp_elems(size_t m) {
    size_t tiles = div_up(m, kScanTile);
    return tiles > 1 ? tiles + scan_tmp_elems(tiles) : 0;
}

// In-place exclusive scan of data[0..m) on the default stream.
// tmp must hold scan_tmp_elems(m) uint32_t values.
inline void exclusive_scan(uint32_t* data, size_t m, uint32_t* tmp) {
    size_t tiles = div_up(m, kScanTile);
    scan_tiles<<<static_cast<unsigned>(tiles), kScanThreads>>>(data, m, tiles > 1 ? tmp : nullptr);
    CUDA_CHECK_LAUNCH();
    if (tiles > 1) {
        exclusive_scan(tmp, tiles, tmp + tiles);
        add_tile_offsets<<<static_cast<unsigned>(tiles), kScanThreads>>>(data, m, tmp);
        CUDA_CHECK_LAUNCH();
    }
}

}  // namespace
