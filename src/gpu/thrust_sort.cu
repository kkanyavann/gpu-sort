// thrust_sort.cu -- library reference: thrust::sort on device memory.
// For uint32_t keys Thrust dispatches to CUB's device radix sort (onesweep).
//
// Workspace: by default thrust::sort calls cudaMalloc/cudaFree inside the
// call, which would put allocation time inside kernel_ms while our own sorts
// get their scratch from the harness. To time all GPU sorts the same way, we
// pass Thrust a custom allocator (thrust::cuda::par(alloc)) that hands out
// memory from the harness workspace d_ws instead. thrust::sort itself is
// unchanged; only where its temporary storage comes from changes.
//
// Size: Thrust's radix sort (thrust/system/cuda/detail/sort.h) requests one
// block of round_up(n * sizeof(key), 128) bytes for the alternate key buffer
// plus CUB's temp_storage_bytes. thrust_ws() computes the same value, plus
// some slack. If Thrust ever asks for more (a different CUDA version), the
// allocator throws with a clear message instead of silently overrunning d_ws.
#include <cub/device/device_radix_sort.cuh>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "sort_api.h"

namespace {

constexpr size_t kAlign = 256;
constexpr size_t kSlack = 4096;  // margin for alignment inside Thrust

size_t round_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

// Bump allocator over the harness workspace. A fresh one is made per run(),
// so nothing carries over between runs; deallocate() is a no-op.
struct WorkspaceAllocator {
    using value_type = char;

    char* base;
    size_t capacity;
    size_t used = 0;

    char* allocate(std::ptrdiff_t bytes) {
        size_t start = round_up(used, kAlign);
        if (bytes < 0 || start + static_cast<size_t>(bytes) > capacity) {
            throw std::runtime_error("thrust_sort: Thrust requested " + std::to_string(bytes) +
                                     " bytes but only " + std::to_string(capacity - start) +
                                     " are left in the workspace; increase thrust_ws()");
        }
        used = start + static_cast<size_t>(bytes);
        return base + start;
    }
    void deallocate(char*, size_t) {}
};

size_t thrust_ws(size_t n) {
    // Same query Thrust makes: CUB SortKeys with a DoubleBuffer and a
    // ptrdiff_t count (Thrust passes keys_last - keys_first).
    cub::DoubleBuffer<uint32_t> keys(nullptr, nullptr);
    size_t cub_bytes = 0;
    cudaError_t st = cub::DeviceRadixSort::SortKeys(nullptr, cub_bytes, keys,
                                                    static_cast<std::ptrdiff_t>(n), 0, 32);
    if (st != cudaSuccess) {
        std::fprintf(stderr, "thrust_ws: CUB size query failed: %s\n", cudaGetErrorString(st));
        std::exit(1);
    }
    return round_up(n * sizeof(uint32_t), 128) + cub_bytes + kSlack;
}

void thrust_run(uint32_t* d_keys, size_t n, void* d_ws) {
    WorkspaceAllocator alloc{static_cast<char*>(d_ws), thrust_ws(n)};
    thrust::sort(thrust::cuda::par(alloc), d_keys, d_keys + n);
}

}  // namespace

extern const SortAlgo THRUST_SORT = {"thrust", "thrust", "lib", Backend::GPU, true, thrust_ws, thrust_run};
