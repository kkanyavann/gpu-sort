// radix_opt.cu -- GPU radix sort, optimized version
// Owner: B (Prince)
//
// Plan (optimized; start from your naive version and change only what
// the profiler shows is the bottleneck, so before/after is a fair comparison): keys are sorted 4 bits per pass, 8 passes for 32-bit keys.
// Each pass has three stages:
//   1. per-block histogram of the current 4-bit digit
//   2. exclusive prefix scan over all histograms -> output position of each
//      (block, digit) pair
//   3. stable scatter into the other buffer, then swap buffers
// Suggested workspace: a second key buffer of n keys plus the histogram
// array (num_blocks * 16 counters).
//
// When this sort passes `bench --test --algo radix_opt`, change `implemented`
// at the bottom of this file to true. See README "Adding your sort".
#include "cuda_check.cuh"
#include "sort_api.h"

namespace {

// Scratch memory you need for n keys, in bytes. The harness allocates it on
// the device once, outside the timed region, and passes it to run().
size_t radix_opt_ws(size_t n) {
    return n * sizeof(uint32_t) + div_up(n, 256) * 16 * sizeof(uint32_t);  // adjust to your design
}

// TODO(Prince): your kernels go here.

void radix_opt_run(uint32_t* d_keys, size_t n, void* d_workspace) {
    (void)d_keys; (void)n; (void)d_workspace;
    // TODO(Prince): launch your kernels on the default stream.
    // Call CUDA_CHECK_LAUNCH() after each launch.
    // No cudaMalloc / cudaFree / cudaDeviceSynchronize in here.
}

}  // namespace

extern const SortAlgo RADIX_OPT = {"radix_opt", "radix", "opt", Backend::GPU, /*implemented=*/false, radix_opt_ws, radix_opt_run};
