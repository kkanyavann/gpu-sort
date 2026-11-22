// merge_naive.cu -- GPU merge sort, naive version
// Owner: C (MK)
//
// Plan (naive): bottom-up merge sort. At level k, runs of length 2^k are
// merged pairwise into runs of length 2^(k+1), ping-ponging between d_keys and
// a second buffer, until one run remains. If the last level leaves the result
// in the second buffer, copy it back into d_keys with cudaMemcpyAsync
// (device to device).
// Suggested workspace: a second key buffer of n keys.
//
// When this sort passes `bench --test --algo merge_naive`, change `implemented`
// at the bottom of this file to true. See README "Adding your sort".
#include "cuda_check.cuh"
#include "sort_api.h"

namespace {

// Scratch memory you need for n keys, in bytes. The harness allocates it on
// the device once, outside the timed region, and passes it to run().
size_t merge_naive_ws(size_t n) {
    return n * sizeof(uint32_t);  // example: 2nd buffer for ping-pong
}

// TODO(MK): your kernels go here.

void merge_naive_run(uint32_t* d_keys, size_t n, void* d_workspace) {
    (void)d_keys; (void)n; (void)d_workspace;
    // TODO(MK): launch your kernels on the default stream.
    // Call CUDA_CHECK_LAUNCH() after each launch.
    // No cudaMalloc / cudaFree / cudaDeviceSynchronize in here.
}

}  // namespace

extern const SortAlgo MERGE_NAIVE = {"merge_naive", "merge", "naive", Backend::GPU, /*implemented=*/false, merge_naive_ws, merge_naive_run};
