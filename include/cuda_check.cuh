// cuda_check.cuh -- error checking helpers for CUDA code.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Wrap every CUDA runtime call: CUDA_CHECK(cudaMemcpy(...));
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",              \
                         cudaGetErrorName(err_), __FILE__, __LINE__,          \
                         cudaGetErrorString(err_));                           \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// Put right after a kernel launch to catch bad launch configurations.
// Does not synchronize, so it is safe inside a timed run().
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

// Integer ceiling division, handy for grid sizes: div_up(n, 256).
__host__ __device__ inline size_t div_up(size_t a, size_t b) {
    return (a + b - 1) / b;
}
