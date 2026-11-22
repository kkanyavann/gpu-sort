// sort_api.h -- the interface contract shared by every sort in this project.
//
// Every sort (CPU baseline, GPU naive, GPU optimized, Thrust) is described by
// one SortAlgo struct. The benchmark harness only talks to sorts through it,
// so the harness never needs to change when B or C add a new kernel.
//
// Rules for anyone implementing run():
//   1. Sort `keys[0..n)` in place, ascending. The result must end up in `keys`.
//   2. GPU sorts: `keys` and `workspace` are DEVICE pointers. Launch on the
//      default stream. Do NOT call cudaMalloc / cudaFree / cudaDeviceSynchronize
//      inside run(): ask for the memory you need through workspace_bytes()
//      instead. The harness allocates it once, outside the timed region.
//   3. CPU sorts: `keys` and `workspace` are HOST pointers.
//   4. run() must work for any n >= 1, including sizes that are not a power
//      of two.
#pragma once

#include <cstddef>
#include <cstdint>

enum class Backend { CPU, GPU };

struct SortAlgo {
    const char* id;       // name used on the command line, e.g. "radix_naive"
    const char* algo;     // CSV column "algo":    std_sort | radix | merge | thrust
    const char* version;  // CSV column "version": cpu | naive | opt | lib
    Backend backend;
    bool implemented;     // set to true when your sort is ready to be tested

    // Bytes of scratch memory run() needs for an input of n keys.
    // Return 0 if none is needed.
    size_t (*workspace_bytes)(size_t n);

    // Sort keys[0..n) in place, ascending.
    void (*run)(uint32_t* keys, size_t n, void* workspace);
};

// Defined in src/registry.cpp: the list of every sort the harness knows about.
const SortAlgo* const* all_algos(size_t* count);
const SortAlgo* find_algo(const char* id);
