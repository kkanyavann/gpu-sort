// cpu_sorts.cpp -- single-threaded CPU baselines.
//
//   std_sort   : std::sort, the library baseline and the correctness reference
//   cpu_radix  : LSD radix sort, 4 bits per pass (same digit width as the GPU
//                naive radix sort), so GPU radix can be compared with the same
//                algorithm on the CPU
//   cpu_merge  : bottom-up iterative merge sort (same structure as the GPU
//                naive merge sort)
#include <algorithm>
#include <cstring>

#include "sort_api.h"

namespace {

// ---------------------------------------------------------------- std::sort
size_t std_ws(size_t) { return 0; }
void std_run(uint32_t* keys, size_t n, void*) { std::sort(keys, keys + n); }

// ---------------------------------------------------------------- radix
constexpr int kRadixBits = 4;
constexpr int kBuckets = 1 << kRadixBits;  // 16
constexpr uint32_t kMask = kBuckets - 1;

size_t radix_ws(size_t n) { return n * sizeof(uint32_t); }

void radix_run(uint32_t* keys, size_t n, void* ws) {
    uint32_t* src = keys;
    uint32_t* dst = static_cast<uint32_t*>(ws);
    for (int shift = 0; shift < 32; shift += kRadixBits) {
        // 1. histogram of the current digit
        size_t count[kBuckets] = {0};
        for (size_t i = 0; i < n; ++i) ++count[(src[i] >> shift) & kMask];
        // 2. exclusive prefix sum -> first output position of each digit
        size_t offset[kBuckets];
        size_t running = 0;
        for (int b = 0; b < kBuckets; ++b) { offset[b] = running; running += count[b]; }
        // 3. stable scatter
        for (size_t i = 0; i < n; ++i) dst[offset[(src[i] >> shift) & kMask]++] = src[i];
        std::swap(src, dst);
    }
    // 32 / 4 = 8 passes (even), so the result is already back in `keys`.
    static_assert((32 / kRadixBits) % 2 == 0, "odd pass count: copy result back");
}

// ---------------------------------------------------------------- merge
size_t merge_ws(size_t n) { return n * sizeof(uint32_t); }

void merge_run(uint32_t* keys, size_t n, void* ws) {
    uint32_t* src = keys;
    uint32_t* dst = static_cast<uint32_t*>(ws);
    // Each level merges neighbouring runs of length `width` into runs of 2*width.
    for (size_t width = 1; width < n; width *= 2) {
        for (size_t lo = 0; lo < n; lo += 2 * width) {
            size_t mid = std::min(lo + width, n);
            size_t hi = std::min(lo + 2 * width, n);
            size_t i = lo, j = mid, k = lo;
            while (i < mid && j < hi) dst[k++] = (src[j] < src[i]) ? src[j++] : src[i++];
            while (i < mid) dst[k++] = src[i++];
            while (j < hi) dst[k++] = src[j++];
        }
        std::swap(src, dst);
    }
    if (src != keys) std::memcpy(keys, src, n * sizeof(uint32_t));
}

}  // namespace

extern const SortAlgo STD_SORT  = {"std_sort",  "std_sort", "cpu", Backend::CPU, true, std_ws,   std_run};
extern const SortAlgo CPU_RADIX = {"cpu_radix", "radix",    "cpu", Backend::CPU, true, radix_ws, radix_run};
extern const SortAlgo CPU_MERGE = {"cpu_merge", "merge",    "cpu", Backend::CPU, true, merge_ws, merge_run};
