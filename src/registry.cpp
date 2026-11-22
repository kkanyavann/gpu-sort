// registry.cpp -- the list of every sort the harness knows about.
// To add a new sort: define a SortAlgo in its own file, declare it here,
// and add it to kAlgos.
#include <cstring>

#include "sort_api.h"

extern const SortAlgo STD_SORT;
extern const SortAlgo CPU_RADIX;
extern const SortAlgo CPU_MERGE;
extern const SortAlgo RADIX_NAIVE;
extern const SortAlgo RADIX_OPT;
extern const SortAlgo MERGE_NAIVE;
extern const SortAlgo MERGE_OPT;
extern const SortAlgo THRUST_SORT;

namespace {
const SortAlgo* const kAlgos[] = {
    &STD_SORT, &CPU_RADIX, &CPU_MERGE,
    &RADIX_NAIVE, &RADIX_OPT,
    &MERGE_NAIVE, &MERGE_OPT,
    &THRUST_SORT,
};
}  // namespace

const SortAlgo* const* all_algos(size_t* count) {
    *count = sizeof(kAlgos) / sizeof(kAlgos[0]);
    return kAlgos;
}

const SortAlgo* find_algo(const char* id) {
    size_t n = 0;
    const SortAlgo* const* list = all_algos(&n);
    for (size_t i = 0; i < n; ++i)
        if (std::strcmp(list[i]->id, id) == 0) return list[i];
    return nullptr;
}
