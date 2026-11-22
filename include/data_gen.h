// data_gen.h -- deterministic input generator shared by every version.
//
// The same (distribution, n, seed) always produces the same keys on every
// machine and compiler, so B, C and the final benchmark all sort identical data.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

enum class Dist {
    Uniform,  // uniform random over the full 32-bit range
    Sorted,   // already ascending
    Reverse,  // descending
    Dup,      // many duplicates: only 16 distinct values
};

// Parse "uniform" | "sorted" | "reverse" | "dup". Returns false if unknown.
bool parse_dist(const std::string& s, Dist* out);
const char* dist_name(Dist d);

// Fill out[0..n) with keys of the given distribution.
void generate_keys(uint32_t* out, size_t n, Dist d, uint64_t seed);
