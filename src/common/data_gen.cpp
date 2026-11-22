// data_gen.cpp -- deterministic input generator.
//
// Uses SplitMix64 instead of std::uniform_int_distribution because the
// standard distributions may give different numbers on MSVC and GCC.
// SplitMix64 is fully specified, so every teammate gets identical inputs.
#include "data_gen.h"

#include <cstdint>

namespace {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next() >> 32); }
};

// Evenly spaced ascending keys spread over the whole 32-bit range, so that
// every radix digit takes part (not just the low bits).
inline uint32_t spread(size_t i, size_t n) {
    if (n <= 1) return 0;
    return static_cast<uint32_t>((static_cast<uint64_t>(i) * 0xFFFFFFFFULL) / (n - 1));
}

}  // namespace

bool parse_dist(const std::string& s, Dist* out) {
    if (s == "uniform") { *out = Dist::Uniform; return true; }
    if (s == "sorted")  { *out = Dist::Sorted;  return true; }
    if (s == "reverse") { *out = Dist::Reverse; return true; }
    if (s == "dup")     { *out = Dist::Dup;     return true; }
    return false;
}

const char* dist_name(Dist d) {
    switch (d) {
        case Dist::Uniform: return "uniform";
        case Dist::Sorted:  return "sorted";
        case Dist::Reverse: return "reverse";
        case Dist::Dup:     return "dup";
    }
    return "?";
}

void generate_keys(uint32_t* out, size_t n, Dist d, uint64_t seed) {
    SplitMix64 rng(seed);
    switch (d) {
        case Dist::Uniform:
            for (size_t i = 0; i < n; ++i) out[i] = rng.next_u32();
            break;
        case Dist::Sorted:
            for (size_t i = 0; i < n; ++i) out[i] = spread(i, n);
            break;
        case Dist::Reverse:
            for (size_t i = 0; i < n; ++i) out[i] = spread(n - 1 - i, n);
            break;
        case Dist::Dup: {
            // 16 distinct values drawn from the full 32-bit range,
            // each key picks one of them at random.
            uint32_t pool[16];
            for (int k = 0; k < 16; ++k) pool[k] = rng.next_u32();
            for (size_t i = 0; i < n; ++i) out[i] = pool[rng.next() & 15u];
            break;
        }
    }
}
