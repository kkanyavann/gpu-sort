// checker.h -- correctness check against a trusted reference (std::sort).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

struct CheckResult {
    bool ok;
    size_t first_bad;    // index of the first mismatch (valid when !ok)
    uint32_t got;        // value found at first_bad
    uint32_t expected;   // value the reference has at first_bad
};

// Compare out[0..n) with ref[0..n), where ref was produced by std::sort on the
// same input. Equality with the reference proves both that the output is
// sorted and that it is a permutation of the input. Keys are integers, so the
// comparison is exact (no tolerance).
CheckResult check_against_reference(const uint32_t* out, const uint32_t* ref, size_t n);

// Human-readable one-line description of a failed check.
std::string describe_failure(const CheckResult& r);
