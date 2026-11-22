// checker.cpp -- exact comparison against the std::sort reference.
#include "checker.h"

#include <sstream>

CheckResult check_against_reference(const uint32_t* out, const uint32_t* ref, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (out[i] != ref[i]) return CheckResult{false, i, out[i], ref[i]};
    }
    return CheckResult{true, 0, 0, 0};
}

std::string describe_failure(const CheckResult& r) {
    if (r.ok) return "ok";
    std::ostringstream s;
    s << "first mismatch at index " << r.first_bad << ": got " << r.got
      << ", expected " << r.expected;
    return s.str();
}
