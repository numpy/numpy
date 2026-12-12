/*
 * Parse a double without the GIL, rounding like PyOS_string_to_double.
 * fast_float (git submodule, v9.0.0, MIT) is locale-independent and
 * correctly rounded; std::from_chars for double needs macOS 26.
 */
#include <cerrno>
#include <cmath>
#include <system_error>

#include "fast_float/include/fast_float/fast_float.h"

static bool
numberlike(char c)
{
    return (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-';
}

/* from_chars gives no value when |x| overflows or rounds to 0; tell which from the decimal exponent's sign. */
static double
out_of_range(const char *p, const char *end)
{
    long long lead = 0, exp = 0;
    bool dot = false, nonzero = false;
    for (; p < end && ((*p >= '0' && *p <= '9') || *p == '.'); ++p) {
        if (*p == '.') { dot = true; continue; }
        if (nonzero) { lead += !dot; }
        else if (*p != '0') { nonzero = true; lead += !dot; }
        else { lead -= dot; }
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
        ++p;
        bool neg = (p < end && *p == '-');
        if (p < end && (*p == '+' || *p == '-')) { ++p; }
        for (; p < end && *p >= '0' && *p <= '9'; ++p) {
            if (exp < 1000000000) { exp = exp * 10 + (*p - '0'); }
        }
        if (neg) { exp = -exp; }
    }
    return (lead + exp > 0) ? HUGE_VAL : 0.0;
}

extern "C" double
npy_from_chars_double(const char *s, char **endptr)
{
    const char *p = s;
    bool neg = (*p == '-');
    if (*p == '+' || *p == '-') { ++p; }
    const char *end = p;
    while (numberlike(*end)) { ++end; }  /* s is NUL-terminated */
    double v = 0.0;
    fast_float::from_chars_result r{p, std::errc::invalid_argument};
    if (p < end && *p != '+' && *p != '-') {
        r = fast_float::from_chars(p, end, v, fast_float::chars_format::general);
    }
    if (r.ec == std::errc::invalid_argument) {
        if (endptr) { *endptr = (char *)s; }
        return -1.0;  /* what the PyOS_string_to_double error path returned */
    }
    if (r.ec == std::errc::result_out_of_range) {
        v = out_of_range(p, r.ptr);
        if (v != 0.0) {
            errno = ERANGE;  /* like PyOS_string_to_double; longdouble callers warn on it */
        }
    }
    if (endptr) { *endptr = (char *)r.ptr; }
    return neg ? -v : v;
}
