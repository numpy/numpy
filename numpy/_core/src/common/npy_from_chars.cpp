/*
 * Parse a double without the GIL. fast_float (git submodule, MIT) is
 * locale-independent and correctly rounded, like PyOS_string_to_double.
 */
#include "fast_float/include/fast_float/fast_float.h"
#include <cerrno>
#include <cmath>

extern "C" double
npy_from_chars_double(const char *start, const char *end, char **endptr)
{
    double value = 0;
    fast_float::from_chars_result res = fast_float::from_chars(
            start, end, value,
            fast_float::chars_format::general |
                    fast_float::chars_format::allow_leading_plus);

    if (res.ec == std::errc::invalid_argument) {
        if (endptr != NULL) {
            *endptr = (char *)start;
        }
        /* PyOS_string_to_double returns -1.0 on error */
        return -1.0;
    }
    /* on overflow and underflow, value is +-inf or +-0 */
    if (res.ec == std::errc::result_out_of_range && std::isinf(value)) {
        /* NumPyOS_ascii_strtold callers warn on ERANGE */
        errno = ERANGE;
    }
    if (endptr != NULL) {
        *endptr = (char *)res.ptr;
    }
    return value;
}
