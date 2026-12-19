#include <Python.h>

#include "numpy/ndarraytypes.h"

#include "numpyos.h"

#include "fast_float/include/fast_float/fast_float.h"
#include <cerrno>
#include <cmath>

/*
 * Like PyOS_string_to_double: locale-independent and correctly rounded, with
 * -1.0 on error. fast_float needs no GIL, so text parsing can run threaded.
 */
NPY_NO_EXPORT double
NumPyOS_ascii_strtod_plain(const char *s, char **endptr)
{
    /* fast_float needs the end of the number: without it, "1-2-3" is quadratic */
    const char *end = s;
    if (*end == '+' || *end == '-') {
        ++end;
    }
    while (NumPyOS_ascii_isdigit(*end)) {
        ++end;
    }
    if (*end == '.') {
        ++end;
        while (NumPyOS_ascii_isdigit(*end)) {
            ++end;
        }
    }
    if (*end == 'e' || *end == 'E') {
        ++end;
        if (*end == '+' || *end == '-') {
            ++end;
        }
        while (NumPyOS_ascii_isdigit(*end)) {
            ++end;
        }
    }

    double value = 0;
    fast_float::from_chars_result res = fast_float::from_chars(
            s, end, value,
            fast_float::chars_format::general |
                    fast_float::chars_format::allow_leading_plus);
    if (res.ec == std::errc::invalid_argument) {
        res.ptr = s;
        value = -1.0;
    }
    else if (res.ec == std::errc::result_out_of_range && std::isinf(value)) {
        /* NumPyOS_ascii_strtold callers warn on ERANGE */
        errno = ERANGE;
    }
    if (endptr != NULL) {
        *endptr = (char *)res.ptr;
    }
    return value;
}
