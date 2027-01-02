#ifndef _NPY_CORE_SRC_UMATH_STRING_BUFFER_H_
#define _NPY_CORE_SRC_UMATH_STRING_BUFFER_H_

#include <Python.h>
#include <cstddef>
#include <type_traits>
#include <wchar.h>

#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE
#define _UMATHMODULE

#include "numpy/ndarraytypes.h"
#include "stringdtype/utf8_utils.h"
#include "string_fastsearch.h"
#include "gil_utils.h"

#ifdef _MSC_VER
// MSVC sometimes complains (C4715: "not all control paths return a value")
// on switch statements over enum classes, even though all enum values are covered.
// This warning is suppressed here to avoid invasive changes.
#   pragma warning(disable:4715)
#endif

enum class ENCODING {
    ASCII, UTF32, UTF8
};

// Fixed-width strings are NUL-padded; variable-width strings store a length.
constexpr bool
has_null_padding(ENCODING enc)
{
    return enc == ENCODING::ASCII || enc == ENCODING::UTF32;
}

enum class IMPLEMENTED_UNARY_FUNCTIONS {
    ISALPHA,
    ISDECIMAL,
    ISDIGIT,
    ISSPACE,
    ISALNUM,
    ISLOWER,
    ISUPPER,
    ISTITLE,
    ISNUMERIC,
    STR_LEN,
};

template <ENCODING enc>
inline npy_ucs4
getchar(const unsigned char *buf, int *bytes);


template <>
inline npy_ucs4
getchar<ENCODING::ASCII>(const unsigned char *buf, int *bytes)
{
    *bytes = 1;
    return (npy_ucs4) *buf;
}


template <>
inline npy_ucs4
getchar<ENCODING::UTF32>(const unsigned char *buf, int *bytes)
{
    *bytes = 4;
    return *(npy_ucs4 *)buf;
}

template <>
inline npy_ucs4
getchar<ENCODING::UTF8>(const unsigned char *buf, int *bytes)
{
    Py_UCS4 codepoint;
    *bytes = utf8_char_to_ucs4_code(buf, &codepoint);
    return (npy_ucs4)codepoint;
}

template<ENCODING enc>
inline bool
codepoint_isalpha(npy_ucs4 code);

template<>
inline bool
codepoint_isalpha<ENCODING::ASCII>(npy_ucs4 code)
{
    return NumPyOS_ascii_isalpha(code);
}

template<>
inline bool
codepoint_isalpha<ENCODING::UTF32>(npy_ucs4 code)
{
    return Py_UNICODE_ISALPHA(code);
}

template<>
inline bool
codepoint_isalpha<ENCODING::UTF8>(npy_ucs4 code)
{
    return Py_UNICODE_ISALPHA(code);
}

template<ENCODING enc>
inline bool
codepoint_isdigit(npy_ucs4 code);

template<>
inline bool
codepoint_isdigit<ENCODING::ASCII>(npy_ucs4 code)
{
    return NumPyOS_ascii_isdigit(code);
}

template<>
inline bool
codepoint_isdigit<ENCODING::UTF32>(npy_ucs4 code)
{
    return Py_UNICODE_ISDIGIT(code);
}

template<>
inline bool
codepoint_isdigit<ENCODING::UTF8>(npy_ucs4 code)
{
    return Py_UNICODE_ISDIGIT(code);
}

template<ENCODING enc>
inline bool
codepoint_isspace(npy_ucs4 code);

template<>
inline bool
codepoint_isspace<ENCODING::ASCII>(npy_ucs4 code)
{
    return NumPyOS_ascii_isspace(code);
}

template<>
inline bool
codepoint_isspace<ENCODING::UTF32>(npy_ucs4 code)
{
    return Py_UNICODE_ISSPACE(code);
}

template<>
inline bool
codepoint_isspace<ENCODING::UTF8>(npy_ucs4 code)
{
    return Py_UNICODE_ISSPACE(code);
}

template<ENCODING enc>
inline bool
codepoint_isalnum(npy_ucs4 code);

template<>
inline bool
codepoint_isalnum<ENCODING::ASCII>(npy_ucs4 code)
{
    return NumPyOS_ascii_isalnum(code);
}

template<>
inline bool
codepoint_isalnum<ENCODING::UTF32>(npy_ucs4 code)
{
    return Py_UNICODE_ISALNUM(code);
}

template<>
inline bool
codepoint_isalnum<ENCODING::UTF8>(npy_ucs4 code)
{
    return Py_UNICODE_ISALNUM(code);
}

template<ENCODING enc>
inline bool
codepoint_islower(npy_ucs4 code);

template<>
inline bool
codepoint_islower<ENCODING::ASCII>(npy_ucs4 code)
{
    return NumPyOS_ascii_islower(code);
}

template<>
inline bool
codepoint_islower<ENCODING::UTF32>(npy_ucs4 code)
{
    return Py_UNICODE_ISLOWER(code);
}

template<>
inline bool
codepoint_islower<ENCODING::UTF8>(npy_ucs4 code)
{
    return Py_UNICODE_ISLOWER(code);
}

template<ENCODING enc>
inline bool
codepoint_isupper(npy_ucs4 code);

template<>
inline bool
codepoint_isupper<ENCODING::ASCII>(npy_ucs4 code)
{
    return NumPyOS_ascii_isupper(code);
}

template<>
inline bool
codepoint_isupper<ENCODING::UTF32>(npy_ucs4 code)
{
    return Py_UNICODE_ISUPPER(code);
}

template<>
inline bool
codepoint_isupper<ENCODING::UTF8>(npy_ucs4 code)
{
    return Py_UNICODE_ISUPPER(code);
}

template<ENCODING enc>
inline bool
codepoint_istitle(npy_ucs4 code);

template<>
inline bool
codepoint_istitle<ENCODING::ASCII>(npy_ucs4 code)
{
    return false;
}

template<>
inline bool
codepoint_istitle<ENCODING::UTF32>(npy_ucs4 code)
{
    return Py_UNICODE_ISTITLE(code);
}

template<>
inline bool
codepoint_istitle<ENCODING::UTF8>(npy_ucs4 code)
{
    return Py_UNICODE_ISTITLE(code);
}

inline bool
codepoint_isnumeric(npy_ucs4 code)
{
    return Py_UNICODE_ISNUMERIC(code);
}

inline bool
codepoint_isdecimal(npy_ucs4 code)
{
    return Py_UNICODE_ISDECIMAL(code);
}


template <IMPLEMENTED_UNARY_FUNCTIONS f, ENCODING enc, typename T>
struct call_buffer_member_function;

template <ENCODING enc>
struct Buffer {
    using CodeUnit = std::conditional_t<enc == ENCODING::UTF32, npy_ucs4, char>;
    char *buf;
    char *after;

    inline Buffer()
    {
        buf = after = NULL;
    }

    inline Buffer(char *buf_, npy_int64 elsize_)
    {
        buf = buf_;
        after = buf_ + elsize_;
    }

    inline size_t
    num_codepoints()
    {
        if (enc == ENCODING::UTF8) {
            size_t length;
            num_codepoints_for_utf8_bytes((unsigned char *)buf, &length, after - buf);
            return length;
        }
        size_t length = buffer_width();
        const auto *data = reinterpret_cast<const CodeUnit *>(buf);
        while (length && data[length - 1] == 0) {
            --length;
        }
        return length;
    }

    inline size_t
    buffer_width()
    {
        switch (enc) {
            case ENCODING::ASCII:
            case ENCODING::UTF8:
                return after - buf;
            case ENCODING::UTF32:
                return (after - buf) / sizeof(npy_ucs4);
        }
    }

    inline void
    trim_padding()
    {
        if (has_null_padding(enc)) {
            after = buf + num_codepoints() * sizeof(CodeUnit);
        }
    }

    inline void
    truncate(npy_int64 max_characters)
    {
        // The byte length also bounds the number of UTF-8 characters.
        if (max_characters < (npy_int64)buffer_width()) {
            Buffer end = *this;
            end += max_characters;
            after = end.buf;
        }
    }

    inline Buffer<enc>&
    operator+=(npy_int64 rhs)
    {
        switch (enc) {
        case ENCODING::ASCII:
            buf += rhs;
            break;
        case ENCODING::UTF32:
            buf += rhs * (npy_int64)sizeof(npy_ucs4);
            break;
        case ENCODING::UTF8:
            advance(rhs);
            break;
        }
        return *this;
    }

    // Advance by at most n characters, returning the number consumed.
    inline npy_int64
    advance(npy_int64 n)
    {
        if (enc == ENCODING::UTF8) {
            npy_int64 consumed = 0;
            while (consumed < n && buf < after) {
                buf += num_bytes_for_utf8_character_bounded(
                        (unsigned char *)buf, (size_t)(after - buf));
                ++consumed;
            }
            return consumed;
        }
        npy_int64 consumed = Py_MIN(n, (npy_int64)buffer_width());
        *this += consumed;
        return consumed;
    }

    inline Buffer<enc>&
    operator-=(npy_int64 rhs)
    {
        switch (enc) {
        case ENCODING::ASCII:
            buf -= rhs;
            break;
        case ENCODING::UTF32:
            buf -= rhs * (npy_int64)sizeof(npy_ucs4);
            break;
        case ENCODING::UTF8:
            buf = (char *) find_previous_utf8_character((unsigned char *)buf, (size_t) rhs);
        }
        return *this;
    }

    inline Buffer<enc>&
    operator++()
    {
        *this += 1;
        return *this;
    }

    inline Buffer<enc>
    operator++(int)
    {
        Buffer<enc> old = *this;
        operator++();
        return old;
    }

    inline Buffer<enc>&
    operator--()
    {
        *this -= 1;
        return *this;
    }

    inline Buffer<enc>
    operator--(int)
    {
        Buffer<enc> old = *this;
        operator--();
        return old;
    }

    inline npy_ucs4
    operator*()
    {
        int bytes;
        return getchar<enc>((unsigned char *) buf, &bytes);
    }

    inline int
    buffer_memcmp(Buffer<enc> other, size_t len)
    {
        if (len == 0) {
            return 0;
        }
        switch (enc) {
            case ENCODING::ASCII:
            case ENCODING::UTF8:
                // note that len is in bytes for ASCII and UTF8 but
                // characters for UTF32
                return memcmp(buf, other.buf, len);
            case ENCODING::UTF32:
                return memcmp(buf, other.buf, len * sizeof(npy_ucs4));
        }
    }

    inline void
    buffer_memcpy(Buffer<enc> other, size_t len)
    {
        if (len == 0) {
            return;
        }
        switch (enc) {
            case ENCODING::ASCII:
            case ENCODING::UTF8:
                // for UTF8 we treat n_chars as number of bytes
                memcpy(other.buf, buf, len);
                break;
            case ENCODING::UTF32:
                memcpy(other.buf, buf, len * sizeof(npy_ucs4));
                break;
        }
    }

    inline npy_intp
    buffer_memset(npy_ucs4 fill_char, size_t n_chars)
    {
        if (n_chars == 0) {
            return 0;
        }
        switch (enc) {
            case ENCODING::ASCII:
                memset(this->buf, fill_char, n_chars);
                return n_chars;
            case ENCODING::UTF32:
            {
                char *tmp = this->buf;
                for (size_t i = 0; i < n_chars; i++) {
                    *(npy_ucs4 *)tmp = fill_char;
                    tmp += sizeof(npy_ucs4);
                }
                return n_chars;
            }
            case ENCODING::UTF8:
            {
                char utf8_c[4] = {0};
                char *tmp = this->buf;
                size_t num_bytes = ucs4_code_to_utf8_char(fill_char, utf8_c);
                for (size_t i = 0; i < n_chars; i++) {
                    memcpy(tmp, utf8_c, num_bytes);
                    tmp += num_bytes;
                }
                return num_bytes * n_chars;
            }
        }
    }

    inline void
    buffer_fill_with_zeros_after_index(size_t start_index)
    {
        Buffer<enc> offset = *this + start_index;
        for (char *tmp = offset.buf; tmp < after; tmp++) {
            *tmp = 0;
        }
    }

    inline void
    advance_chars_or_bytes(size_t n) {
        switch (enc) {
            case ENCODING::ASCII:
            case ENCODING::UTF32:
                *this += n;
                break;
            case ENCODING::UTF8:
                this->buf += n;
                break;
        }
    }

    inline size_t
    num_bytes_next_character() {
        switch (enc) {
            case ENCODING::ASCII:
                return 1;
            case ENCODING::UTF32:
                return 4;
            case ENCODING::UTF8:
                return num_bytes_for_utf8_character_bounded(
                        (unsigned char *)buf, (size_t)(after - buf));
        }
    }

    template<IMPLEMENTED_UNARY_FUNCTIONS f>
    inline bool
    unary_loop()
    {
        size_t len = num_codepoints();
        if (len == 0) {
            return false;
        }

        Buffer<enc> tmp = *this;

        for (size_t i=0; i<len; i++) {
            bool result;

            call_buffer_member_function<f, enc, bool> cbmf;

            result = cbmf(tmp);

            if (!result) {
                return false;
            }
            tmp++;
        }
        return true;
    }

    inline bool
    isalpha()
    {
        return unary_loop<IMPLEMENTED_UNARY_FUNCTIONS::ISALPHA>();
    }

    inline bool
    isdecimal()
    {
        return unary_loop<IMPLEMENTED_UNARY_FUNCTIONS::ISDECIMAL>();
    }

    inline bool
    isdigit()
    {
        return unary_loop<IMPLEMENTED_UNARY_FUNCTIONS::ISDIGIT>();
    }

    inline bool
    isspace()
    {
        return unary_loop<IMPLEMENTED_UNARY_FUNCTIONS::ISSPACE>();
    }

    inline bool
    isalnum()
    {
        return unary_loop<IMPLEMENTED_UNARY_FUNCTIONS::ISALNUM>();
    }

    inline bool
    islower()
    {
        size_t len = num_codepoints();
        if (len == 0) {
            return false;
        }

        Buffer<enc> tmp = *this;
        bool cased = false;
        for (size_t i = 0; i < len; i++) {
            if (codepoint_isupper<enc>(*tmp) || codepoint_istitle<enc>(*tmp)) {
                return false;
            }
            else if (!cased && codepoint_islower<enc>(*tmp)) {
                cased = true;
            }
            tmp++;
        }
        return cased;
    }

    inline bool
    isupper()
    {
        size_t len = num_codepoints();
        if (len == 0) {
            return false;
        }

        Buffer<enc> tmp = *this;
        bool cased = false;
        for (size_t i = 0; i < len; i++) {
            if (codepoint_islower<enc>(*tmp) || codepoint_istitle<enc>(*tmp)) {
                return false;
            }
            else if (!cased && codepoint_isupper<enc>(*tmp)) {
                cased = true;
            }
            tmp++;
        }
        return cased;
    }

    inline bool
    istitle()
    {
        size_t len = num_codepoints();
        if (len == 0) {
            return false;
        }

        Buffer<enc> tmp = *this;
        bool cased = false;
        bool previous_is_cased = false;
        for (size_t i = 0; i < len; i++) {
            if (codepoint_isupper<enc>(*tmp) || codepoint_istitle<enc>(*tmp)) {
                if (previous_is_cased) {
                    return false;
                }
                previous_is_cased = true;
                cased = true;
            }
            else if (codepoint_islower<enc>(*tmp)) {
                if (!previous_is_cased) {
                    return false;
                }
                cased = true;
            }
            else {
                previous_is_cased = false;
            }
            tmp++;
        }
        return cased;
    }

    inline bool
    isnumeric()
    {
        return unary_loop<IMPLEMENTED_UNARY_FUNCTIONS::ISNUMERIC>();
    }

    inline Buffer<enc>
    rstrip()
    {
        Buffer<enc> tmp(after, 0);
        tmp--;
        while (tmp >= *this && (
                NumPyOS_ascii_isspace(*tmp) ||
                (has_null_padding(enc) && *tmp == '\0'))) {
            tmp--;
        }
        tmp++;

        after = tmp.buf;
        return *this;
    }

    inline int
    strcmp(Buffer<enc> other, bool rstrip)
    {
        Buffer tmp1 = rstrip ? this->rstrip() : *this;
        Buffer tmp2 = rstrip ? other.rstrip() : other;

        while (tmp1.buf < tmp1.after && tmp2.buf < tmp2.after) {
            if (*tmp1 < *tmp2) {
                return -1;
            }
            if (*tmp1 > *tmp2) {
                return 1;
            }
            tmp1++;
            tmp2++;
        }
        while (tmp1.buf < tmp1.after) {
            if (*tmp1) {
                return 1;
            }
            tmp1++;
        }
        while (tmp2.buf < tmp2.after) {
            if (*tmp2) {
                return -1;
            }
            tmp2++;
        }
        return 0;
    }

    inline int
    strcmp(Buffer<enc> other)
    {
        return strcmp(other, false);
    }
};


static inline void
adjust_offsets(npy_int64 *start, npy_int64 *end, size_t len);

/* Normalize the slice and advance to start, keeping its absolute character
 * index for find/rfind and making end relative to start.  For UTF-8, defer
 * locating end.  False distinguishes an out-of-range start from the valid
 * empty slice at the end of a string. */
template <ENCODING enc>
static inline bool
prepare_search_slice(Buffer<enc> &buf, npy_int64 &start, npy_int64 &end)
{
    if (enc != ENCODING::UTF8 || start < 0 || end < 0) {
        adjust_offsets(&start, &end, buf.num_codepoints());
    }
    if (start > end) {
        return false;
    }
    if constexpr (enc != ENCODING::UTF8) {
        buf.after = (buf + end).buf;
        buf += start;
    }
    else if (start > (npy_int64)buf.buffer_width() || buf.advance(start) != start) {
        return false;
    }
    end -= start;
    return true;
}


// Keep fastsearch's prework workspace out of the simple search paths.
template <typename char_type>
NPY_NOINLINE npy_intp
buffer_search_general(char_type *s, npy_intp n, char_type *p, npy_intp m,
                      npy_intp max_count, int mode)
{
    return fastsearch(s, n, p, m, max_count, mode);
}


template <typename char_type>
static NPY_FINLINE npy_intp
buffer_search(char_type *s, npy_intp n, char_type *p, npy_intp m,
              npy_intp max_count, int mode)
{
    assert(m > 0);
    if (n < m) {
        return -1;
    }
    CheckedIndexer<char_type> haystack(s, n);
    if (m == 1) {
        if (mode == FAST_SEARCH) {
            return find_char(haystack, n, *p);
        }
        if (mode == FAST_RSEARCH) {
            return rfind_char(haystack, n, *p);
        }
        return countchar(haystack, n, *p, max_count);
    }
    if (mode == FAST_RSEARCH) {
        return default_rfind(haystack, n, CheckedIndexer<char_type>(p, m),
                             m, max_count, mode);
    }
    // Match fastsearch's short-haystack choice without its prework workspace.
    if (n < 2500) {
        return default_find(haystack, n, CheckedIndexer<char_type>(p, m),
                            m, max_count, mode);
    }
    return buffer_search_general(s, n, p, m, max_count, mode);
}


// Offsets and lengths are bytes for UTF-8, code units for fixed-width strings.
// The buffers must have their fixed-width padding removed.
template <ENCODING enc>
static NPY_FINLINE npy_intp
buffer_search(Buffer<enc> buf, Buffer<enc> pattern, npy_intp max_count, int mode)
{
    using Char = typename Buffer<enc>::CodeUnit;
    return buffer_search(reinterpret_cast<Char *>(buf.buf), buf.buffer_width(),
                         reinterpret_cast<Char *>(pattern.buf),
                         pattern.buffer_width(), max_count, mode);
}


enum class STRIPTYPE {
    LEFTSTRIP, RIGHTSTRIP, BOTHSTRIP
};


template <ENCODING enc, typename Predicate>
static inline size_t
string_strip(Buffer<enc> buf, Buffer<enc> out, STRIPTYPE strip_type,
             Predicate should_strip)
{
    buf.trim_padding();
    if (strip_type != STRIPTYPE::RIGHTSTRIP) {
        while (buf.buf < buf.after && should_strip(buf, false)) {
            ++buf;
        }
    }
    if (strip_type != STRIPTYPE::LEFTSTRIP) {
        while (buf.buf < buf.after) {
            Buffer<enc> last(buf.after, 0);
            --last;
            if (!should_strip(last, true)) {
                break;
            }
            buf.after = last.buf;
        }
    }

    size_t length = buf.buffer_width();
    buf.buffer_memcpy(out, length);
    if (has_null_padding(enc)) {
        out.buffer_fill_with_zeros_after_index(length);
    }
    return length;
}


template <IMPLEMENTED_UNARY_FUNCTIONS f, ENCODING enc, typename T>
struct call_buffer_member_function {
    T operator()(Buffer<enc> buf) {
        switch (f) {
            case IMPLEMENTED_UNARY_FUNCTIONS::ISALPHA:
                return codepoint_isalpha<enc>(*buf);
            case IMPLEMENTED_UNARY_FUNCTIONS::ISDIGIT:
                return codepoint_isdigit<enc>(*buf);
            case IMPLEMENTED_UNARY_FUNCTIONS::ISSPACE:
                return codepoint_isspace<enc>(*buf);
            case IMPLEMENTED_UNARY_FUNCTIONS::ISALNUM:
                return codepoint_isalnum<enc>(*buf);
            case IMPLEMENTED_UNARY_FUNCTIONS::ISNUMERIC:
                return codepoint_isnumeric(*buf);
            case IMPLEMENTED_UNARY_FUNCTIONS::ISDECIMAL:
                return codepoint_isdecimal(*buf);
        }
    }
};

template <ENCODING enc>
inline Buffer<enc>
operator+(Buffer<enc> lhs, npy_int64 rhs)
{
    lhs += rhs;
    return lhs;
}


template <ENCODING enc>
inline std::ptrdiff_t
operator-(Buffer<enc> lhs, Buffer<enc> rhs)
{
    switch (enc) {
    case ENCODING::ASCII:
    case ENCODING::UTF8:
        // note for UTF8 strings this is nonsense unless we're comparing
        // two points in the same string
        return lhs.buf - rhs.buf;
    case ENCODING::UTF32:
        return (lhs.buf - rhs.buf) / (std::ptrdiff_t) sizeof(npy_ucs4);
    }
}


template <ENCODING enc>
inline bool
operator<(Buffer<enc> lhs, Buffer<enc> rhs)
{
    return lhs.buf < rhs.buf;
}


template <ENCODING enc>
inline bool
operator>=(Buffer<enc> lhs, Buffer<enc> rhs)
{
    return !(lhs < rhs);
}

/*
 * Helper to fixup start/end slice values.
 *
 * This function is taken from CPython's unicode module
 * (https://github.com/python/cpython/blob/0b718e6407da65b838576a2459d630824ca62155/Objects/bytes_methods.c#L495)
 * in order to remain compatible with how CPython handles
 * start/end arguments to str function like find/rfind etc.
 */
static inline void
adjust_offsets(npy_int64 *start, npy_int64 *end, size_t len)
{
    if (*end > static_cast<npy_int64>(len)) {
        *end = len;
    }
    else if (*end < 0) {
        *end += len;
        if (*end < 0) {
            *end = 0;
        }
    }

    if (*start < 0) {
        *start += len;
        if (*start < 0) {
            *start = 0;
        }
    }
}

template <ENCODING enc, int direction = FAST_SEARCH>
static inline npy_intp
string_find(Buffer<enc> buf1, Buffer<enc> buf2, npy_int64 start, npy_int64 end)
{
    if (buf2.buffer_width() == 0) {
        adjust_offsets(&start, &end, buf1.num_codepoints());
        if (start > end) {
            return -1;
        }
        return direction == FAST_SEARCH ? start : end;
    }
    if ((enc == ENCODING::UTF8 && buf2.buffer_width() > buf1.buffer_width()) ||
            !prepare_search_slice(buf1, start, end)) {
        return -1;
    }
    if (enc == ENCODING::UTF8) {
        buf1.truncate(end);
    }

    npy_intp pos = buffer_search(buf1, buf2, -1, direction);
    if (pos < 0) {
        return -1;
    }
    if (enc == ENCODING::UTF8 && pos > 0) {
        // Only the prefix before a successful match needs a character count.
        pos = utf8_character_index(buf1.buf, 0, 0, pos, buf1.buffer_width());
    }
    return pos + start;
}


/* string_index returns -2 to signify a raised exception */
template <ENCODING enc>
static inline npy_intp
string_index(Buffer<enc> buf1, Buffer<enc> buf2, npy_int64 start, npy_int64 end)
{
    npy_intp pos = string_find(buf1, buf2, start, end);
    if (pos == -1) {
        npy_gil_error(PyExc_ValueError, "substring not found");
        return -2;
    }
    return pos;
}


static inline npy_intp
rfind_byte(char *s, npy_intp n, char ch)
{
    constexpr npy_uint64 ones = 0x0101010101010101ULL;
    npy_uint64 repeated = ones * (unsigned char)ch;
    while (n >= (npy_intp)sizeof(repeated)) {
        npy_uint64 word;
        memcpy(&word, s + n - sizeof(word), sizeof(word));
        // XOR makes matching bytes zero. Subtracting one from each byte
        // sets a high bit in a zero byte, irrespective of byte order.
        word ^= repeated;
        if ((word - ones) & ~word & (ones << 7)) {
            break;
        }
        n -= sizeof(word);
    }
    return rfind_char(CheckedIndexer<char>(s, n), n, ch);
}


template <ENCODING enc>
static inline npy_intp
string_rfind(Buffer<enc> buf1, Buffer<enc> buf2, npy_int64 start, npy_int64 end)
{
    if (enc == ENCODING::UTF8) {
        return string_find<enc, FAST_RSEARCH>(buf1, buf2, start, end);
    }
    npy_intp m = buf2.buffer_width();
    // A trimmed one-byte pattern cannot match padding, but negative bounds
    // are relative to the unpadded length.
    size_t length = enc == ENCODING::ASCII && m == 1 && start >= 0 && end >= 0
            ? buf1.buffer_width() : buf1.num_codepoints();
    adjust_offsets(&start, &end, length);
    if (end - start < m) {
        return -1;
    }
    if (m == 0) {
        return end;
    }
    using Char = typename Buffer<enc>::CodeUnit;
    Char *s = reinterpret_cast<Char *>(buf1.buf) + start;
    Char *p = reinterpret_cast<Char *>(buf2.buf);
    npy_intp n = end - start;
    if (enc == ENCODING::ASCII && m == 1) {
        npy_intp pos = rfind_byte(buf1.buf + start, n, *buf2.buf);
        return pos < 0 ? -1 : start + pos;
    }
    // Check the last position before building the reverse search table.
    npy_intp i = m;
    while (i > 0 && s[n - m + i - 1] == p[i - 1]) {
        --i;
    }
    if (i == 0) {
        return end - m;
    }
    npy_intp pos = fastsearch(s, n - 1, p, m, -1, FAST_RSEARCH);
    return pos < 0 ? -1 : pos + start;
}


/* string_rindex returns -2 to signify a raised exception */
template <ENCODING enc>
static inline npy_intp
string_rindex(Buffer<enc> buf1, Buffer<enc> buf2, npy_int64 start, npy_int64 end)
{
    npy_intp pos = string_rfind(buf1, buf2, start, end);
    if (pos == -1) {
        npy_gil_error(PyExc_ValueError, "substring not found");
        return -2;
    }
    return pos;
}


// Count at most max_count matches in buffers without fixed-width padding.
template <ENCODING enc>
static inline npy_intp
buffer_count(Buffer<enc> buf, Buffer<enc> pattern, npy_intp max_count)
{
    if (max_count == 0) {
        return 0;
    }
    if (pattern.buffer_width() == 0) {
        // num_codepoints is faster than advance for mostly-ASCII UTF-8.
        if ((size_t)max_count > buf.buffer_width()) {
            return 1 + buf.num_codepoints();
        }
        return 1 + buf.advance(max_count - 1);
    }
    npy_intp count = buffer_search(buf, pattern, max_count, FAST_COUNT);
    return count < 0 ? 0 : count;
}


/*
 * Count the number of occurrences of buf2 in buf1 between
 * start (inclusive) and end (exclusive)
 */
template <ENCODING enc>
static inline npy_intp
string_count(Buffer<enc> buf1, Buffer<enc> buf2, npy_int64 start, npy_int64 end)
{
    // The byte length is an upper bound on the number of UTF-8 characters.
    if (enc == ENCODING::UTF8 && start == 0 &&
            end >= (npy_int64)buf1.buffer_width()) {
        return buffer_count(buf1, buf2, PY_SSIZE_T_MAX);
    }
    if (buf2.buffer_width() == 0) {
        adjust_offsets(&start, &end, buf1.num_codepoints());
        return start > end ? 0 : end - start + 1;
    }
    if ((enc == ENCODING::UTF8 && buf2.buffer_width() > buf1.buffer_width()) ||
            !prepare_search_slice(buf1, start, end)) {
        return 0;
    }
    if (enc == ENCODING::UTF8) {
        buf1.truncate(end);
    }
    return buffer_count(buf1, buf2, PY_SSIZE_T_MAX);
}

enum class STARTPOSITION {
    FRONT, BACK
};

template <ENCODING enc>
inline npy_bool
tailmatch(Buffer<enc> buf1, Buffer<enc> buf2, npy_int64 start, npy_int64 end,
          STARTPOSITION direction)
{
    if constexpr (enc == ENCODING::UTF8) {
        size_t size2 = buf2.buffer_width();
        if (size2 > buf1.buffer_width()) {
            return 0;
        }
        if (start < 0 || end < 0) {
            size_t length = buf1.num_codepoints();
            adjust_offsets(&start, &end, length);
            if (start > end || size2 == 0) {
                return start <= end;
            }
            // Each character outside the slice excludes at least one byte.
            size_t excluded = length - (size_t)(end - start);
            if (size2 > buf1.buffer_width() - excluded) {
                return 0;
            }
        }
        if (!prepare_search_slice(buf1, start, end)) {
            return 0;
        }
        if (size2 == 0) {
            return 1;
        }
        if (direction == STARTPOSITION::BACK) {
            buf1.truncate(end);
            if (size2 > buf1.buffer_width()) {
                return 0;
            }
            buf1.buf = buf1.after - size2;
            return !buf1.buffer_memcmp(buf2, size2);
        }

        if (size2 > buf1.buffer_width() || buf1.buffer_memcmp(buf2, size2) != 0) {
            return 0;
        }
        // Count characters only when the byte length cannot prove it fits.
        return end >= (npy_int64)size2 || (npy_int64)buf2.num_codepoints() <= end;
    }

    size_t len1 = buf1.num_codepoints();
    size_t len2 = buf2.num_codepoints();

    adjust_offsets(&start, &end, len1);
    end -= len2;
    if (end < start) {
        return 0;
    }

    if (len2 == 0) {
        return 1;
    }

    size_t offset;
    size_t end_sub = len2 - 1;
    if (direction == STARTPOSITION::BACK) {
        offset = end;
    }
    else {
        offset = start;
    }

    Buffer start_buf = (buf1 + offset);
    Buffer end_buf = start_buf + end_sub;
    if (*start_buf == *buf2 && *end_buf == *(buf2 + end_sub)) {
        return !start_buf.buffer_memcmp(buf2, len2);
    }

    return 0;
}

template <ENCODING enc>
static inline size_t
string_lrstrip_whitespace(Buffer<enc> buf, Buffer<enc> out, STRIPTYPE strip_type)
{
    return string_strip(buf, out, strip_type, [](Buffer<enc> c, bool right) {
        // Fixed-width strings treat NULs at the right as padding.
        npy_ucs4 character = *c;
        return (right && has_null_padding(enc) && character == 0) ||
               codepoint_isspace<enc>(character);
    });
}


template <ENCODING enc>
static inline size_t
string_lrstrip_chars(Buffer<enc> buf1, Buffer<enc> buf2, Buffer<enc> out, STRIPTYPE strip_type)
{
    buf2.trim_padding();
    return string_strip(buf1, out, strip_type, [buf2](Buffer<enc> c, bool right) {
        c.after = (c + 1).buf;
        return buffer_search(buf2, c, -1,
                             enc == ENCODING::UTF8 && right ?
                             FAST_RSEARCH : FAST_SEARCH) >= 0;
    });
}

template <ENCODING enc>
static inline size_t
string_replace(Buffer<enc> buf1, Buffer<enc> buf2, Buffer<enc> buf3, npy_int64 count,
               Buffer<enc> out)
{
    buf1.trim_padding();
    buf2.trim_padding();
    buf3.trim_padding();
    size_t len1 = buf1.buffer_width();
    size_t len2 = buf2.buffer_width();
    size_t len3 = buf3.buffer_width();
    Buffer<enc> end1(buf1.after, 0);

    size_t ret = 0;

    // Only try to replace if replacements are possible.
    if (count <= 0                      // There's nothing to replace.
        || len1 < len2                  // Input is too small to have a match.
        || (len2 <= 0 && len3 <= 0)     // Match and replacement strings both empty.
        || (len2 == len3 && buf2.strcmp(buf3) == 0)) {  // Match and replacement are the same.

        goto copy_rest;
    }

    if (len2 > 0) {
        for (npy_int64 time = 0; time < count; time++) {
            npy_intp pos = buffer_search(buf1, buf2, -1, FAST_SEARCH);
            if (pos < 0) {
                break;
            }

            buf1.buffer_memcpy(out, pos);
            ret += pos;
            out.advance_chars_or_bytes(pos);
            buf1.advance_chars_or_bytes(pos);

            buf3.buffer_memcpy(out, len3);
            ret += len3;
            out.advance_chars_or_bytes(len3);
            buf1.advance_chars_or_bytes(len2);
        }
    }
    else {  // If match string empty, interleave.
        // For fixed-width strings the trimmed width gives the insertion limit.
        if (has_null_padding(enc) && count - 1 > (npy_int64)len1) {
            count = (npy_int64)len1 + 1;
        }
        while (count > 0) {
            // A constant copy size lets the compiler inline single-unit inserts.
            if (has_null_padding(enc) && len3 == 1) {
                buf3.buffer_memcpy(out, 1);
            }
            else {
                buf3.buffer_memcpy(out, len3);
            }
            ret += len3;
            out.advance_chars_or_bytes(len3);

            if (--count <= 0 || (enc == ENCODING::UTF8 && buf1.buf == buf1.after)) {
                break;
            }

            switch (enc) {
                case ENCODING::ASCII:
                case ENCODING::UTF32:
                    buf1.buffer_memcpy(out, 1);
                    ret += 1;
                    break;
                case ENCODING::UTF8:
                    size_t n_bytes = buf1.num_bytes_next_character();
                    buf1.buffer_memcpy(out, n_bytes);
                    ret += n_bytes;
                    break;
            }
            buf1 += 1;
            out += 1;
        }
    }

copy_rest:
    buf1.buffer_memcpy(out, end1 - buf1);
    ret += end1 - buf1;
    if (!has_null_padding(enc)) {
        return ret;
    }
    out.buffer_fill_with_zeros_after_index(end1 - buf1);
    return ret;
}


template <ENCODING enc>
static inline npy_intp
string_expandtabs_length(Buffer<enc> buf, npy_int64 tabsize)
{
    size_t len = buf.num_codepoints();

    npy_intp new_len = 0, line_pos = 0;

    Buffer<enc> tmp = buf;
    for (size_t i = 0; i < len; i++) {
        npy_ucs4 ch = *tmp;
        if (ch == '\t') {
            if (tabsize > 0) {
                npy_intp incr = tabsize - (line_pos % tabsize);
                line_pos += incr;
                new_len += incr;
            }
        }
        else {
            line_pos += 1;
            new_len += enc == ENCODING::UTF8 ? tmp.num_bytes_next_character() : 1;
            if (ch == '\n' || ch == '\r') {
                line_pos = 0;
            }
        }
        if (new_len > INT_MAX  || new_len < 0) {
            npy_gil_error(PyExc_OverflowError, "new string is too long");
            return -1;
        }
        tmp++;
    }
    return new_len;
}


template <ENCODING enc>
static inline npy_intp
string_expandtabs(Buffer<enc> buf, npy_int64 tabsize, Buffer<enc> out)
{
    size_t len = buf.num_codepoints();

    npy_intp new_len = 0, line_pos = 0;

    Buffer<enc> tmp = buf;

    if (enc == ENCODING::UTF8) {
        Buffer<enc> chunk_start = buf;

        for (size_t i = 0; i < len; i++) {
            npy_ucs4 ch = *tmp;
            if (ch == '\t') {
                std::ptrdiff_t span = tmp - chunk_start;
                if (span > 0) {
                    size_t copy_len = (size_t)span;
                    chunk_start.buffer_memcpy(out, copy_len);
                    out.advance_chars_or_bytes(copy_len);
                    new_len += span;
                }
                if (tabsize > 0) {
                    npy_intp incr = tabsize - (line_pos % tabsize);
                    line_pos += incr;
                    new_len += out.buffer_memset((npy_ucs4) ' ', incr);
                    out += incr;
                }
                chunk_start = tmp + 1;
            }
            else {
                line_pos++;
                if (ch == '\n' || ch == '\r') {
                    line_pos = 0;
                }
            }
            tmp++;
        }
        std::ptrdiff_t span = tmp - chunk_start;
        if (span > 0) {
            size_t copy_len = (size_t)span;
            chunk_start.buffer_memcpy(out, copy_len);
            out.advance_chars_or_bytes(copy_len);
            new_len += span;
        }
        return new_len;
    }

    for (size_t i = 0; i < len; i++) {
        npy_ucs4 ch = *tmp;
        if (ch == '\t') {
            if (tabsize > 0) {
                npy_intp incr = tabsize - (line_pos % tabsize);
                line_pos += incr;
                new_len += out.buffer_memset((npy_ucs4) ' ', incr);
                out += incr;
            }
        }
        else {
            line_pos++;
            new_len += out.buffer_memset(ch, 1);
            out++;
            if (ch == '\n' || ch == '\r') {
                line_pos = 0;
            }
        }
        tmp++;
    }
    return new_len;
}


enum class JUSTPOSITION {
    CENTER, LEFT, RIGHT
};

template <ENCODING enc>
static inline npy_intp
string_pad(Buffer<enc> buf, npy_int64 width, npy_ucs4 fill, JUSTPOSITION pos, Buffer<enc> out)
{
    size_t final_width = width > 0 ? width : 0;
    if (final_width > PY_SSIZE_T_MAX) {
        npy_gil_error(PyExc_OverflowError, "padded string is too long");
        return -1;
    }

    size_t len_codepoints = buf.num_codepoints();
    size_t len_bytes = buf.after - buf.buf;

    size_t len;
    if (enc == ENCODING::UTF8) {
        len = len_bytes;
    }
    else {
        len = len_codepoints;
    }

    if (len_codepoints >= final_width) {
        buf.buffer_memcpy(out, len);
        return (npy_intp) len;
    }

    size_t left, right;
    if (pos == JUSTPOSITION::CENTER) {
        size_t pad = final_width - len_codepoints;
        left = pad / 2 + (pad & final_width & 1);
        right = pad - left;
    }
    else if (pos == JUSTPOSITION::LEFT) {
        left = 0;
        right = final_width - len_codepoints;
    }
    else {
        left = final_width - len_codepoints;
        right = 0;
    }

    assert(left >= 0 || right >= 0);
    assert(left <= PY_SSIZE_T_MAX - len && right <= PY_SSIZE_T_MAX - (left + len));

    if (left > 0) {
        out.advance_chars_or_bytes(out.buffer_memset(fill, left));
    }

    buf.buffer_memcpy(out, len);
    out += len_codepoints;

    if (right > 0) {
        out.advance_chars_or_bytes(out.buffer_memset(fill, right));
    }

    return final_width;
}


template <ENCODING enc>
static inline npy_intp
string_zfill(Buffer<enc> buf, npy_int64 width, Buffer<enc> out)
{
    size_t final_width = width > 0 ? width : 0;

    npy_ucs4 fill = '0';
    npy_intp new_len = string_pad(buf, width, fill, JUSTPOSITION::RIGHT, out);
    if (new_len == -1) {
        return -1;
    }

    // when no padding was added there is no sign to move, and the sign
    // position below would be out of bounds
    size_t len = buf.num_codepoints();
    if (len > 0 && final_width > len) {
        size_t offset = final_width - len;
        Buffer<enc> tmp = out + offset;

        npy_ucs4 c = *tmp;
        if (c == '+' || c == '-') {
            tmp.buffer_memset(fill, 1);
            out.buffer_memset(c, 1);
        }
    }

    return new_len;
}


template <ENCODING enc>
static inline void
string_partition(Buffer<enc> buf1, Buffer<enc> buf2, npy_int64 idx,
                 Buffer<enc> out1, Buffer<enc> out2, Buffer<enc> out3,
                 npy_intp *final_len1, npy_intp *final_len2, npy_intp *final_len3,
                 STARTPOSITION pos)
{
    // StringDType uses a ufunc that implements the find-part as well
    assert(enc != ENCODING::UTF8);

    size_t len1 = buf1.num_codepoints();
    size_t len2 = buf2.num_codepoints();

    if (len2 == 0) {
        npy_gil_error(PyExc_ValueError, "empty separator");
        *final_len1 = *final_len2 = *final_len3 = -1;
        return;
    }

    if (idx < 0) {
        if (pos == STARTPOSITION::FRONT) {
            buf1.buffer_memcpy(out1, len1);
            *final_len1 = len1;
            *final_len2 = *final_len3 = 0;
        }
        else {
            buf1.buffer_memcpy(out3, len1);
            *final_len1 = *final_len2 = 0;
            *final_len3 = len1;
        }
        return;
    }

    buf1.buffer_memcpy(out1, idx);
    *final_len1 = idx;
    buf2.buffer_memcpy(out2, len2);
    *final_len2 = len2;
    (buf1 + idx + len2).buffer_memcpy(out3, len1 - idx - len2);
    *final_len3 = len1 - idx - len2;
}


#endif /* _NPY_CORE_SRC_UMATH_STRING_BUFFER_H_ */
