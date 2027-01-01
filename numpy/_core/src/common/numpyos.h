#ifndef NUMPY_CORE_SRC_COMMON_NPY_NUMPYOS_H_
#define NUMPY_CORE_SRC_COMMON_NPY_NUMPYOS_H_

#ifdef __cplusplus
extern "C" {
#endif

NPY_NO_EXPORT char*
NumPyOS_ascii_formatd(char *buffer, size_t buf_size,
                      const char *format,
                      double val, int decimal);

NPY_NO_EXPORT char*
NumPyOS_ascii_formatf(char *buffer, size_t buf_size,
                      const char *format,
                      float val, int decimal);

NPY_NO_EXPORT char*
NumPyOS_ascii_formatl(char *buffer, size_t buf_size,
                      const char *format,
                      long double val, int decimal);

NPY_NO_EXPORT double
NumPyOS_ascii_strtod(const char *s, char** endptr);

NPY_NO_EXPORT long double
NumPyOS_ascii_strtold(const char *s, char** endptr);

NPY_NO_EXPORT int
NumPyOS_ascii_ftolf(FILE *fp, double *value);

NPY_NO_EXPORT int
NumPyOS_ascii_ftoLf(FILE *fp, long double *value);

NPY_NO_EXPORT int
NumPyOS_ascii_isspace(int c);

NPY_NO_EXPORT int
NumPyOS_ascii_isalpha(char c);

NPY_NO_EXPORT int
NumPyOS_ascii_isdigit(char c);

NPY_NO_EXPORT int
NumPyOS_ascii_isalnum(char c);

NPY_NO_EXPORT int
NumPyOS_ascii_islower(char c);

NPY_NO_EXPORT int
NumPyOS_ascii_isupper(char c);

NPY_NO_EXPORT int
NumPyOS_ascii_tolower(int c);

/* Convert a string to an int in an arbitrary base */
NPY_NO_EXPORT npy_longlong
NumPyOS_strtoll(const char *str, char **endptr, int base);

/* Convert a string to an int in an arbitrary base */
NPY_NO_EXPORT npy_ulonglong
NumPyOS_strtoull(const char *str, char **endptr, int base);

/* Returned if text holds an integer that the requested type cannot represent */
#define NPY_INTEGER_OUT_OF_BOUNDS (-3)

/* Read a decimal integer as sign and magnitude from a string or a file */
NPY_NO_EXPORT int
NumPyOS_ascii_strtoint(const char *str, char **endptr,
                       npy_bool *negative, npy_ulonglong *magnitude);

NPY_NO_EXPORT int
NumPyOS_ascii_ftoint(FILE *fp, npy_bool *negative, npy_ulonglong *magnitude);

#ifdef __cplusplus
}
#endif

#endif  /* NUMPY_CORE_SRC_COMMON_NPY_NUMPYOS_H_ */
