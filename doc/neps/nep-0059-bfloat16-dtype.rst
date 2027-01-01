.. _NEP59:

==============================================
NEP 59 — Add a native bfloat16 DType to NumPy
==============================================

:Author: Jake VanderPlas
:Status: Draft
:Type: Standards Track
:Created: 2026-12-06


Abstract
--------

This NEP proposes adding a native ``bfloat16`` floating-point data type
(``np.dtypes.BFloat16DType``) and corresponding first-class scalar type
(``np.bfloat16``, inheriting from ``np.floating``) to NumPy, implemented using
NumPy 2's extensible DType API (:ref:`NEP 42 <NEP42>`).

``bfloat16`` (Brain Floating Point, 16-bit) has become an industry-standard
floating-point format with native hardware support across modern CPUs, GPUs,
and AI accelerators, standardization in C++23 and RISC-V, and ubiquitous
adoption across array and machine learning frameworks. The standalone
``ml_dtypes`` package has demonstrated strong demand and validated the
user-facing semantics of ``bfloat16`` in NumPy. Making ``bfloat16`` a built-in
NumPy DType brings native, zero-dependency support for this standard format to
the Python scientific ecosystem without breaking legacy C-ABI compatibility.


Motivation and scope
--------------------

``bfloat16`` is a 16-bit floating-point format consisting of 1 sign bit,
8 exponent bits, and 7 explicit significand (mantissa) bits—effectively the
upper 16 bits of IEEE 754 binary32 (``float32``) [1]_. Compared to IEEE 754
binary16 (``float16``), ``bfloat16`` trades 3 bits of mantissa precision for 3
bits of exponent range, giving it the same dynamic range as ``float32``
(roughly :math:`\pm 3.39 \times 10^{38}`) while halving memory footprint and
bandwidth.

Why ``bfloat16`` belongs in core NumPy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Three developments make ``bfloat16`` a strong candidate for native NumPy support:

1. **Ubiquitous hardware support**: ``bfloat16`` is no longer a niche
   accelerator-only format. It is supported natively in hardware across
   mainstream CPUs (Intel AVX-512 BF16 / AMX, AMD Zen 4/5 AVX-512 BF16,
   Armv8.6-A / SVE BF16, and Apple Silicon M2+), GPUs (NVIDIA
   Ampere/Hopper/Blackwell, AMD CDNA and RDNA 3+, Intel Xe), and dedicated
   accelerators (Google TPUs, AWS Trainium/Inferentia). It is also standardized
   as an extended floating-point type in C++23 as ``std::bfloat16_t`` [2]_ and
   in RISC-V via the ratified BF16 ISA extensions (``Zfbfmin``, ``Zvfbfmin``,
   ``Zvfbfwma``) [3]_.
2. **Ecosystem-wide adoption and interoperability gaps**: Every major Python
   array and ML framework—PyTorch (``torch.bfloat16``), JAX
   (``jax.numpy.bfloat16``), TensorFlow (``tf.bfloat16``), CuPy, ONNX,
   Safetensors, and DLPack (``kDLBfloat``)—supports ``bfloat16`` natively.
   Because NumPy serves as the common interchange and host-side analysis layer
   for this ecosystem, lacking native ``bfloat16`` support causes real
   friction whenever arrays cross framework boundaries. In particular,
   PyTorch ``bfloat16`` tensors are currently incompatible with NumPy
   altogether—calling ``tensor.numpy()`` raises
   ``TypeError: Got unsupported ScalarType BFloat16``—forcing users to upcast
   to ``float32`` (doubling memory usage and losing the original dtype) or
   resort to brittle ``uint16`` bit-reinterpretation workarounds.
3. **Proven utility and current limitations of ``ml_dtypes``**: The
   ``ml_dtypes`` package [4]_ (originally extracted from TensorFlow and JAX)
   has proven the usefulness of ``bfloat16`` in NumPy and established clear
   community expectations for its promotion, casting, and formatting behavior.
   However, as an out-of-tree user-defined DType, ``ml_dtypes.bfloat16``
   currently hits several limitations in NumPy:

   - ``np.dtype(ml_dtypes.bfloat16).kind`` is ``'V'`` (void) rather than
     ``'f'`` (floating-point), breaking generic floating-point checks across
     NumPy, SciPy, and downstream libraries.
   - ``ml_dtypes.bfloat16`` cannot inherit from ``np.floating`` (or
     ``np.inexact`` / ``np.number``), so ``isinstance(x, np.floating)``,
     ``np.issubdtype(dt, np.floating)``, and ``np.isdtype(dt, 'real floating')``
     all return ``False``.
   - ``np.finfo`` does not support ``ml_dtypes.bfloat16``, necessitating use of
     wrappers like ``ml_dtypes.finfo``.
   - ``np.save`` cannot round-trip ``ml_dtypes`` bfloat16 values natively without
     losing the dtype (or falling back to pickle if ``ml_dtypes`` someday updates
     to NEP 42 custom dtypes).

   While these gaps could be addressed by further developing NumPy's DType
   extension API—work that would benefit third-party DTypes even if ``bfloat16``
   is not added natively—keeping ``bfloat16`` out-of-tree would still require
   downstream libraries to depend on an external package (or define incompatible
   types) for a format now standardized across modern hardware.

Scope and non-goals
~~~~~~~~~~~~~~~~~~~

**In scope**:

- A built-in ``np.dtypes.BFloat16DType`` implemented via the NEP 42 DType API
  (leaving ``NPY_NTYPES_LEGACY = 24`` untouched).
- A first-class ``np.bfloat16`` scalar type inheriting from ``np.floating``.
- Self-contained C/C++ bit-level conversion and math routines with no new
  build-time or runtime dependencies.
- Full support for core NumPy operations: casts (including ``casting='same_value'``),
  elementwise arithmetic/math/comparison/logical ufuncs, reductions with
  ``float32`` accumulation, ``matmul``/``dot``/``vecdot``/``matvec``/``vecmat``,
  ``einsum``, ``sort``/``argsort``, ``np.finfo``, Dragon4 formatting,
  ``pickle``, native ``.npy`` serialization, PEP 3118 buffer protocol, DLPack
  (``kDLBfloat``), and typing stubs.
- Graceful coexistence with existing ``ml_dtypes.bfloat16`` installations.

**Out of scope**:

- **Lower-precision ML formats (FP8, FP6, FP4, MX formats)**: Formats such as
  ``float8_e4m3fn``, ``float8_e5m2``, and OCP microscaling types are still
  evolving rapidly and are much more specialized; they should remain in
  ``ml_dtypes``.
- **Native ``bcomplex32`` / ``complex32``**: This NEP does not add 32-bit
  complex types; combining ``bfloat16`` with complex types promotes to
  ``complex64`` or wider.
- **Native 16-bit BLAS/LAPACK or FFT kernels**: Like ``float16``, routines
  backed by libraries without 16-bit kernels either promote to ``float32``
  (e.g., ``np.fft``) or require explicit casting (e.g., ``np.linalg``
  decompositions).
- **Hardware-specific SIMD/ISA dispatch in the initial implementation**:
  Portable C/C++ implementations are proposed first, with architecture-specific
  AVX-512 BF16 / ARM BF16 fast paths left as clean follow-up optimizations.


Usage and impact
----------------

With this NEP implemented, ``np.bfloat16`` behaves like a first-class built-in
floating-point type alongside ``np.float16``, ``np.float32``, and
``np.float64``::

    >>> import numpy as np
    >>> issubclass(np.bfloat16, np.floating)
    True
    >>> np.issubdtype(np.bfloat16, np.floating)
    True
    >>> np.isdtype(np.bfloat16, "real floating")
    True

    >>> x = np.array([1.0, 2.5, -3.5], dtype=np.bfloat16)
    >>> x.dtype
    dtype('bfloat16')
    >>> x.dtype.kind, x.dtype.itemsize
    ('f', 2)

    >>> x + 1.5  # NEP 50: Python scalars do not upcast bfloat16
    array([ 2.5,  4. , -2. ], dtype=bfloat16)
    >>> (x + np.float16(1.0)).dtype  # float16 + bfloat16 -> float32
    dtype('float32')
    >>> np.sum(x)  # float32 internal accumulation, bfloat16 output
    np.bfloat16(0.0)

    >>> info = np.finfo(np.bfloat16)
    >>> (info.bits, info.nmant, info.nexp, float(info.eps), float(info.max))
    (16, 7, 8, 0.0078125, 3.3895313892515355e+38)

Arrays serialize cleanly without pickle and interchange zero-copy with other
frameworks via DLPack::

    >>> np.save("weights.npy", x, allow_pickle=False)
    >>> np.load("weights.npy", allow_pickle=False)
    array([ 1. ,  2.5, -3.5], dtype=bfloat16)

    >>> # Zero-copy DLPack round-trip (kDLBfloat, 16-bit)
    >>> y = np.from_dlpack(x)
    >>> y.dtype
    dtype('bfloat16')

For existing ``ml_dtypes`` users, ``np.bfloat16`` is designed to be a near
drop-in replacement for ``ml_dtypes.bfloat16`` with matching promotion rules,
rounding semantics, and ``finfo`` constants, while unlocking native
``np.floating`` inheritance and built-in NumPy integration.


Backward compatibility
----------------------

1. **C-ABI preservation**: ``PyArray_BFloat16DType`` is implemented as a
   new-style DType (like ``StringDType`` in :ref:`NEP 55 <NEP55>`) with
   ``NPY_BFLOAT16 = 2057`` (immediately following ``NPY_VSTRING = 2056``).
   ``NPY_NTYPES_LEGACY`` remains ``24``, so existing C extensions compiled
   against the NumPy 2.x ABI are unaffected.
2. **Coexistence with ``ml_dtypes.bfloat16``**: During the transition period,
   many environments will have both NumPy and ``ml_dtypes`` installed. Because
   ``np.dtype(np.bfloat16)`` and ``np.dtype(ml_dtypes.bfloat16)`` are distinct
   DTypes—and ``np.from_dlpack`` checks the user DLPack registry before falling
   back to native ``NPY_BFLOAT16``—existing ``ml_dtypes`` installations continue
   to work alongside native ``bfloat16``. Handling the longer-term transition
   (such as aliasing ``ml_dtypes.bfloat16`` to ``np.bfloat16``) can be left to
   the judgment of the ``ml_dtypes`` maintainers (among which is the author of
   this NEP).
3. **``np.typecodes`` impact**: If a single-character typecode is assigned and
   included in ``np.typecodes['Float']`` / ``np.typecodes['AllFloat']`` /
   ``np.typecodes['All']``, downstream tests and code that iterate over
   ``np.typecodes['All']`` (for instance, Cython fused-type dispatchers in
   SciPy that explicitly exclude ``'e'`` for ``float16``) will encounter the
   new code. See `Typecode and character representation`_ below for a detailed
   analysis of this tradeoff.
4. **``.npy`` format**: Arrays saved with ``dtype=np.bfloat16`` write
   ``'<bfloat16'`` or ``'>bfloat16'`` in the ``.npy`` header ``descr`` field
   (matching the existing ``__array_interface__['typestr']`` convention for
   named dtypes). Older versions of NumPy without native ``bfloat16`` will
   raise ``TypeError: data type '<bfloat16' not understood`` when loading such
   files, which is preferable to silently misinterpreting the bytes.


Detailed description
--------------------

Numeric format and rounding semantics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``bfloat16`` uses the standard IEEE-754-compatible binary layout:

- **Sign**: 1 bit (bit 15)
- **Exponent**: 8 bits (bits 14–7), bias 127 (identical to ``float32``)
- **Significand**: 7 explicit bits (bits 6–0), 1 implicit leading bit for
  normals

Special values follow IEEE 754: ``±0.0`` (``0x0000`` / ``0x8000``),
subnormals (``2^-133`` to ``(1 - 2^-7) * 2^-126``), ``±inf`` (``0x7f80`` /
``0xff80``), and quiet/signaling NaNs (canonical quiet NaN ``0x7fc0``).

All conversions into ``bfloat16`` use **round-to-nearest-even** and avoid
double rounding:

- ``float32 -> bfloat16`` rounds the 32-bit pattern directly with tie-to-even
  and quiet-NaN canonicalization.
- ``float64 -> bfloat16``, ``longdouble -> bfloat16``,
  ``int32/utin32/int64/uint64 -> bfloat16``, and arbitrary-precision Python
  ``int -> bfloat16`` use **round-to-odd** narrowing into an intermediate
  ``float32`` (or 53-bit ``double`` for large Python ``int``) before final
  round-to-nearest-even to ``bfloat16``, guaranteeing a single correctly
  rounded result in all cases.
- Floating-point status flags (``NPY_FPE_OVERFLOW``, ``NPY_FPE_INVALID``,
  ``NPY_FPE_DIVIDEBYZERO``) are raised and checked consistently with
  ``float16`` and ``float32`` across ufuncs, casts, scalar construction,
  ``fromhex``, ``round``, and array item assignment.

DType and scalar architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **DType class**: ``np.dtypes.BFloat16DType`` is a non-parametric NEP 42
  DType (``NPY_DT_NUMERIC``) subclassing ``np.dtypes.FloatingAbstractDType``,
  with ``type_num = NPY_BFLOAT16`` (``2057``), ``kind = 'f'``, ``elsize = 2``,
  ``alignment = 2``, native byteorder ``'='`` (and swapped singleton for
  non-native byteorder), and support for ``metadata`` and ``newbyteorder()``.
- **Scalar class**: ``np.bfloat16`` (``PyBFloat16ArrType_Type``) has
  ``tp_base = &PyFloatingArrType_Type``, making it a true subclass of
  ``np.floating``, ``np.inexact``, ``np.number``, and ``np.generic``. It
  implements ``__hash__`` (matching Python ``float``/``int`` for equal values),
  ``is_integer``, ``as_integer_ratio``, ``hex``, ``fromhex``, ``__trunc__``,
  ``__floor__``, ``__ceil__``, ``__round__``, ``__format__``, ``__reduce__``,
  ``__class_getitem__`` (raising ``TypeError``, matching other concrete scalar
  types), and PEP 3118 buffer export.
- **Formatting**: ``str`` / ``repr`` and ``np.array2string`` use NumPy's
  Dragon4 algorithm tuned for ``bfloat16``'s 7-bit mantissa, producing
  shortest-round-trip decimal representations (e.g., ``np.bfloat16(1.5)``
  formats as ``'1.5'``, not ``'1.500000'``).

Design decisions and tradeoffs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Three key design questions govern how ``bfloat16`` integrates into NumPy. Each
involves concrete tradeoffs discussed below.

1. Breadth of support across NumPy
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

NumPy's API spans core array mechanics, elementwise ufuncs, linear algebra,
FFTs, random number generation, polynomials, and I/O. Supporting ``bfloat16``
uniformly across every submodule is neither necessary nor always desirable
(for example, 7 bits of mantissa precision is generally unsuitable for direct
Cholesky/SVD factorizations or FFT twiddle factors).

We propose a **three-tier support model**, closely mirroring ``np.float16``:

- **Tier 1 — Native ``bfloat16`` execution (in ``numpy._core``)**:
  All core array creation, indexing, slicing, copying (including overlap-safe
  copies), sorting/``argsort`` (with NaNs sorted to the end), casts to/from
  all built-in numeric, ``object``, ``bytes``/``str``, ``StringDType``, and
  ``timedelta64`` dtypes (including ``casting='same_value'``), elementwise
  arithmetic, math, comparison, logical, and ``clip`` ufuncs, reductions
  (``sum``, ``prod``, ``mean``, ``var``, ``std``, ``min``, ``max``, ``minmax``,
  ``argmin``, ``argmax``, ``cumsum``, ``cumprod``—accumulating internally in
  ``float32`` where applicable with pairwise summation for ``sum`` to prevent
  catastrophic precision loss), ``matmul`` / ``dot`` / ``vecdot`` / ``matvec``
  / ``vecmat`` / ``einsum``, ``np.finfo``, ``np.save``/``np.load``, ``pickle``,
  and DLPack.
- **Tier 2 — Transparent promotion to ``float32``**:
  Submodules whose underlying C/Fortran algorithms lack 16-bit kernels and
  already promote ``float16`` to ``float32``—notably ``numpy.fft``
  (PocketFFT)—should promote ``bfloat16`` inputs to ``float32`` (returning
  ``complex64``/``float32``).
- **Tier 3 — Explicitly unsupported (require user cast)**:
  ``numpy.linalg`` LAPACK decompositions (``svd``, ``eig``, ``inv``, ``solve``,
  ``cholesky``, ``qr``, etc.) and ``numpy.random`` low-level samplers do not
  support ``float16`` today and should likewise not silently upcast
  ``bfloat16``; users can cast to ``float32`` explicitly when needed.

**Tradeoff**: An alternative is to restrict Tier 1 even further (e.g., storage
and casting only, with no ufuncs, or promoting all ufuncs to ``float32``).
However, ``float16`` and ``ml_dtypes.bfloat16`` users strongly expect
``x + y``, ``np.exp(x)``, ``x @ y``, and ``x.sum()`` to work directly on
``bfloat16`` arrays and return ``bfloat16`` results. Supporting Tier 1 via
``float32`` intermediate computation inside the strided loops keeps the C++
implementation compact (~1,000 lines for all ufuncs) while matching
``ml_dtypes`` and accelerator semantics.

2. Type promotion semantics
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Type promotion must satisfy three constraints:

1. **Consistency with :ref:`NEP 50 <NEP50>`**: Weak Python scalars (``int``,
   ``float``) must not upcast ``bfloat16`` arrays (``bf16_arr + 1`` and
   ``bf16_arr + 1.5`` remain ``bfloat16``).
2. **Value-preserving lattice where possible**: Combining ``bfloat16`` with
   another NumPy dtype should produce the smallest dtype that can represent
   both types' value ranges/precisions, matching ``float16`` conventions.
3. **Compatibility with ``ml_dtypes.bfloat16`` and JAX/PyTorch**: Existing
   users rely on well-established promotion rules.

The proposed promotion table for ``np.result_type(np.bfloat16, other)`` is:

+----------------------------+---------------------------+---------------------------------------------------+
| Other DType                | Promoted DType            | Rationale                                         |
+============================+===========================+===================================================+
| ``bool``                   | ``bfloat16``              | Exact representation                              |
+----------------------------+---------------------------+---------------------------------------------------+
| ``int8``, ``uint8``        | ``bfloat16``              | 8-bit ints fit exactly in 7+1 bits of significand |
+----------------------------+---------------------------+---------------------------------------------------+
| ``int16``, ``uint16``      | ``float32``               | 16-bit ints exceed ``bfloat16``'s 8-bit precision |
+----------------------------+---------------------------+---------------------------------------------------+
| ``int32``..``uint64``      | ``float64``               | Matches ``float16``/``float32`` promotion rules   |
+----------------------------+---------------------------+---------------------------------------------------+
| ``float16``                | ``float32``               | Neither is a superset; ``float32`` contains both  |
+----------------------------+---------------------------+---------------------------------------------------+
| ``bfloat16``               | ``bfloat16``              | Same type                                         |
+----------------------------+---------------------------+---------------------------------------------------+
| ``float32``                | ``float32``               | ``float32`` is an exact superset of ``bfloat16``  |
+----------------------------+---------------------------+---------------------------------------------------+
| ``float64``                | ``float64``               | ``float64`` is an exact superset of ``bfloat16``  |
+----------------------------+---------------------------+---------------------------------------------------+
| ``longdouble``             | ``longdouble``            | Superset                                          |
+----------------------------+---------------------------+---------------------------------------------------+
| ``complex64`` / ``128`` /  | ``complex64`` / ``128`` / | Smallest complex superset                         |
| ``clongdouble``            | ``clongdouble``           |                                                   |
+----------------------------+---------------------------+---------------------------------------------------+
| Python ``int`` / ``float`` | ``bfloat16``              | NEP 50 weak scalar promotion                      |
+----------------------------+---------------------------+---------------------------------------------------+
| ``str`` / ``bytes`` /      | ``U32`` / ``S32``         | Matches ``float16``/``float32`` string promotion  |
| ``StringDType``            | / ``StringDType``         |                                                   |
+----------------------------+---------------------------+---------------------------------------------------+

**Key promotion tradeoffs**:

- **``float16 + bfloat16 -> float32``**: ``float16`` has more precision (10
  mantissa bits vs. 7) while ``bfloat16`` has more range (8 exponent bits vs.
  5). Neither can represent the other, so ``float32`` (8 exponent, 23 mantissa
  bits) is the unique smallest common IEEE superset. This matches ``ml_dtypes``,
  JAX, and PyTorch.
- **``int8`` / ``uint8`` + ``bfloat16 -> bfloat16``**: Because ``bfloat16`` has
  8 bits of effective significand (7 stored + 1 implicit leading bit), every
  ``int8`` ([-128, 127]) and ``uint8`` ([0, 255]) value is represented
  *exactly* in ``bfloat16`` with zero rounding error. (By contrast, ``int16``
  and ``uint16`` require 15–16 bits of precision and therefore promote to
  ``float32``.)
- **``float_power``**: Following NumPy's contract for ``np.float_power``,
  ``bfloat16`` inputs promote to at least ``float64``.

3. Typecode and character representation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

NumPy's single-character typecode namespace (``NPY_TYPECHAR``) and Python's
``struct`` / PEP 3118 buffer format characters are heavily crowded. Most ASCII
letters are already claimed by NumPy's ``NPY_TYPECHAR``, ``dtype.kind``, or
Python's ``struct``/PEP 3118 format codes. The main remaining candidates
for ``bfloat16`` are:

+-------------------+--------------------------------------+-----------------------------------------------+
| Option            | Pros                                 | Cons                                          |
+===================+======================================+===============================================+
| **``'E'``**       | - Established precedent in           | - Breaks NumPy's float casing rule where      |
|                   |   ``ml_dtypes.bfloat16`` (NumPy 1.x) |   lowercase = real (``e``, ``f``, ``d``,      |
|                   |   and TensorFlow/JAX tooling.        |   ``g``) and uppercase = complex (``F``,      |
|                   | - Free in NumPy and CPython          |   ``D``, ``G``); ``'E'`` looks like           |
|                   |   ``struct`` / PEP 3118.             |   ``complex32``.                              |
|                   | - Visually paired with ``'e'``       | - Adding ``'E'`` to ``np.typecodes['All']``   |
|                   |   (both 16-bit floats).              |   affects downstream loops over               |
|                   | - Enables single-char ``memoryview`` |   ``np.typecodes['All']`` (e.g., SciPy Cython |
|                   |   format and ``np.dtype('E')``.      |   fused-type tests that exclude ``'e'``).     |
+-------------------+--------------------------------------+-----------------------------------------------+
| **Lowercase**     | - Preserves lowercase = real float   | - Zero mnemonic connection to ``bfloat16``.   |
| (``'y'``,         |   (leaving uppercase for complex).   | - Breaks compatibility with existing code     |
| ``'k'``, ``'r'``) | - Free in NumPy, ``struct``,         |   expecting ``'E'``.                          |
|                   |   PEP 3118, and ``ml_dtypes``.       | - Still requires PEP 3118 / ``struct``        |
|                   |                                      |   coordination with CPython and impacts       |
|                   |                                      |   ``np.typecodes['All']``.                    |
+-------------------+--------------------------------------+-----------------------------------------------+
| **No 1-char**     | - Aligns with NEP 42's direction of  | - No ``np.dtype('E')`` shorthand and not      |
| **code**          |   not consuming scarce 1-char codes  |   included in ``np.typecodes['Float']`` /     |
| (``'\0'`` / name  |   for new DTypes.                    |   ``np.typecodes['All']``.                    |
| ``'bfloat16'``)   | - Zero CPython ``struct``/PEP 3118   | - ``memoryview`` cannot round-trip a          |
|                   |   standardization friction.          |   ``bfloat16``-typed format string without    |
|                   | - Does not break downstream          |   a PEP 3118 format code (would have to       |
|                   |   ``for t in np.typecodes['All']``   |   reject buffer export or lose type info).    |
|                   |   loops (e.g., SciPy, h5py).         | - Code dispatching on ``dtype.char`` needs    |
|                   |                                      |   explicit ``bfloat16`` handling.             |
+-------------------+--------------------------------------+-----------------------------------------------+

**Structured dtypes**: ``bfloat16`` can be used in structured dtypes even
without a single-character typecode. Field specifications accept the scalar
type or full name—including byteorder prefixes—in both list/dict and
comma-separated forms (e.g., ``np.dtype([('a', np.bfloat16), ('b', 'i4')])``
and ``np.dtype('<bfloat16, i4')``), and ``dtype.descr`` uses ``dtype.str``
(``[('a', '<bfloat16'), ('b', '<i4')]``), so ``repr`` and pickle-free ``.npy``
serialization work identically either way. The main difference is the PEP 3118
buffer protocol: with a character code such as ``'E'``, ``memoryview`` can
export a typed struct format string (``'T{E:a:=i:b:}'``), whereas without one,
structured arrays containing ``bfloat16`` fields cannot expose a typed PEP 3118
format string.

**Recommendation**: Regardless of ``dtype.char``, ``dtype.str`` should use
``'<bfloat16'`` / ``'>bfloat16'`` for ``.npy`` headers and
``__array_interface__['typestr']`` so serialization never depends on a
single-character code. The draft prototype currently uses ``'E'`` (matching
``ml_dtypes`` and enabling PEP 3118 ``memoryview`` round-trips, ideally paired
with a CPython PEP to reserve the code in ``struct``), but this NEP leaves the
final choice between **``'E'``** and **no single-character code** as an explicit
decision point for community consensus.

C API and serialization
~~~~~~~~~~~~~~~~~~~~~~~

- **C API**: Export ``NPY_BFLOAT16 = 2057``, ``NPY_BFLOAT16LTR`` (if a char
  code is adopted), ``PyArray_BFloat16DType``, and ``PyBFloat16ArrType_Type``
  (with ``typedef npy_uint16 npy_bfloat16``).
- **``.npy`` format**: Special-case ``np.bfloat16`` in
  ``numpy.lib.format.dtype_to_descr`` so ``np.save(..., allow_pickle=False)``
  writes ``'<bfloat16'`` or ``'>bfloat16'`` directly instead of falling back
  to pickle.
- **DLPack**: Map ``NPY_BFLOAT16`` to ``DLDataType{kDLBfloat, 16, 1}`` in
  ``__dlpack__`` and fall back to ``NPY_BFLOAT16`` in ``np.from_dlpack`` when
  no custom DLPack dtype is registered for ``(kDLBfloat, 16)``.


Related work
------------

- **``ml_dtypes``** [4]_: Provides out-of-tree NumPy DTypes for ``bfloat16``,
  along with a variety of narrow floating, complex, and integer types. Its
  ``bfloat16`` promotion and rounding semantics directly inform this NEP.
- **PyTorch, JAX, TensorFlow**: All provide native ``bfloat16`` tensors and
  support DLPack ``kDLBfloat`` exchange.
- **Array API Standard** [5]_: Ongoing discussions around optional ``bfloat16``
  support benefit directly from NumPy having a first-class ``np.bfloat16``
  with ``np.isdtype(np.bfloat16, 'real floating') == True``.
- **NEP 42** (:ref:`NEP42`), **NEP 50** (:ref:`NEP50`), and **NEP 55**
  (:ref:`NEP55`): Establish the extensible DType architecture, weak scalar
  promotion rules, and precedent for built-in non-legacy DTypes
  (``StringDType``).


Implementation
--------------

A working prototype of phases 1–4 below can be found in the following pull
request: https://github.com/numpy/numpy/pull/33614.
It demonstrates that native ``bfloat16`` can be implemented cleanly inside
``numpy._core`` without external dependencies.

1. **Phase 1 — Core DType, scalar, and bit-level math**:
   Add ``bfloat16_math.h`` (portable C/C++ round-to-nearest-even and
   round-to-odd helpers), ``PyArray_BFloat16DType``, ``PyBFloat16ArrType_Type``,
   Dragon4 formatting, ``NPY_DT_get_constant`` for ``np.finfo``, and
   ``sort``/``argsort``.
2. **Phase 2 — Casts and ``same_value`` support**:
   Register casts between ``bfloat16`` and all built-in numeric, ``object``,
   ``bytes``/``str``, ``StringDType``, and ``timedelta64`` dtypes, including
   unaligned strided loops, overlap-safe self-copy, and
   ``NPY_SAME_VALUE_CASTING_FLAG``.
3. **Phase 3 — Ufuncs, promoters, and reductions**:
   Register unary/binary/comparison/logical/``clip``/``divmod``/``modf``/
   ``frexp``/``ldexp`` and linear-algebra gufuncs (``matmul``, ``vecdot``,
   ``matvec``, ``vecmat``), ``einsum`` sum-of-products, ``float32``-accumulated
   reductions (pairwise ``sum``, ``prod``, ``mean``, ``var``, ``std``), and
   NEP 50 ufunc promoters.
4. **Phase 4 — Serialization, interop, and typing**:
   Add native ``.npy`` serialization, ``pickle`` (native and byte-swapped),
   DLPack ``kDLBfloat`` support, ``numpy.fft`` promotion to ``float32``,
   ``numpy.typing`` stubs, and comprehensive unit tests.
5. **Phase 5 — (future work) Ecosystem coordination & optional SIMD acceleration**:
   Coordinate with ``ml_dtypes`` (aliasing ``ml_dtypes.bfloat16`` to ``np.bfloat16``)
   and downstream libraries (SciPy, h5py), and optionally add AVX-512 BF16 / ARM BF16
   vectorized loops.


Alternatives
------------

1. **Keep ``bfloat16`` solely in ``ml_dtypes``**:
   Avoids adding a DType to NumPy core, and many of ``ml_dtypes``'s current
   integration gaps (``dtype.kind == 'V'``, ``np.floating`` inheritance,
   ``np.finfo``, and pickle-free ``.npy`` serialization) could be addressed by
   further developing NumPy's DType extension API—work that is desirable even
   apart from this NEP. Even with a richer extension API, however, keeping
   ``bfloat16`` out-of-tree continues to force every downstream library to
   either take a dependency on ``ml_dtypes`` (like JAX, TensorFlow, and ONNX)
   or define its own incompatible ``bfloat16`` (like PyTorch).
2. **Add ``bfloat16`` as a legacy DType**:
   Would simplify some internal switch statements in ``multiarray`` and
   ``umath``, but breaks C-ABI compatibility for extensions that size tables
   by ``NPY_NTYPES_LEGACY`` and runs directly counter to NEP 42.
3. **Add FP8/FP4 dtypes alongside ``bfloat16``**:
   Unlike ``bfloat16`` (a single, universally standardized format with broad
   CPU/GPU/C++23 support), 8-bit and 4-bit formats exist in many incompatible
   variants (E4M3FN, E4M3FNUZ, E5M2, E5M2FNUZ, E2M1, MX scales). Keeping those
   in ``ml_dtypes`` avoids bloating NumPy core with rapidly shifting formats.
4. **Promote all ``bfloat16`` arithmetic to ``float32``**:
   Would make ``bfloat16`` a storage-only format where ``bf16 + bf16`` returns
   ``float32``. While occasionally proposed to avoid low-precision surprises,
   this diverges sharply from ``float16``, ``ml_dtypes.bfloat16``, PyTorch,
   and JAX, and defeats the memory-bandwidth benefits of ``bfloat16`` in
   chaining operations.


Discussion
----------

- NumPy mailing list discussion: https://mail.python.org/archives/list/numpy-discussion@python.org/message/PBB2MMVF6LSZJUNYB4VLQKVMLCUNBMGH
- Draft implementation: https://github.com/numpy/numpy/pull/33614
- GitHub tracking issue / PR: https://github.com/numpy/numpy/pull/33601


References and footnotes
------------------------

.. [1] Wang, S., & Kanwar, P. (2019). *BFloat16: The secret to high performance
   on Cloud TPUs*. Google Cloud Blog.
.. [2] ISO/IEC 14882:2024 (C++23), ``<stdfloat>`` — ``std::bfloat16_t``
   (P1467R9: Extended floating-point types and standard names).
.. [3] RISC-V International — BFloat16 ISA Extensions (``Zfbfmin``,
   ``Zvfbfmin``, ``Zvfbfwma``). https://github.com/riscv/riscv-bfloat16
.. [4] ``ml_dtypes``: Stand-alone implementation of several NumPy dtype
   extensions used in machine learning. https://github.com/jax-ml/ml_dtypes
.. [5] Consortium for Python Data API Standards — Python Array API Standard.
   https://data-apis.org/array-api/


Copyright
---------

This document has been placed in the public domain.
