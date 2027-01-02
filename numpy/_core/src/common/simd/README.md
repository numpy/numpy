# NumPy SIMD Wrapper for Highway

This directory contains a lightweight C++ wrapper over Google's [Highway](https://github.com/google/highway) SIMD library, designed specifically for NumPy's needs.

> **Note**: This directory also contains the C interface of universal intrinsics (under `simd.h`) which is no longer supported. The Highway wrapper described in this document should be used instead for all new SIMD code.

## Overview

The wrapper simplifies Highway's SIMD interface by eliminating class tags and using lane types directly, which can be deduced from arguments in most cases. This design makes the SIMD code more intuitive and easier to maintain while still leveraging Highway generic intrinsics.

## Architecture

The wrapper consists of two main headers:

1. `simd.hpp`: The main header that defines namespaces and includes configuration macros
2. `simd.inc.hpp`: Implementation details included by `simd.hpp` multiple times for different namespaces

Next to them:

- `intdiv.hpp`: scalar helpers for dividing by a run-time invariant integer (see [Integer Division Helpers](#integer-division-helpers))
- `numpy/_core/src/umath/simd_loops.hpp`: generic ufunc inner loops built on the wrapper (see [Writing Ufunc Loops](#writing-ufunc-loops))

Additionally, this directory contains legacy C interface files for universal intrinsics (`simd.h` and related files) which are deprecated and should not be used for new code. All new SIMD code should use the Highway wrapper.


## Usage

### Basic Usage

```cpp
#include "simd/simd.hpp"

// Use np::simd for maximum width SIMD operations
using namespace np::simd;
float *data = /* ... */;
Vec<float> v = LoadU(data);
v = Add(v, v);
StoreU(v, data);

// Use np::simd128 for fixed 128-bit SIMD operations
using namespace np::simd128;
Vec<float> v128 = LoadU(data);
v128 = Add(v128, v128);
StoreU(v128, data);
```

### Checking for SIMD Support

```cpp
#include "simd/simd.hpp"

// Check if SIMD is enabled
#if NPY_HWY
    // SIMD code
#else
    // Scalar fallback code
#endif

// Check for float64 support
#if NPY_HWY_F64
    // Use float64 SIMD operations
#endif

// Check for FMA support
#if NPY_HWY_FMA
    // Use FMA operations
#endif
```

## Type Support and Constraints

The wrapper provides type constraints to help with SFINAE (Substitution Failure Is Not An Error) and compile-time type checking:

- `kSupportLane<TLane>`: Determines whether the specified lane type is supported by the SIMD extension.
  ```cpp
  // Base template - always defined, even when SIMD is not enabled (for SFINAE)
  template <typename TLane>
  constexpr bool kSupportLane = NPY_HWY != 0;
  template <>
  constexpr bool kSupportLane<double> = NPY_HWY_F64 != 0;
  ```

- `kMaxLanes<TLane>`: Maximum number of lanes supported by the SIMD extension for the specified lane type.
  ```cpp
  template <typename TLane>
  constexpr size_t kMaxLanes = HWY_MAX_LANES_D(_Tag<TLane>);
  ```

```cpp
#include "simd/simd.hpp"

// Check if float64 operations are supported
if constexpr (np::simd::kSupportLane<double>) {
    // Use float64 operations
}
```

These constraints allow for compile-time checking of which lane types are supported, which can be used in SFINAE contexts to enable or disable functions based on type support.

## Available Operations

The wrapper provides the following common operations that are used in NumPy:

- Vector creation operations:
  - `Zero`: Returns a vector with all lanes set to zero
  - `Set`: Returns a vector with all lanes set to the given value
  - `Undefined`: Returns an uninitialized vector
  
- Memory operations:
  - `LoadU`: Unaligned load of a vector from memory
  - `StoreU`: Unaligned store of a vector to memory
  - `LoadN`: Loads the first `n` lanes and zeroes the rest; never touches memory past `ptr + n`
  - `LoadNOr`: Like `LoadN`, but fills the rest from a given vector, e.g. 1.0 so that a reciprocal of the unused lanes raises no divide-by-zero
  - `StoreN`: Stores the first `n` lanes; never touches memory past `ptr + n`
  - `LoadInterleaved2`: Loads (a, b) pairs, such as complex (real, imag), into two vectors
  
- Strided memory operations (see [Strided Access](#strided-access)):
  - `IsLoadableStride`, `IsStorableStride`: Whether a byte stride can be used with the operations below
  - `LoadStrided`: Loads lane `i` from `ptr[i * stride]`
  - `LoadStridedN`, `LoadStridedNOr`: Partial strided loads, like `LoadN` and `LoadNOr`
  - `StoreStrided`: Stores lane `i` to `ptr[i * stride]`
  - `StoreStridedN`: Partial strided store, like `StoreN`
  - `LoadStridedInterleaved2`: Loads (a, b) pairs whose first elements are `stride` apart and splits them into two vectors, like `LoadInterleaved2`; builds each vector from plain loads rather than a gather where it can
  
- Vector information:
  - `Lanes`: Returns the number of vector lanes based on the lane type
  
- Type conversion:
  - `BitCast`: Reinterprets a vector to a different type without modifying the underlying data
  - `VecFromMask`: Converts a mask to a vector
  - `PackMasksToBool`: Packs the masks of `sizeof(TLane)` consecutive vectors into one vector of numpy bools (1 or 0), in order
  
- Comparison operations:
  - `Eq`: Element-wise equality comparison
  - `Le`: Element-wise less than or equal comparison
  - `Lt`: Element-wise less than comparison
  - `Gt`: Element-wise greater than comparison
  - `Ge`: Element-wise greater than or equal comparison
  
- Floating-point classification:
  - `IsNaN`, `IsInf`, `IsFinite`: Element-wise classification, returning a mask
  - `IsNegative`: Tests the sign bit, so it is true for `-0.0` and negative NaNs (numpy's `signbit`)
  
- Arithmetic operations:
  - `Add`: Element-wise addition
  - `Sub`: Element-wise subtraction
  - `Mul`: Element-wise multiplication
  - `Div`: Element-wise division
  - `MulAdd`: Element-wise `a * b + c`, fused where the target has FMA
  - `Neg`: Element-wise negation (signed integers and floats)
  - `Min`: Element-wise minimum
  - `Max`: Element-wise maximum
  - `Abs`: Element-wise absolute value
  - `Sqrt`: Element-wise square root
  - `Round`, `Floor`, `Ceil`, `Trunc`: Rounding to an integral value; `Round` rounds ties to even (numpy's `rint`)
  
- Selection:
  - `IfThenElse`: `mask ? a : b`
  - `IfThenElseZero`: `mask ? a : 0`
  
- Logical operations:
  - `And`: Bitwise AND
  - `Or`: Bitwise OR
  - `Xor`: Bitwise XOR
  - `AndNot`: Bitwise AND NOT (a & ~b)
  - `Not`: Bitwise NOT

Additional Highway operations can be accessed via the `hn` namespace alias inside the `simd` or `simd128` namespaces.

### Strided Access

Ufunc inner loops receive byte strides in `steps[]`. Check them before using the strided operations, and fall back to a scalar loop if they fail:

```cpp
using namespace np::simd;
if (IsLoadableStride<float>(steps[0]) && IsStorableStride<float>(steps[1])) {
    // element strides from here on; divide by a signed size, as strides may be negative
    const ptrdiff_t ssrc = steps[0] / static_cast<ptrdiff_t>(sizeof(float));
    const ptrdiff_t sdst = steps[1] / static_cast<ptrdiff_t>(sizeof(float));
    Vec<float> v = LoadStrided(src, ssrc);
    StoreStrided(Sqrt(v), dst, sdst);
}
```

- The checks take **byte** strides; the load and store operations take **element** strides.
- A stride must be a whole number of elements, and its absolute value at most `kMaxStride<TLane>`: gather and scatter indices are signed integers as wide as the lane, so `stride * (Lanes() - 1)` has to fit in one.
- `IsStorableStride` also rejects a zero stride, because scatter does not promise which lane is written last when they all land on the same element. Numpy may pass a zero stride for a single element; with at most one element the strides don't matter, so treat that case as contiguous instead.
- Strides may be negative. Highway leaves negative gather/scatter indices implementation-defined, so the strided operations move the base pointer to the lowest address touched and keep every index non-negative.
- Strided access needs 32- or 64-bit lanes.

## Integer Division Helpers

`intdiv.hpp` holds scalar helpers for dividing by a run-time invariant integer (Granlund and Montgomery, "Division by invariant integers using multiplication"). They compute a multiplier and shift counts once, before a SIMD loop divides with them:

- `np::intdiv::BitScanReverseNonzero64(a)`: index of the highest set bit, i.e. `floor(log2(a))`; `a` must not be 0
- `np::intdiv::DivHigh128(high, divisor)`: `(high * 2^64) / divisor`; requires `divisor > 1` and `high < divisor`. Uses Highway's `DivHigh64` where 128-bit division is available, and a portable fallback (Knuth's Algorithm D) elsewhere, such as on 32-bit targets

Both are only available when `NPY_HWY` is set.

## Writing Ufunc Loops

Most ufunc inner loops do the same work around their actual operation: pick a code path for contiguous or strided operands, unroll, handle the partial last vector, fall back when the memory overlaps, and clear FP status. The loop drivers in `numpy/_core/src/umath/simd_loops.hpp` do all of that once. A kernel only describes its operation, as a struct with a scalar and a vector form:

```cpp
#include "simd_loops.hpp"

struct Reciprocal : np::loops::UnaryOpBase {
    // the unused lanes of the last vector hold 1.0, so they raise no divide-by-zero
    static constexpr double kTailFill = 1.0;

    template <typename T>
    static T Scalar(T a) { return T(1) / a; }
#if NPY_HWY
    template <typename V>
    HWY_ATTR static V Vector(V a)
    {
        using T = hwy::HWY_NAMESPACE::TFromV<V>;
        return np::simd::Div(np::simd::Set(T(1)), a);
    }
#endif
};

NPY_NO_EXPORT void NPY_CPU_DISPATCH_CURFX(FLOAT_reciprocal)(
        char **args, npy_intp const *dimensions, npy_intp const *steps, void *)
{
    np::simd::UnaryLoop<Reciprocal, npy_float>(args, dimensions, steps);
}
```

`Vector` is only compiled when `NPY_HWY` is set; `Scalar` is used where SIMD is unavailable or the layout rules it out.

### Drivers

- `UnaryLoop<Op, T>`: `out[i] = Op(in[i])`, from `T` to `T`. `Vector` returns a vector.
- `UnaryToBoolLoop<Op, T>`: `out[i] = Op(in[i])`, from `T` to `npy_bool`. `Scalar` returns `bool` and `Vector` returns a mask; the driver packs `sizeof(T)` masks into each vector of bools with `PackMasksToBool`.

Both exist in `np::simd` (widest vectors) and `np::simd128` (128-bit vectors), like the wrapper. `T` may be any numpy scalar C type: the drivers map it to the fixed-width lane type of the same size and signedness with `np::loops::LaneOf<T>` (Highway has no lanes of `long` or `long long` as such), and `Scalar` and `Vector` are called with that type.

### Traits

An op derives from `np::loops::UnaryOpBase` and overrides any of these:

| Trait | Default | Meaning |
|---|---|---|
| `kSimd` | `true` | `false` always uses the scalar loop, e.g. on targets where the vector form is known not to work |
| `kTailFill` | `0.0` | Value for the unused lanes of the last vector; pick one for which the op raises no FP exception |
| `kClearFPStatus` | `false` | Clear the FP status flags after the loop; only applies to floating-point input types |
| `kUnroll` | `1` | Vectors per iteration when the output is contiguous: 1, 2 or 4. `UnaryToBoolLoop` ignores it |
| `kUnrollStridedOut` | `1` | Vectors per iteration when the output is strided: 1, 2 or 4 |
| `kStridedBoth` | `true` | Use the vector loop when both input and output are strided |
| `kScalarUnroll` | `1` | Elements per iteration of the scalar loop |
| `kFallbackUsesVector` | `false` | When the layout rules out the vector loop, compute each element with `Vector` on a one-lane load rather than with `Scalar`, so results and FP errors never depend on the layout |

A trait can depend on the target, as long as it stays a compile-time constant:

```cpp
struct Negative : np::loops::UnaryOpBase {
#ifdef NPY_HAVE_SSE2
    // x86 does better with the unrolled scalar loop when both sides are strided
    static constexpr bool kStridedBoth = false;
#endif
    // ...
};
```

### What the drivers handle

- **Layouts**: contiguous, strided, negative-stride and broadcast (zero-stride) inputs, and contiguous or strided outputs, each with its own compiled loop. Narrower than 32-bit lanes only vectorize when both sides are contiguous, since strided access needs 32- or 64-bit lanes.
- **The last vector**: loaded with `LoadNOr`/`LoadStridedNOr` and stored with `StoreN`/`StoreStridedN`, so nothing is read or written past the operands.
- **Overlap**: operands that overlap in memory (other than exactly in place) use the fallback loop, see `kFallbackUsesVector`.
- **Single elements**: numpy may pass zero strides for one element; the drivers treat that as contiguous.

`numpy/_core/tests/test_umath_layouts.py` runs every ufunc built on the drivers through these cases; add new ones to its `CASES` list.

### When not to use a driver

The drivers cover elementwise operations whose input and output have the same number of elements per lane. Anything else can still be written with the same wrapper helpers. For example, complex `absolute` (`loops_unary_complex.dispatch.cpp`) reads pairs of floats and writes one, so it has its own loop built from `LoadInterleaved2`, `LoadStridedInterleaved2` and `StoreStrided`.

## Extending

To add more operations from Highway:

1. Import them in the `simd.inc.hpp` file using the `using` directive if they don't require a tag:
   ```cpp
   // For operations that don't require a tag
   using hn::FunctionName;
   ```

2. Define wrapper functions for intrinsics that require a class tag:
   ```cpp
   // For operations that require a tag
   template <typename TLane>
   HWY_API ReturnType FunctionName(Args... args) {
       return hn::FunctionName(_Tag<TLane>(), args...);
   }
   ```

3. Add appropriate documentation and SFINAE constraints if needed


## Build Configuration

The SIMD wrapper automatically disables SIMD operations when optimizations are disabled:

- When `NPY_DISABLE_OPTIMIZATION` is defined, SIMD operations are disabled
- SIMD is enabled only when the Highway target is not scalar (`HWY_TARGET != HWY_SCALAR`)
  and not EMU128 (`HWY_TARGET != HWY_EMU128`)

## Design Notes

1. **Why avoid Highway scalar operations?**
   - NumPy already provides kernels for scalar operations
   - Compilers can better optimize standard library implementations
   - Not all Highway intrinsics are fully supported in scalar mode
   - For strict IEEE 754 floating-point compliance requirements, direct scalar
     implementations offer more predictable behavior than EMU128

2. **Legacy Universal Intrinsics**
   - The older universal intrinsics C interface (in `simd.h` and accessible via `NPY_SIMD` macros) is deprecated
   - All new SIMD code should use this Highway-based wrapper (accessible via `NPY_HWY` macros) 
   - The legacy code is maintained for compatibility but will eventually be removed
   
3. **Feature Detection Constants vs. Highway Constants**
   - NumPy-specific constants (`NPY_HWY_F16`, `NPY_HWY_F64`, `NPY_HWY_FMA`) provide additional safety beyond raw Highway constants
   - Highway constants (e.g., `HWY_HAVE_FLOAT16`) only check platform capabilities but don't consider NumPy's build configuration
   - Our constants combine both checks:
     ```cpp
     #define NPY_HWY_F16 (NPY_HWY && HWY_HAVE_FLOAT16)
     ```
   - This ensures SIMD features won't be used when:
     - Platform supports it but NumPy optimization is disabled via meson option:
       ```
       option('disable-optimization', type: 'boolean', value: false,
              description: 'Disable CPU optimized code (dispatch,simd,unroll...)')
       ```
     - Highway target is scalar (`HWY_TARGET == HWY_SCALAR`)
   - Using these constants ensures consistent behavior across different compilation settings
   - Without this additional layer, code might incorrectly try to use SIMD paths in scalar mode

4. **Namespace Design**
   - `np::simd`: Maximum width SIMD operations (scalable)
   - `np::simd128`: Fixed 128-bit SIMD operations
   - `hn`: Highway namespace alias (available within the SIMD namespaces)

5. **Why Namespaces and Why Not Just Use Highway Directly?**
   - Highway's design uses class tag types as template parameters (e.g., `Vec<ScalableTag<float>>`) when defining vector types
   - Many Highway functions require explicitly passing a tag instance as the first parameter
   - This class tag-based approach increases verbosity and complexity in user code
   - Our wrapper eliminates this by internally managing tags through namespaces, letting users directly use types e.g. `Vec<float>`
   - Simple example with raw Highway:
     ```cpp
     // Highway's approach
     float *data = /* ... */;
     
     namespace hn = hwy::HWY_NAMESPACE;
     using namespace hn;
     
     // Full-width operations
     ScalableTag<float> df;  // Create a tag instance
     Vec<decltype(df)> v = LoadU(df, data);  // LoadU requires a tag instance
     StoreU(v, df, data);  // StoreU requires a tag instance
     
     // 128-bit operations
     Full128<float> df128;  // Create a 128-bit tag instance
     Vec<decltype(df128)> v128 = LoadU(df128, data);  // LoadU requires a tag instance
     StoreU(v128, df128, data);  // StoreU requires a tag instance
     ```
  
   - Simple example with our wrapper:
     ```cpp
     // Our wrapper approach
     float *data = /* ... */;
     
     // Full-width operations
     using namespace np::simd;
     Vec<float> v = LoadU(data);  // Full-width vector load
     StoreU(v, data);
     
     // 128-bit operations
     using namespace np::simd128;
     Vec<float> v128 = LoadU(data);  // 128-bit vector load
     StoreU(v128, data);
     ```
   
   - The namespaced approach simplifies code, reduces errors, and provides a more intuitive interface
   - It preserves all Highway operations benefits while reducing cognitive overhead

6. **Why Namespaces Are Essential for This Design?**
   - Namespaces allow us to define different internal tag types (`hn::ScalableTag<TLane>` in `np::simd` vs `hn::Full128<TLane>` in `np::simd128`)
   - This provides a consistent type-based interface (`Vec<float>`) without requiring users to manually create tags
   - Enables using the same function names (like `LoadU`) with different implementations based on SIMD width
   - Without namespaces, we'd have to either reintroduce tags (defeating the purpose of the wrapper) or create different function names for each variant (e.g., `LoadU` vs `LoadU128`)

7. **Template Type Parameters**
   - `TLane`: The scalar type for each vector lane (e.g., uint8_t, float, double)


## Requirements

- C++17 or later
- Google Highway library

## License

Same as NumPy's license
