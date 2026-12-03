#!/usr/bin/env python3
"""
Check the rules by which np.unique chooses between hashing and sorting.

For arrays of several sizes, types and numbers of distinct values this times
the hash kernel of np.unique with giving up turned off, the sort that
np.unique falls back to, and np.unique itself, and reports what np.unique
loses to the faster of the first two. The values are drawn uniformly from a
wide range, so that the lookup tables and the pass for few values do not
apply. The tuning values are at the top of
``numpy/_core/src/multiarray/unique.cpp``.

    python tools/unique_tuning.py                  # values and counts
    python tools/unique_tuning.py --results inverse index --sizes 1e6

Run it on an idle machine. To see the rules of another np.sort kernel on the
same CPU, disable features, for example ``NPY_DISABLE_CPU_FEATURES=X86_V4``.
"""
import argparse
import time

import numpy as np
from numpy._core._multiarray_umath import _unique_hash

RESULTS = {
    "values": {},
    "counts": {"return_counts": True},
    "inverse": {"return_inverse": True},
    "index": {"return_index": True},
}
FRACTIONS = (64, 32, 16, 8, 4, 3, 2, 1)


def best(function, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times) * 1e3


def by_sorting(a, return_index=False, return_inverse=False,
               return_counts=False):
    # what np.unique does once the kernel has returned NotImplemented
    if return_index or return_inverse:
        perm = a.argsort(kind="mergesort" if return_index else "quicksort")
        aux = a[perm]
    else:
        aux = np.sort(a)
    mask = np.empty(aux.shape, dtype=np.bool)
    mask[:1] = True
    mask[1:] = aux[1:] != aux[:-1]
    ret = (aux[mask],)
    if return_index:
        ret += (perm[mask],)
    if return_inverse:
        inverse = np.empty(mask.shape, dtype=np.intp)
        inverse[perm] = np.cumsum(mask) - 1
        ret += (inverse,)
    if return_counts:
        ret += (np.diff(np.concatenate(np.nonzero(mask) + ([mask.size],))),)
    return ret


def make(rng, dtype, size, fraction):
    pool = size // fraction
    if dtype.kind == "f":
        values = rng.normal(size=pool).astype(dtype)
    else:
        values = rng.integers(0, np.iinfo(dtype).max // 2, pool).astype(dtype)
    return values if fraction == 1 else values[rng.integers(0, pool, size)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sizes", nargs="+", type=float,
                        default=[1e5, 1e6, 1e7])
    parser.add_argument("--dtypes", nargs="+",
                        default=["int32", "int64", "float32", "float64"])
    parser.add_argument("--results", nargs="+", choices=list(RESULTS),
                        default=["values", "counts"])
    args = parser.parse_args()

    np.show_runtime()
    rng = np.random.default_rng(0)
    worst = {}
    print(f"\n{'results':8} {'dtype':8} {'size':>10} {'distinct':>10} "
          f"{'hash ms':>9} {'sort ms':>9} {'unique ms':>9}  {'route':5} "
          f"{'lost':>6}")
    for result in args.results:
        flags = RESULTS[result]
        for size in map(int, args.sizes):
            repeats = 5 if size <= 10**6 else 3
            for dtype in map(np.dtype, args.dtypes):
                for fraction in FRACTIONS:
                    a = make(rng, dtype, size, fraction)
                    kept = _unique_hash(a, sorted=True, give_up=True, **flags)
                    route = "sort" if kept is NotImplemented else "hash"
                    hashed = best(lambda: _unique_hash(
                        a, sorted=True, give_up=False, **flags), repeats)
                    sorted_ = best(lambda: by_sorting(a, **flags), repeats)
                    unique = best(lambda: np.unique(a, **flags), repeats)
                    lost = unique / min(hashed, sorted_)
                    distinct = np.unique(a).size
                    key = (result, str(dtype))
                    worst[key] = max(worst.get(key, 0), lost)
                    print(f"{result:8} {dtype!s:8} {size:>10,} {distinct:>10,} "
                          f"{hashed:9.3g} {sorted_:9.3g} {unique:9.3g}  "
                          f"{route:5} {lost:5.2f}x", flush=True)
    print("\nlargest loss to the faster of hashing and sorting:")
    for (result, dtype), lost in worst.items():
        print(f"    {result:8} {dtype:8} {lost:5.2f}x")


if __name__ == "__main__":
    main()
