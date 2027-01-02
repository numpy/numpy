#!/usr/bin/env python3
import argparse
import os
import sys


class MismatchCAPIError(ValueError):
    pass


def check_api_version(apiversion):
    """Verify the current and immediately preceding C-API hashes."""
    sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
    try:
        genapi = __import__('genapi')
        numpy_api = __import__('numpy_api')
        recorded = genapi.get_versions_hash()
    finally:
        del sys.path[0]

    prev = max((v for v in recorded if v < apiversion), default=None)
    if prev is not None:
        prev_hash = genapi.fullapi_hash(numpy_api.full_api, max_version=prev)
        if prev_hash != recorded[prev]:
            raise MismatchCAPIError(
                f"C-API / ABI mismatch for previous version 0x{prev:08x}: "
                f"recorded {recorded[prev]}, got {prev_hash}.\n"
                "An existing /*NUMPY_API*/ / /*UFUNC_API*/ signature or slot "
                "changed (likely an ABI break!), or a new entry in "
                "numpy_api.py is missing `MinVersion(...)`.\n"
                "If intentional (e.g. ABI-compatible `const` tweak or "
                "C_ABI_VERSION bump), comment out the superseded line in "
                "numpy/_core/code_generators/cversions.txt with a note and "
                "add the updated hash."
            )

    curapi_hash = genapi.fullapi_hash(numpy_api.full_api)
    if apiversion not in recorded or curapi_hash != recorded[apiversion]:
        recorded_hash = recorded.get(apiversion, "<missing>")
        raise MismatchCAPIError(
            f"API mismatch for C API version 0x{apiversion:08x}: "
            f"recorded {recorded_hash}, got {curapi_hash}. "
            "Update C_API_VERSION in numpy/_core/meson.build, "
            "NPY_x_y_API_VERSION in numpy/_core/include/numpy/numpyconfig.h, "
            "and numpy/_core/code_generators/cversions.txt "
            "(run `python numpy/_core/cversions.py`)."
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--api-version",
        type=str,
        help="C API version to verify (as a hex string)"
    )
    args = parser.parse_args()

    check_api_version(int(args.api_version, base=16))


if __name__ == "__main__":
    main()
