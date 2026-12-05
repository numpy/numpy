#!/usr/bin/env python3
"""
Build the Admiral FFT engine with CMake and copy the static library.

Run by `numpy/fft/meson.build`. Admiral's dependencies come from the git
submodules in `numpy/fft`, so the build never downloads anything.
"""
import argparse
import os
import shutil
import subprocess


def compiler_args(lang, command):
    # `command` is meson's `cmd_array()`: a compiler, with a launcher before it.
    args = [f'-DCMAKE_{lang}_COMPILER={command[-1]}']
    if len(command) > 1:
        args.append(f'-DCMAKE_{lang}_COMPILER_LAUNCHER={";".join(command[:-1])}')
    return args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fft-dir', required=True)
    parser.add_argument('--build-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--dispatch', choices=['ON', 'OFF'], required=True)
    parser.add_argument('--arch', required=True)
    parser.add_argument('--cc', nargs='+', required=True)
    parser.add_argument('--cxx', nargs='+', required=True)
    args = parser.parse_args()

    deps = ['xsimd', 'poet', 'snmalloc']
    configure = [
        'cmake', '-S', os.path.join(args.fft_dir, 'admiral'), '-B', args.build_dir,
        '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DADM_CXX_STANDARD=17',
        f'-DADM_DISPATCH={args.dispatch}', f'-DADM_TARGET_ARCH={args.arch}',
        '-DADM_BUILD_TESTS=OFF', '-DADM_BUILD_BENCHMARKS=OFF',
        '-DADM_BUILD_EXAMPLES=OFF', '-DADM_ENABLE_WARNINGS_AS_ERRORS=OFF',
        '-DFETCHCONTENT_FULLY_DISCONNECTED=ON',
        *compiler_args('C', args.cc), *compiler_args('CXX', args.cxx),
        *(f'-DCPM_{d}_SOURCE={os.path.join(args.fft_dir, d)}' for d in deps),
    ]
    subprocess.run(configure, check=True)
    subprocess.run(['cmake', '--build', args.build_dir, '--target', 'admiral_static'],
                   check=True)
    shutil.copyfile(os.path.join(args.build_dir, 'src', 'libadmiral.a'), args.output)


if __name__ == "__main__":
    main()
