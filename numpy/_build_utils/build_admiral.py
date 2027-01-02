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


def cgroup_memory_limit():
    # The lowest memory limit on the cgroup path of this process (v2 or v1).
    # A container sees its own cgroup at the mount root.
    try:
        with open('/proc/self/cgroup') as f:
            entries = [line.rstrip('\n').split(':', 2) for line in f]
    except OSError:
        return None
    limits = []
    for _, controllers, path in entries:
        if controllers == '':
            root, name = '/sys/fs/cgroup', 'memory.max'
        elif 'memory' in controllers.split(','):
            root, name = '/sys/fs/cgroup/memory', 'memory.limit_in_bytes'
        else:
            continue
        while True:
            try:
                with open(os.path.join(root + path, name)) as f:
                    value = f.read().strip()
                if value.isdigit():
                    limits.append(int(value))
            except OSError:
                pass
            if path == '/':
                break
            path = os.path.dirname(path)
    return min(limits, default=None)


def build_jobs():
    # One compile job for each 2 GiB of memory, which holds the largest
    # Admiral TU. The ninja default (CPUs + 2) runs out of memory in a small
    # container.
    cpus = (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
            else os.cpu_count() or 1)
    memory = cgroup_memory_limit()
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    available = int(line.split()[1]) * 1024
                    memory = min(memory or available, available)
    except OSError:
        pass
    if memory is None:
        return cpus
    return max(1, min(cpus, memory // (2 << 30)))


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
    subprocess.run(['cmake', '--build', args.build_dir, '--target', 'admiral_static',
                    '--parallel', str(build_jobs())], check=True)
    # The archive is libadmiral.a, or admiral_static.lib where the import library of
    # the shared Admiral takes admiral.lib (the MSVC ABI).
    built = [p for p in (os.path.join(args.build_dir, 'src', name)
                         for name in ('libadmiral.a', 'admiral_static.lib'))
             if os.path.exists(p)]
    if len(built) != 1:
        raise RuntimeError(f'expected one Admiral archive, found {built}')
    shutil.copyfile(built[0], args.output)


if __name__ == "__main__":
    main()
