largefile_define = []
if host_machine.system() == 'aix' or host_machine.system() == 'AIX'
  largefile_define += '-D_LARGE_FILES'
endif

foreach dep : ['admiral', 'xsimd', 'poet', 'snmalloc']
  if not fs.exists(dep / 'LICENSE')
    error(f'Missing the `@dep@` git submodule! Run `git submodule update --init` to fix this.')
  endif
endforeach

# Admiral builds with its own CMake (`_build_utils/build_admiral.py`), offline:
# its dependencies come from the git submodules above (CPM_*_SOURCE), and a
# missing one is an error because FETCHCONTENT_FULLY_DISCONNECTED forbids a
# download. It builds PIC, so the static archive links straight into the
# extension.
# Dispatch builds the faster tiers next to the floor and picks one at run time:
# Linux x86-64 (sse2, v3, v4) and Linux aarch64 (NEON, SVE). Every other target
# builds the floor only: off Linux the tier rename needs an objcopy that macOS
# does not ship, and a cross build takes the floor because Admiral's CMake sees
# the build machine.
admiral_floors = {'x86_64': 'x86-64', 'aarch64': 'armv8-a'}
admiral_arch = admiral_floors.get(host_machine.cpu_family(), 'none')
if meson.is_cross_build() or host_machine.system() != 'linux'
  admiral_arch = 'none'
endif
admiral_dispatch = admiral_arch == 'none' ? 'OFF' : 'ON'
if admiral_dispatch == 'ON' and (
    not find_program('llvm-nm', 'nm', required: false).found() or
    not find_program('llvm-objcopy', 'objcopy', required: false).found())
  error('Admiral dispatch needs nm and objcopy (llvm or GNU binutils)')
endif

admiral_lib = custom_target('libadmiral_static',
  output: cpp.get_argument_syntax() == 'msvc' ? 'admiral.lib' : 'libadmiral.a',
  console: true,
  command: [
    py, files('../_build_utils/build_admiral.py'),
    '--fft-dir', meson.current_source_dir(),
    '--build-dir', meson.current_build_dir() / 'admiral',
    '--output', '@OUTPUT@',
    '--dispatch', admiral_dispatch, '--arch', admiral_arch,
    '--cc', cc.cmd_array(), '--cxx', cpp.cmd_array(),
  ],
)

# Admiral compiles with default visibility (its own shared library exports through a version
# script). Linked into this module, every Admiral symbol is exported and each internal call
# goes through the PLT. --exclude-libs hides the archive's symbols: calls bind directly.
# ADM_STATIC_DEFINE: the archive is static, so on Windows the headers must not
# declare the API dllimport. The archive goes in link_args, not link_with: Meson
# gives a link_with custom target an $ORIGIN rpath, and meson-python removes it
# with patchelf, which an iOS build host does not have.
py.extension_module('_admiral_umath',
  ['_admiral_umath.cpp'],
  c_args: largefile_define,
  cpp_args: ['-DADM_STATIC_DEFINE'],
  include_directories: 'admiral/include',
  dependencies: [np_core_dep, dependency('threads')],
  link_args: [admiral_lib.full_path()] +
    cpp.get_supported_link_arguments('-Wl,--exclude-libs,ALL'),
  link_depends: admiral_lib,
  install: true,
  subdir: 'numpy/fft',
  limited_api: py_limited_api,
)

py.install_sources(
  [
    '__init__.py',
    '__init__.pyi',
    '_pocketfft.py',
    '_pocketfft.pyi',
    '_helper.py',
    '_helper.pyi',
  ],
  subdir: 'numpy/fft'
)

py.install_sources(
  [
    'tests/__init__.py',
    'tests/test_helper.py',
    'tests/test_pocketfft.py',
  ],
  subdir: 'numpy/fft/tests',
  install_tag: 'tests'
)
