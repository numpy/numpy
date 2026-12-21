*********************************
How does the CPU dispatcher work?
*********************************

NumPy's dispatcher is based on multi-source compiling: a dispatch-able source is
compiled several times, each time with different compiler flags and different
**C** definitions that select a code path. The resulting objects are linked into
the same library, and at runtime the dispatcher calls the one built for the best
CPU features the machine supports, falling back to the baseline build.

The mechanism is implemented by the CPU dispatcher Meson script,
``meson_cpu/meson.build``, together with the ``features`` Meson module that
provides ``mod_features.multi_targets()``. It works with every supported compiler
and needs no compiler-specific extension, but it adds a few steps to a normal
compile:

1- Configuration
~~~~~~~~~~~~~~~~

The optimization sets are chosen with Meson build options, which replace the
``--cpu-baseline``/``--cpu-dispatch`` arguments of the retired
``numpy.distutils`` build:

.. code:: bash

   # build for the local machine, dispatching to everything the compiler supports
   python -m build --wheel \
       -Csetup-args=-Dcpu-baseline="native" \
       -Csetup-args=-Dcpu-dispatch="max"

-  ``cpu-baseline``: the minimal set of CPU features every user of the build is
   assumed to have.

-  ``cpu-dispatch``: the additional set of CPU features to compile and dispatch
   to at runtime.

-  ``cpu-baseline-detect``: derive the baseline from a global architecture flag
   (``-march``, ``-mcpu``, ``-xhost``) already present in the compiler
   arguments.

-  ``disable-optimization``: compile every source once, with no dispatch at all.

:ref:`cpu-build-options` documents the accepted names, the per-architecture
groups and the special options such as ``native``, ``min``, ``max`` and the
``-<feature>`` subtraction form.

2- Discovering the environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``meson_cpu/meson.build`` reads the two options, folds in any detected
architecture flag, and loads the feature groups for the target architecture from
``meson_cpu/<arch>/meson.build`` (``x86``, ``arm``, ``ppc64``, ``s390x``,
``riscv64``, ``loongarch64``). Each group declares its compiler flags, the
features it implies, and the CPU feature NumPy probes for at runtime.

On ``x86`` the groups are ``X86_V2``, ``X86_V3``, ``X86_V4``, ``AVX512_ICL`` and
``AVX512_SPR``. The older feature names are aliases onto them — ``SSE`` through
``SSE42`` and ``FMA4`` belong to ``X86_V2``; ``FMA3``, ``AVX``, ``F16C``,
``AVX512F`` and ``AVX512CD`` to ``X86_V3``; ``AVX512_SKX``, ``AVX512_CLX`` and
``AVX512_CNL`` to ``X86_V4`` — so ``-Dcpu-baseline=X86_V3`` and
``-Dcpu-baseline=FMA3`` describe the same requirement.

3- Validating the requested features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every requested feature is tested against the compiler — flags first, then a
small ``compiles()`` check — and features the compiler cannot support are dropped
from the set, with the reason logged. Only validated features reach the next
step, so a build never contains a code path the compiler silently ignored.

Disabling optimization takes a separate route: ``meson_cpu`` adds
``-DNPY_DISABLE_OPTIMIZATION`` to every compilation, sets the baseline and the
dispatch set to ``none``, and each dispatch-able source is compiled once, as an
ordinary source.

4- Generating the main configuration header
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``npy_cpu_dispatch_config.h`` is generated from ``meson_cpu/main_config.h.in``
and included by ``numpy/_core/src/common/npy_cpu_dispatch.h``. It contains:

-  ``NPY_WITH_CPU_BASELINE`` and ``NPY_WITH_CPU_DISPATCH``: the enabled feature
   names as single space-separated strings, and their ``_N`` counts.

-  ``NPY_WITH_CPU_BASELINE_CALL`` and ``NPY_WITH_CPU_DISPATCH_CALL``:
   preprocessor callbacks invoked once per enabled feature, used for reporting.

-  The runtime dispatching macros ``NPY_CPU_DISPATCH_DECLARE``,
   ``NPY_CPU_DISPATCH_DECLARE_XB``, ``NPY_CPU_DISPATCH_CALL``,
   ``NPY_CPU_DISPATCH_CALL_XB``, ``NPY_CPU_DISPATCH_CURFX`` and
   ``NPY_CPU_DISPATCH_INFO``.

The macros in the last group are placeholders in this header. They are completed
by the per-source configuration header described in step 6, which is why any
source using them includes that header first.

The same header backs the module attributes
``numpy._core._multiarray_umath.__cpu_baseline__`` and ``__cpu_dispatch__``,
which report the enabled sets without compiling anything extra.

.. _dispatchable-sources:

5- Dispatch-able sources
~~~~~~~~~~~~~~~~~~~~~~~~

Dispatch-able sources are **C** or **C++** sources that can be compiled multiple
times. They are recognised by name:

-  ``*.dispatch.c`` for C, and ``*.dispatch.c.src`` when the source is also fed
   through NumPy's source templates.

-  ``*.dispatch.cpp`` for C++ — the sort kernels under
   ``numpy/_core/src/npysort`` are registered this way.

A dispatch-able source declares nothing about its targets. That is a property of
how the source is registered in Meson, using the ``dispatch`` argument of
``mod_features.multi_targets()``:

.. code:: meson

    mtargets = mod_features.multi_targets(
      'argfunc.dispatch.h',                      # generated config header (step 6)
      multiarray_gen_headers + gen_mtargets[1],  # sources to compile
      dispatch: [
        X86_V4, X86_V3, X86_V2,
        VSX2,
        ASIMD, NEON,
        VXE, VX
      ],
      baseline: CPU_BASELINE,
      prefix: 'NPY_',
      dependencies: [py_dep, np_core_dep],
      c_args: c_args_common + max_opt,
      cpp_args: cpp_args_common + max_opt,
      include_directories: [...]
    )

Each entry of ``dispatch:`` is a feature group object, so the same call plugs in
the groups that exist for the current architecture and ignores the rest.

For every target, the source is compiled once more with that target's flags, with
``NPY_HAVE_<FEATURE>`` defined for each feature the group implies, and with
``NPY_MTARGETS_CURRENT`` set to the target name. The baseline build is one
additional compilation with neither. A source with three dispatch targets
therefore produces four objects, and each one exports the same function under a
different symbol:

.. code:: c

   // arithmetic.dispatch.c
   void NPY_CPU_DISPATCH_CURFX(add)(const int *src0, const int *src1, int *dst)
   {
   #ifdef NPY_HAVE_AVX512F
       // AVX512 build
   #elif defined(NPY_HAVE_AVX2)
       // AVX2 build
   #elif defined(NPY_HAVE_SSE3)
       // SSE3 build
   #else
       // fallback build
   #endif
   }

``NPY_CPU_DISPATCH_CURFX(NAME)`` appends ``_<target>`` while a dispatch target is
being compiled and expands to plain ``NAME`` for the baseline build, so one body
produces ``add_AVX512_SKX``, ``add_AVX2``, ``add_SSE3`` and ``add`` without manual
name juggling.

6- The generated per-source configuration header
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``mod_features.multi_targets()`` also writes the header named by its first
argument — ``argfunc.dispatch.h`` above — somewhere reachable from every source
in the tree. That header supplies the two placeholders left open by the main
configuration header:

-  ``NPY_MTARGETS_CONF_DISPATCH(TEST_FEATURE_CB, CB, ...)``: one expansion per
   dispatch target, in ``dispatch:`` order, passing the runtime feature checks
   and the target name to the callback.

-  ``NPY_MTARGETS_CONF_BASELINE(CB, ...)``: the baseline expansion, when the
   source was registered with a baseline.

Which is why the dispatching macros need that header in scope: it is what turns
``dispatch:`` into executable code.

7- Runtime dispatching
~~~~~~~~~~~~~~~~~~~~~~

A source that wants the best available variant includes the generated header and
lets the macros emit both the declarations and the checks:

.. code:: c

   #include "arithmetic.dispatch.h"

   NPY_CPU_DISPATCH_DECLARE(void add, (const int *src0, const int *src1, int *dst))

   void dispatch_add(const int *src0, const int *src1, int *dst)
   {
       NPY_CPU_DISPATCH_CALL(add, (src0, src1, dst));
   }

``NPY_CPU_DISPATCH_DECLARE`` declares every variant with the same suffix rule as
the definitions, so the prototypes cannot drift from the objects that are linked
in. ``NPY_CPU_DISPATCH_CALL`` expands to a chain of ``NPY_CPU_HAVE`` tests, in
``dispatch:`` order, ending at the baseline call — so the first target the
running machine supports wins:

.. code:: c

   // unwrapped, for a build whose dispatch list was [AVX512_SKX, AVX2]
   NPY_CPU_HAVE(AVX512_SKX) ? add_AVX512_SKX(src0, src1, dst) :
       (NPY_CPU_HAVE(AVX2) ? add_AVX2(src0, src1, dst) :
           add(src0, src1, dst));

``NPY_CPU_HAVE`` comes from ``numpy/_core/src/common/npy_cpu_features.h``, which
probes the CPU once at import and caches the result.
``NPY_CPU_DISPATCH_CALL_XB`` and ``NPY_CPU_DISPATCH_DECLARE_XB`` are the same
macros without the baseline fallback, for sources compiled only for dispatch
targets.

Because the baseline build is always linked in, a build stays usable on any CPU
that satisfies ``cpu-baseline``. If the machine does not even meet the baseline,
importing NumPy raises a ``RuntimeError`` naming the missing features instead of
executing an illegal instruction. The environment variables
``NPY_ENABLE_CPU_FEATURES`` and ``NPY_DISABLE_CPU_FEATURES`` restrict the
dispatched set at runtime without rebuilding.

8- Seeing what a build actually dispatched
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``NPY_CPU_DISPATCH_TRACE`` records, per function and signature, the target chosen
at runtime and the targets that were available:

.. code:: c

   #include "arithmetic.dispatch.h"
   NPY_CPU_DISPATCH_CALL(result = add, (src0, src1, dst));
   NPY_CPU_DISPATCH_TRACE("add", "iii");

Python can then read the trace back, and report the enabled sets directly:

.. code:: python

   import numpy as np

   np.lib.introspect.opt_func_info(func_name="add")
   np._core._multiarray_umath.__cpu_baseline__
   np._core._multiarray_umath.__cpu_dispatch__
