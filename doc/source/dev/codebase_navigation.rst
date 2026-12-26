.. _codebase-navigation:

Finding your way around the NumPy codebase
==========================================

When you want to understand how a NumPy function works, start with the public
API and follow the implementation inward. Many functions are exposed through
Python modules but implemented in C or C++, so searching for the public name
alone may not show the full call path.

Useful tools for exploring the source include:

* ``git grep`` to search tracked files without including build output. For
  example, ``git grep -n 'array_matrixproduct'`` finds the implementation and
  its call sites.
* The GitHub source links in the API reference, which can take you from a
  Python object to its source file when the object has a resolvable definition.
* The generated API and build files when a symbol is registered or generated
  rather than defined in a single source file.

Following :func:`numpy.dot`
---------------------------

The ``numpy.dot`` API reference describes the behavior for scalars, vectors,
matrices, and higher-dimensional arrays. To follow its implementation in the
repository:

#. Search for ``array_matrixproduct``. The function is registered as ``dot``
   in `multiarraymodule.c
   <https://github.com/numpy/numpy/blob/main/numpy/_core/src/multiarray/multiarraymodule.c>`_
   and parses the public arguments before calling ``PyArray_MatrixProduct_int``.
#. Read ``PyArray_MatrixProduct_int`` in the same file. It checks and
   normalizes the inputs, handles scalar inputs, and chooses how to compute the
   product. For eligible two-dimensional floating-point inputs, it can call
   ``cblas_matrixproduct`` from `cblasfuncs.c
   <https://github.com/numpy/numpy/blob/main/numpy/_core/src/common/cblasfuncs.c>`_
   when NumPy was built with CBLAS.
#. For other inputs, continue through ``PyArray_MatrixProduct_int`` to see how
   dimensions and dtype-specific dot functions are handled. The dtype loops
   are generated from `arraytypes.c.src
   <https://github.com/numpy/numpy/blob/main/numpy/_core/src/multiarray/arraytypes.c.src>`_.

This is one example of a common exploration pattern: find the public entry
point, follow the calls into the implementation, and then look for generated
or dtype-specific code when the behavior branches by input type. The API
reference remains the source of user-facing behavior; implementation details
can change between releases.

For more background on the project layout and development workflow, see the
:ref:`development process summary <development-process-summary>` and the
:ref:`NumPy C style guide <NEP45>`.
