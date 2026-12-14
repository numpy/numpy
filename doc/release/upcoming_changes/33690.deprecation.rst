``float()`` and ``int()`` of complex scalars are deprecated
-----------------------------------------------------------
Calling ``float()`` or ``int()`` on a NumPy complex scalar (`numpy.complex64`,
`numpy.complex128`, `numpy.clongdouble`) used to discard the imaginary part and
only emit a `~numpy.exceptions.ComplexWarning`. This now also gives a
``DeprecationWarning``, and will raise a ``TypeError`` in the future, matching
Python's built-in `complex` (which `numpy.complex128` subclasses).
Use ``float(x.real)`` or ``int(x.real)`` if discarding the imaginary part is
intended. Casting arrays, e.g., with ``arr.astype(np.float64)``, is not
affected.
