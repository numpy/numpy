"""
Various richly-typed exceptions, that also help us deal with string formatting
in python where it's easier.

By putting the formatting in `__str__`, we also avoid paying the cost for
users who silence the exceptions.
"""


def _display_as_base(cls):
    """
    A decorator that makes an exception class look like its base.

    We use this to hide subclasses that are implementation details - the user
    should catch the base type, which is what the traceback will show them.

    Classes decorated with this decorator are subject to removal without a
    deprecation warning.
    """
    assert issubclass(cls, Exception)
    cls.__name__ = cls.__base__.__name__
    return cls


class UFuncTypeError(TypeError):
    """ Base class for all ufunc exceptions """
    def __init__(self, ufunc):
        self.ufunc = ufunc


def _default_instance(dt):
    """
    Return the dtype for a DType class or a scalar type, which reads better
    in a message, e.g. ``dtype('float64')`` for ``numpy.dtypes.Float64DType``
    and for ``np.float64``.  Do the same for the items of a tuple.  Return
    anything else unchanged.
    """
    from numpy._core._multiarray_umath import dtype

    if isinstance(dt, tuple):
        return tuple(map(_default_instance, dt))
    if isinstance(dt, type):
        # a DType with parameters may need them, e.g. the length of a str
        defaults = ((dt, lambda: dtype(dt.type)) if issubclass(dt, dtype)
                    else (lambda: dtype(dt),))
        for default in defaults:
            try:
                return default()
            except Exception:
                pass
    return dt


def _call_signature(ufunc):
    """
    Return the public call name (if any) and its input parameter names.
    For a ufunc wrapped by an np.strings function, use the wrapper names.
    """
    import inspect

    import numpy as np
    from numpy._core import strings, umath

    # TODO: write the call as the caller did, with an operator such as `*`
    # and without the parameters that a wrapper left at their defaults.
    name = ufunc.__name__
    module = getattr(ufunc, "__module__", None)
    func = ufunc
    if module is not None:
        if module.partition(".")[0] == "numpy":
            module = "np" + module[len("numpy"):]
        name = f"{module}.{name}"
    elif ufunc in strings.WRAPPED_UFUNCS:
        name = strings.WRAPPED_UFUNCS[ufunc]
        func = getattr(strings, name)
        name = f"np.strings.{name}"
    elif getattr(umath, name, None) is ufunc:
        # e.g. `clip`, which `np.clip` wraps; otherwise the ufunc is private
        name = f"np.{name}" if hasattr(np, name) else None
    elif not name.isidentifier() or name.startswith("_"):
        # e.g. the name of a `np.frompyfunc` ufunc may not be usable in code
        name = None
    return name, list(inspect.signature(func).parameters)[:ufunc.nin]


# Not a dataclass, because `import dataclasses` would slow down `import numpy`.
class _NoLoopHintInput:
    """
    An input of the failed call: its parameter name and the dtype of the
    array, or the type of a Python scalar.
    """
    def __init__(self, name, dtype):
        from numpy._core import _multiarray_umath as multiarray

        self.name = name
        self.dtype = dtype
        self.is_array = isinstance(dtype, multiarray.dtype)
        self.kind = multiarray.dtype(dtype).kind


def _names(inputs):
    return " and ".join(x.name for x in inputs)


class _NoLoopMessage:
    """
    The message of a `_UFuncCallError`, built from the arguments that C
    passes to `_UFuncCallError._set_call_args`: the dtype of each input
    array, the type of each Python scalar input, and some call arguments.
    The values of the inputs are not available.

    For ``np.array(["1.5", "2.5"]) * 2.5`` the message is as follows, with
    the first line wrapped and the method that writes each part on the left:

        message             ufunc 'multiply' did not contain a loop matching
                            the arguments provided to np.multiply(x1, x2):
        listing                 x1: dtype('<U3')
                                x2: Python float
        parse_strings_hint  If the strings represent real numbers, convert
                            x1 to float64.

    `hint` looks for inputs to convert to the dtype of another input, and
    if it finds none, to str or bytes.  A conversion counts if
    ``ufunc.resolve_dtypes`` finds a loop for the converted dtypes, with the
    ``dtype`` of the call.  `format_casts` writes the hint, which can offer
    a str and a bytes conversion as alternatives.  If no conversion counts,
    `parse_strings_hint` suggests parsing the strings.

    There is no hint if ``has_other_args`` is true.  C passes that for
    methods other than a call and ``outer``, and for calls with arguments
    other than ``dtype``, such as ``signature``, ``out`` or ``where``,
    because a conversion is not checked against those arguments.
    """
    def __init__(self, ufunc, method, dtype, signature, out_dtype,
                 has_other_args, *input_dtypes):
        self.ufunc = ufunc
        self.has_other_args = has_other_args
        self.call, names = _call_signature(ufunc)
        if method in ("reduce", "accumulate", "reduceat"):
            names = ["array"]
        elif method == "at":
            names = ["a", "b"]
        # the parameters in the first line, if they are not the input names
        params = {"at": ["a", "indices", "b"][:ufunc.nin + 1],
                  "reduceat": ["array", "indices"],
                  "resolve_dtypes": ["dtypes"]}.get(method, names)
        if method != "__call__" and self.call is not None:
            self.call += f".{method}"
        self.inputs = [_NoLoopHintInput(name, dt)
                       for name, dt in zip(names, input_dtypes, strict=False)
                       if dt is not None]
        self.arrays = [x for x in self.inputs if x.is_array]
        self.strings = [x for x in self.arrays if x.kind in "SUT"]
        # the arguments of the call that restrict the loops
        self.kwarg = {name: value for name, value in [
            ("out", out_dtype), ("signature", signature), ("dtype", dtype)]
            if value is not None}
        self.params = ", ".join([*params, *(f"{k}={k}" for k in self.kwarg)])

    def message(self):
        hint = None
        if not self.has_other_args:
            try:
                hint = self.hint()
            except Exception:
                # an error while looking for a hint must not hide this one
                pass
        header = (f"ufunc {self.ufunc.__name__!r} did not contain a loop "
                  "matching the arguments")
        # the names are needed for the lines below, also without a public name
        header += (f" ({self.params})" if self.call is None
                   else f" provided to {self.call}({self.params})")
        listing = self.listing(header)
        return f"{listing}\n{hint}" if hint else listing

    def listing(self, header):
        lines = [f"    {x.name}: {x.dtype!r}" if x.is_array
                 else f"    {x.name}: Python {x.dtype.__name__}"
                 for x in self.inputs]
        lines += [f"    {name}: {_default_instance(value)!r}"
                  for name, value in self.kwarg.items()]
        return "\n".join([header + ":", *lines]) if lines else header

    def resolve_dtypes(self, dtypes):
        nin, nout = self.ufunc.nin, self.ufunc.nout
        # `ufunc.resolve_dtypes` takes `dtype` as the equivalent signature
        signature = (None,) * nin + (self.kwarg.get("dtype"),) * nout
        try:
            return self.ufunc.resolve_dtypes(
                tuple(dtypes) + (None,) * nout, signature=signature)
        except (TypeError, ValueError):
            # no loop, or its resolver rejects the dtypes
            return None

    def resolve_if_converted(self, inputs, target):
        return self.resolve_dtypes(
            [target if x in inputs else x.dtype for x in self.inputs])

    def is_safe_to_suggest(self, x, target):
        from numpy._core._multiarray_umath import can_cast

        if x.kind == "O":
            # Whether the cast loses information depends on the values.  For
            # a cast to strings the hint says so, because `astype` turns any
            # object into text without an error, e.g. None into 'None'.
            return True
        if target.kind == "S" and x.kind in "UT":
            # the hint says to use `np.strings.encode`, which cannot keep
            # missing values
            return not hasattr(x.dtype, "na_object")
        if target.kind in "UT" and x.kind == "S":
            return True
        return can_cast(x.dtype, target, "safe")

    def hint(self):
        from numpy._core._multiarray_umath import dtype

        given = [x.dtype for x in self.arrays if x.kind != "O"]
        for targets in (given, (dtype(str), dtype(bytes))):
            loops, casts = [], []
            for target in targets:
                inputs = [x for x in self.arrays if type(x.dtype) is not type(target)]
                if target.kind in "SUT":
                    # Leave numbers, e.g. an index, as they are.  Converting
                    # them to strings is safe, but gives different results
                    # without an error, e.g. '10' < '9'.
                    inputs = [x for x in inputs if x.kind in "SUTO"]
                if not inputs or not all(
                        self.is_safe_to_suggest(x, target) for x in inputs):
                    continue
                resolved = self.resolve_if_converted(inputs, target)
                if resolved is not None and resolved not in loops:
                    loops.append(resolved)
                    casts.append((inputs, target))
            if casts:
                return self.format_casts(casts)
        # TODO: hint for floats passed to a ufunc that only has integer loops,
        # e.g. `bitwise_and` or `left_shift`.
        return self.parse_strings_hint()

    def format_casts(self, casts):
        # Each cast selects a different loop.  The hint can only leave the
        # choice to the caller between a text loop and a bytes loop.
        casts.sort(key=lambda cast: cast[1].kind == "S")
        if [target.kind == "S" for _, target in casts] not in (
                [False], [True], [False, True]):
            return None
        recode, from_objects, other = [], [], []
        for inputs, target in casts:
            names = _names(inputs)
            # Using the length of a fixed-width string operand could truncate values.
            name = {"S": "bytes", "U": "str"}.get(target.kind, str(target))
            if target.kind in "UT" and all(x.kind == "S" for x in inputs):
                recode.append(f"decode {names} with np.strings.decode")
            elif target.kind == "S" and all(x.kind in "UT" for x in inputs):
                recode.append(f"encode {names} with np.strings.encode")
            elif target.kind in "SUT" and all(x.kind == "O" for x in inputs):
                values = "bytes" if target.kind == "S" else "strings"
                from_objects.append(f"If the values in {names} are {values}, "
                                    f"convert {names} to {name}.")
            else:
                verb = "is" if len(inputs) == 1 else "are"
                other.append(f"A loop exists if {names} {verb} converted to {name}.")
        if len(recode) == len(casts):
            hint = " or ".join(recode)
            return f"{hint[0].upper()}{hint[1:]}, using the encoding of the data."
        if len(from_objects) == len(casts):
            return " ".join(from_objects)
        return other[0] if len(casts) == 1 else None

    def parse_strings_hint(self):
        from numpy._core._multiarray_umath import can_cast, dtype

        if not self.strings:
            return None
        others = [x for x in self.inputs if x not in self.strings]
        if all(x.kind in "iufc" for x in others):
            if not others and (
                    len({type(x.dtype) for x in self.strings}) > 1
                    or self.resolve_dtypes([dtype("T")] * len(self.inputs))):
                # The error is not about numbers.  The call mixes string
                # dtypes, or the ufunc has a loop for another string dtype.
                return None
            # Let the ufunc resolve a Python float against the other inputs.
            resolved = self.resolve_if_converted(self.strings, float)
            if resolved is None:
                return None
            targets = {dt for x, dt in zip(self.inputs, resolved, strict=False)
                       if x in self.strings}
            if len(targets) != 1:
                return None
            target, = targets
            if target.kind not in "fc":
                return None
            condition = ("represent numbers" if target.kind == "c"
                         else "represent real numbers")
        else:
            target = dtype(others[0].dtype)
            # No hint for object, because strings convert to object
            # without loss.  No hint for bool, because every string that is
            # not empty converts to True.
            if (target.kind in "Ob" or any(x.dtype != target for x in others)
                    or self.resolve_if_converted(self.strings, target) is None):
                return None
            condition = "use a compatible format"
        if not all(can_cast(x.dtype, target, "unsafe") for x in self.strings):
            return None
        return (f"If the strings {condition}, "
                f"convert {_names(self.strings)} to {target}.")


@_display_as_base
class _UFuncCallError(UFuncTypeError):
    """
    Base class for the errors of a ufunc call with no matching loop.  C
    passes the arguments of `_NoLoopMessage` to `_set_call_args`, and
    `__str__` formats the message from them.
    """
    _call_args = None

    def _set_call_args(self, *args):
        self._call_args = args

    def __str__(self):
        args = self._call_args
        if args is None:
            # Raised outside a ufunc call, e.g. by a type resolver called
            # through the C API.  List the dtypes without a hint.
            dtypes = getattr(self, "dtypes", ())[:self.ufunc.nin]
            args = ("__call__", None, None, None, True,
                    *map(_default_instance, dtypes))
        return _NoLoopMessage(self.ufunc, *args).message()


@_display_as_base
class _UFuncNoLoopError(_UFuncCallError):
    """ Thrown when a ufunc loop cannot be found """
    def __init__(self, ufunc, dtypes):
        super().__init__(ufunc)
        self.dtypes = tuple(dtypes)


@_display_as_base
class _UFuncLegacyNoLoopError(_UFuncCallError):
    """
    Thrown when the legacy type resolver finds no loop that the inputs can
    be cast to.

    The class is not a `_UFuncNoLoopError`, because NumPy catches that error
    to fall back to other behavior, e.g. ``==`` returns all False.  The
    handlers do not check which call raised the error, so they would also
    catch this one raised inside a loop, e.g. by ``__eq__`` of an element of
    an object array.  Merging the classes requires the handlers to check
    that the error comes from their own ufunc call.
    """


@_display_as_base
class _UFuncNoReductionLoopError(_UFuncNoLoopError):
    """ Thrown when a ufunc reduction loop cannot be found """
    def __init__(self, ufunc, dtypes, method):
        super().__init__(ufunc, dtypes)
        self.method = method

    def __str__(self):
        call = f"{self.ufunc.__name__}.{self.method}"
        reason = "the resolved loop does not register a reduction loop"
        if self._call_args is None:
            return f"{call} is not supported: {reason}"
        # A forward loop was found, so do not suggest casting the inputs.
        msg = _NoLoopMessage(self.ufunc, *self._call_args)
        return msg.listing(
            f"{msg.call or call}({msg.params}) is not supported because {reason}")


@_display_as_base
class _UFuncBinaryResolutionError(_UFuncNoLoopError):
    """ Thrown when a binary resolution fails """
    def __init__(self, ufunc, dtypes):
        super().__init__(ufunc, dtypes)
        assert len(self.dtypes) == 2


@_display_as_base
class _UFuncCastingError(UFuncTypeError):
    def __init__(self, ufunc, casting, from_, to):
        super().__init__(ufunc)
        self.casting = casting
        self.from_ = from_
        self.to = to


@_display_as_base
class _UFuncInputCastingError(_UFuncCastingError):
    """ Thrown when a ufunc input cannot be casted """
    def __init__(self, ufunc, casting, from_, to, i):
        super().__init__(ufunc, casting, from_, to)
        self.in_i = i

    def __str__(self):
        # only show the number if more than one input exists
        i_str = f"{self.in_i} " if self.ufunc.nin != 1 else ""
        return (
            f"Cannot cast ufunc {self.ufunc.__name__!r} input {i_str}from "
            f"{self.from_!r} to {self.to!r} with casting rule {self.casting!r}"
        )


@_display_as_base
class _UFuncOutputCastingError(_UFuncCastingError):
    """ Thrown when a ufunc output cannot be casted """
    def __init__(self, ufunc, casting, from_, to, i):
        super().__init__(ufunc, casting, from_, to)
        self.out_i = i

    def __str__(self):
        # only show the number if more than one output exists
        i_str = f"{self.out_i} " if self.ufunc.nout != 1 else ""
        return (
            f"Cannot cast ufunc {self.ufunc.__name__!r} output {i_str}from "
            f"{self.from_!r} to {self.to!r} with casting rule {self.casting!r}"
        )


@_display_as_base
class _ArrayMemoryError(MemoryError):
    """ Thrown when an array cannot be allocated"""
    def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = dtype

    @property
    def _total_size(self):
        num_bytes = self.dtype.itemsize
        for dim in self.shape:
            num_bytes *= dim
        return num_bytes

    @staticmethod
    def _size_to_string(num_bytes):
        """ Convert a number of bytes into a binary size string """

        # https://en.wikipedia.org/wiki/Binary_prefix
        LOG2_STEP = 10
        STEP = 1024
        units = ['bytes', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB', 'EiB']

        unit_i = max(num_bytes.bit_length() - 1, 1) // LOG2_STEP
        unit_val = 1 << (unit_i * LOG2_STEP)
        n_units = num_bytes / unit_val
        del unit_val

        # ensure we pick a unit that is correct after rounding
        if round(n_units) == STEP:
            unit_i += 1
            n_units /= STEP

        # deal with sizes so large that we don't have units for them
        if unit_i >= len(units):
            new_unit_i = len(units) - 1
            n_units *= 1 << ((unit_i - new_unit_i) * LOG2_STEP)
            unit_i = new_unit_i

        unit_name = units[unit_i]
        # format with a sensible number of digits
        if unit_i == 0:
            # no decimal point on bytes
            return f'{n_units:.0f} {unit_name}'
        elif round(n_units) < 1000:
            # 3 significant figures, if none are dropped to the left of the .
            return f'{n_units:#.3g} {unit_name}'
        else:
            # just give all the digits otherwise
            return f'{n_units:#.0f} {unit_name}'

    def __str__(self):
        size_str = self._size_to_string(self._total_size)
        return (f"Unable to allocate {size_str} for an array with shape "
                f"{self.shape} and data type {self.dtype}")
