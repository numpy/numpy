"""
Various richly-typed exceptions, that also help us deal with string formatting
in python where it's easier.

By putting the formatting in `__str__`, we also avoid paying the cost for
users who silence the exceptions.
"""
from itertools import batched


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
    Returns an instance of a DType class, which is easier to read in a
    message, e.g. ``dtype('float64')`` for ``numpy.dtypes.Float64DType``.
    Anything else is returned as it is.
    """
    from numpy._core._multiarray_umath import dtype

    if isinstance(dt, type) and issubclass(dt, dtype):
        # a DType with parameters may need them, e.g. the length of a str
        for default in (dt, lambda: dtype(dt.type)):
            try:
                return default()
            except Exception:
                pass
    return dt


def _call_signature(ufunc):
    """
    Returns a tuple ``(name, input_names, nrequired)`` that describes how a
    user writes a call of the ufunc.

    ``name`` is the name the user calls, e.g. ``"np.add"`` or
    ``"np.strings.find"``.  It is None if the ufunc has no public name.

    ``input_names`` has one name for each input, e.g. ``["x1", "x2"]``.  For
    a ufunc that an `np.strings` function wraps, these are the parameter
    names of that function, e.g. ``["a", "sub", "start", "end"]``.

    ``nrequired`` is the number of inputs that a call must pass.  A call of
    the ufunc itself must pass all ``ufunc.nin`` inputs.  A function that
    wraps the ufunc can have defaults for its last parameters, and then
    ``nrequired`` is smaller.
    """
    import inspect

    import numpy as np
    from numpy._core import strings, umath

    name = ufunc.__name__
    module = getattr(ufunc, "__module__", None)
    func = ufunc
    if module is not None:
        if module.partition(".")[0] == "numpy":
            module = "np" + module[len("numpy"):]
        name = f"{module}.{name}"
    elif ufunc in strings.WRAPPED_UFUNCS:
        # the caller called the function, so use its parameters
        func = getattr(strings, name)
        name = f"np.strings.{name}"
    elif getattr(umath, name, None) is ufunc:
        # e.g. `clip`, which `np.clip` wraps; otherwise the ufunc is private
        name = f"np.{name}" if hasattr(np, name) else None
    elif not name.isidentifier() or name.startswith("_"):
        # e.g. the name of a `np.frompyfunc` ufunc may not be usable in code
        name = None
    params = list(inspect.signature(func).parameters.values())[:ufunc.nin]
    return (name, [param.name for param in params],
            sum(param.default is param.empty for param in params))


# A dataclass might be clearer, but `import dataclasses` would add overhead to
# `import numpy`.
class _NoLoopHintInput:
    """
    One input of a ufunc call with no matching loop: its parameter name and
    the argument metadata collected on failure.
    """
    def __init__(self, name, dtype, has_astype=False):
        from numpy._core import _multiarray_umath as multiarray

        self.name = name
        # the dtype of an array, or the type of a Python scalar
        self.dtype = dtype
        self.has_astype = has_astype
        self.is_array = isinstance(dtype, multiarray.dtype)
        self.kind = multiarray.dtype(dtype).kind


def _names(inputs):
    return " and ".join(x.name for x in inputs)


class _NoLoopMessage:
    """
    Builds the message of the error for a ufunc call with no matching loop,
    from what `_UFuncCallError._set_call_args` was passed.

    The message lists the inputs.  It ends with a hint if the ufunc has a
    registered loop that the user could use by explicitly casting inputs.
    This is the message for ``np.array(["1.5", "2.5"]) * 2.5``, with the
    method that builds each part on the left:

        listing             ufunc 'multiply' did not contain a loop matching
                            the arguments provided to np.multiply(x1, x2):
                                x1: dtype('<U3')
                                x2: Python float
        parse_strings_hint  NumPy does not automatically convert between
                            strings and numbers. If the strings hold values
                            that can be converted to numbers, convert them
                            explicitly, for example:

        example                 np.multiply(x1.astype(float), x2)

    The first line of the message and the hint are wrapped here.
    `_call_signature` gives the name ``np.multiply`` and the input names.
    A ufunc method is written as e.g. ``np.multiply.reduce(array)``.  If
    ``dtype`` or ``signature`` was passed, the call is written with
    ``dtype=dtype``, the listing has a line for it, and a hint is only given
    for a loop that it allows.

    The hint is from the first of `bytes_and_str_hint`, `cast_hint` and
    `parse_strings_hint` that has one.  `bytes_and_str_hint` is for bytes
    mixed with str, e.g. ``np.array([b"abc"]) + np.array(["def"])``:

        NumPy does not automatically convert between bytes and str. Decode
        x1 with np.strings.decode or encode x2 with np.strings.encode, using
        the encoding of the data.

    `cast_hint` is for an input that converts to the dtype of another input
    without losing information, e.g. a StringDType array plus an object
    array of str:

        If the values in x2 are strings, convert x2 to StringDType(), for example:

            np.add(x1, x2.astype(x1.dtype))
    """
    def __init__(self, ufunc, call_args, method, dtype, signature, out,
                 has_other_args):
        self.ufunc = ufunc
        self.call, names, self.nrequired = _call_signature(ufunc)
        if method in ("reduce", "accumulate", "reduceat"):
            names = ["array"]
        elif method == "at":
            names = ["a", "b"]
        # the parameters in the first line, if they are not the input names
        self.params = {"at": ["a", "indices", "b"][:ufunc.nin + 1],
                       "reduceat": ["array", "indices"],
                       "resolve_dtypes": ["dtypes"]}.get(method, names)
        if method != "__call__" and self.call is not None:
            self.call += f".{method}"
        self.inputs = [_NoLoopHintInput(name, *arg)
                       for name, arg in zip(names, call_args, strict=False)]
        self.arrays = [x for x in self.inputs if x.is_array]
        self.strings = [x for x in self.arrays if x.kind in "SUT"]
        # the arguments of the call that restrict the loops, if any
        self.kwarg = {name: value for name, value in [
            ("out", out), ("signature", signature),
            ("dtype", dtype if signature is None else None)] if value is not None}
        # whether the call has other arguments, which a hint cannot keep
        self.has_other_args = has_other_args

    def with_kwarg(self, args):
        return ", ".join([*args, *(f"{name}={name}" for name in self.kwarg)])

    def message(self):
        hint = None
        if not self.has_other_args:
            try:
                hint = (self.bytes_and_str_hint() or self.cast_hint()
                        or self.parse_strings_hint())
            except Exception:
                # an error while looking for a hint must not hide this one
                pass
        return f"{self.listing()}\n{hint}" if hint else self.listing()

    def listing(self):
        params = self.with_kwarg(self.params)
        header = (f"ufunc {self.ufunc.__name__!r} did not contain a loop "
                  "matching the arguments")
        # the names are needed for the lines below, also without a public name
        header += (f" ({params})" if self.call is None
                   else f" provided to {self.call}({params})")
        lines = []
        for x in self.inputs:
            if x.dtype is None:
                # the lookup had no dtype, e.g. the first one of a reduction
                continue
            lines.append(f"    {x.name}: {x.dtype!r}" if x.is_array
                         else f"    {x.name}: Python {x.dtype.__name__}")
        for name, value in self.kwarg.items():
            lines.append(f"    {name}: {_default_instance(value)!r}")
        return "\n".join([header + ":", *lines]) if lines else header

    def has_loop(self, dtypes):
        kwarg = self.kwarg
        if "dtype" in kwarg:
            # `ufunc.resolve_dtypes` only takes the equivalent signature
            nin, nout = self.ufunc.nin, self.ufunc.nout
            kwarg = {"signature": (None,) * nin + (kwarg["dtype"],) * nout}
        try:
            self.ufunc.resolve_dtypes(
                tuple(dtypes) + (None,) * self.ufunc.nout, **kwarg)
        except (TypeError, ValueError):
            # no loop, or its resolver rejects the dtypes
            return False
        return True

    def has_loop_if_converted(self, inputs, target):
        return len(inputs) > 0 and self.has_loop(
            [target if x in inputs else x.dtype for x in self.inputs])

    def example(self, inputs, dtype_code):
        if self.call is None or dtype_code is None:
            return "."
        nargs = max(self.nrequired, 1 + max(map(self.inputs.index, inputs)))
        args = [x.name if x not in inputs
                else f"{x.name}.astype({dtype_code})" if x.has_astype
                else f"np.array({x.name}, dtype={dtype_code})"
                for x in self.inputs[:nargs]]
        return f", for example:\n\n    {self.call}({self.with_kwarg(args)})"

    def bytes_and_str_hint(self):
        # This hint has no example call and does not suggest `astype`.  The
        # caller has to know the encoding, and NumPy must not choose one.
        from numpy._core._multiarray_umath import dtype

        hint = "NumPy does not automatically convert between bytes and str"
        bytes_ = [x for x in self.strings if x.kind == "S"]
        text = [x for x in self.strings if x.kind != "S"]
        advice = []
        if bytes_:
            # no str input, e.g. for a ufunc that only has loops for str
            decoded = text[0].dtype if text else dtype(str)
            if self.has_loop_if_converted(bytes_, decoded):
                advice.append(f"decode {_names(bytes_)} with np.strings.decode")
            if self.has_loop_if_converted(text, bytes_[0].dtype):
                advice.append(f"encode {_names(text)} with np.strings.encode")
        if not advice:
            return None
        advice = " or ".join(advice)
        return (f"{hint}. {advice[0].upper()}{advice[1:]}, "
                "using the encoding of the data.")

    def cast_targets(self):
        # Returns the dtypes to try to convert inputs to, each paired with
        # the input that has it.  The dtype that the inputs promote to comes
        # first.  Object arrays are left out of the promotion, because
        # everything promotes to object.  str and bytes come last, with no
        # input, for a call where no other input has a dtype to convert to.
        from numpy._core._multiarray_umath import dtype, result_type

        inputs = [x for x in self.arrays if x.kind != "O"]
        try:
            promoted = type(result_type(*[x.dtype for x in inputs]))
        except (TypeError, ValueError):
            promoted = None  # no common dtype, or only object arrays
        inputs.sort(key=lambda x: type(x.dtype) is not promoted)
        return [(x.dtype, x) for x in inputs] + [
            (dtype(str), None), (dtype(bytes), None)]

    def is_safe_to_suggest(self, x, target):
        from numpy._core._multiarray_umath import can_cast

        if x.kind == "O":
            # Whether a cast from an object array loses information depends
            # on what the array holds.  For a cast to strings the hint says
            # so, because `astype` turns any object into text without an
            # error, e.g. None into 'None'.
            return True
        if target.kind not in "SUT":
            return can_cast(x.dtype, target, "safe")
        # Numbers are never converted to strings, although that is a safe
        # cast.  The hint cannot know whether the caller wants numbers or
        # text, and text gives different results without an error.  For
        # example '10' < '9', and '12' + '3' is '123'.
        return x.kind in "SUT" and can_cast(x.dtype, target, "safe")

    def cast_hint(self):
        for target, like in self.cast_targets():
            inputs = [x for x in self.arrays
                      if type(x.dtype) is not type(target)]
            if not (all(self.is_safe_to_suggest(x, target) for x in inputs)
                    and self.has_loop_if_converted(inputs, target)):
                continue
            if target.kind in "SU":
                # the length in the dtype of the other input could truncate
                name = code = "str" if target.kind == "U" else "bytes"
            else:
                name = repr(target)
                # a list or tuple has no dtype attribute
                code = f"{like.name}.dtype" if like.has_astype else None
            if target.kind in "SUT" and all(x.kind == "O" for x in inputs):
                values = "bytes" if target.kind == "S" else "strings"
                names = _names(inputs)
                return (f"If the values in {names} are {values}, convert "
                        f"{names} to {name}" + self.example(inputs, code))
            return (f"A loop exists if {_names(inputs)} "
                    f"{'is' if len(inputs) == 1 else 'are'} converted to "
                    f"{name}" + self.example(inputs, code))
        return None

    def parse_strings_hint(self):
        # This hint is for strings that hold values of another dtype, e.g.
        # numbers or dates read from a file.  The `astype` call it suggests
        # raises an error for a string that cannot be parsed, so the hint
        # starts with "If the strings hold values that can be converted".
        from numpy._core._multiarray_umath import can_cast, dtype

        others = [x for x in self.inputs if x not in self.strings]
        if all(x.kind in "iufc" for x in others):
            if not others and (
                    len({type(x.dtype) for x in self.strings}) > 1
                    or self.has_loop([dtype("T")] * len(self.inputs))):
                # The error is not about numbers.  The call mixes string
                # dtypes, or the ufunc has a loop for another string dtype.
                return None
            # float also parses strings that hold integers
            target, code, like, values = dtype(float), "float", None, "numbers"
        else:
            target = dtype(others[0].dtype)
            # No hint for object, because strings convert to object
            # without loss.  No hint for bool, because every string that is
            # not empty converts to True.
            if (target.kind in "Ob"
                    or any(x.dtype != target for x in others)
                    or not all(can_cast(x.dtype, target, "unsafe")
                               for x in self.strings)):
                return None
            like = next((x for x in others if x.has_astype), None)
            code = None if like is None else f"{like.name}.dtype"
            values = str(target)
        if not self.has_loop_if_converted(self.strings, target):
            return None
        hint = f"NumPy does not automatically convert between strings and {values}"
        if self.call is None or code is None:
            return f"{hint}."
        return (f"{hint}. If the strings hold values that can be converted to "
                f"{values}, convert them explicitly"
                + self.example(self.strings, code))


@_display_as_base
class _UFuncCallError(UFuncTypeError):
    """
    Base class for errors about the inputs of a ufunc call.  The message
    describes the call and its inputs and can end with a hint, see
    `_NoLoopMessage`.
    """
    call_args = None
    _call_options = ("__call__", None, None, None, True)

    def _set_call_args(self, method, dtype, signature, out, has_other_args,
                       *items):
        # Called for `ufunc(...)` and the ufunc methods with each input as
        # it was passed, followed by the array made from it.  Neither is kept.
        from numpy._core._multiarray_umath import generic, ndarray

        # A Python scalar is described by its type, an array by its dtype
        # and whether the input has `astype`.  `ufunc.resolve_dtypes` has no
        # arrays and is passed dtypes or the types of Python scalars.
        self.call_args = tuple(
            (arg,) if operand is None
            else (type(arg),) if type(arg) in (int, float, complex)
            else (operand.dtype, isinstance(arg, (ndarray, generic)))
            for arg, operand in batched(items, 2, strict=True))
        self._call_options = (method, dtype, signature,
                              None if out is None else out.dtype, has_other_args)

    def __str__(self):
        call_args = self.call_args
        if call_args is None:
            # Not raised for a ufunc call, e.g. by a type resolver called
            # through the C API.  List the dtypes of the failed lookup.
            dtypes = getattr(self, "dtypes", ())[:self.ufunc.nin]
            call_args = [(_default_instance(dt),) for dt in dtypes]
        return _NoLoopMessage(
            self.ufunc, call_args, *self._call_options).message()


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
    be cast to.  Not a `_UFuncNoLoopError`, which some callers catch.
    """
    def __init__(self, ufunc, casting):
        super().__init__(ufunc)
        self.casting = casting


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
