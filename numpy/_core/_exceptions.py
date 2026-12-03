"""
Various richly-typed exceptions, that also help us deal with string formatting
in python where it's easier.

By putting the formatting in `__str__`, we also avoid paying the cost for
users who silence the exceptions.
"""

def _unpack_tuple(tup):
    if len(tup) == 1:
        return tup[0]
    else:
        return tup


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


# The helpers below build the hint of `_UFuncNoLoopError`, which suggests
# converting one input of the call to the dtype of another input.  `dtypes`
# has the dtype of each input, or the type of a Python scalar.

def _has_loop(ufunc, dtypes, known):
    # `known` caches the answer for the duration of one hint
    dtypes = tuple(dtypes)
    if dtypes not in known:
        try:
            ufunc.resolve_dtypes(dtypes + (None,) * ufunc.nout)
        except (TypeError, ValueError):
            # no loop, or its resolver rejects the dtypes
            known[dtypes] = False
        else:
            known[dtypes] = True
    return known[dtypes]


def _may_convert(ufunc, dtypes, are_outputs, i, known):
    """
    Whether the hint may suggest converting `dtypes[i]` of a call of `ufunc`.

    `are_outputs[i]` is True if the call writes to input `i`.
    """
    from numpy._core._multiarray_umath import dtype

    if not isinstance(dtypes[i], dtype):
        return False  # a Python scalar
    if are_outputs[i]:
        return False  # the call writes to this input
    if dtypes[i].kind == "O":
        return True  # object arrays often hold values of another dtype
    # Converting from a dtype is unlikely to be what the caller wants if the
    # ufunc has no loop even when all arrays have that dtype.
    return _has_loop(
        ufunc, [dtypes[i] if isinstance(dt, dtype) else dt for dt in dtypes],
        known)


def _formats_as_string(from_, to):
    # Never say that a loop exists if numbers are converted to strings.  The
    # hint cannot know whether the caller wants to work with numbers or with
    # text, and the wrong conversion gives a wrong result without an error:
    # as text '10' < '9', and '12' + '3' is '123'.  A call that mixes numbers
    # and strings gets the hint of `_numbers_and_strings_hint`.
    #
    # A cast from a number to a string is a safe cast, so the check below
    # is needed to exclude it.  A cast from a string to a number is not a
    # safe cast and needs no check here.
    return to.kind in "SUT" and from_.kind not in "SUTO"


def _working_conversions(ufunc, dtypes, are_outputs):
    # each (i, dtype) so that converting input i to dtype finds a loop
    from numpy._core._multiarray_umath import can_cast, dtype

    found = set()
    known = {}
    for i in range(len(dtypes)):
        if not _may_convert(ufunc, dtypes, are_outputs, i, known):
            continue
        # Only a cast that cannot lose information.  Converting an object
        # array is the exception: what it holds decides whether the cast
        # is lossy.
        casting = "unsafe" if dtypes[i].kind == "O" else "safe"
        for target in [dt for dt in dtypes if isinstance(dt, dtype)]:
            converted = dtypes[:i] + [target] + dtypes[i + 1:]
            if (type(target) is not type(dtypes[i])
                    and not _formats_as_string(dtypes[i], target)
                    and can_cast(dtypes[i], target, casting)
                    and _has_loop(ufunc, converted, known)):
                found.add((i, target))
    return found


def _pick_conversion(conversions, dtypes):
    """Returns the one conversion to suggest, or None if none stands out."""
    from numpy._core._multiarray_umath import dtype, result_type

    if len(conversions) > 1:
        # Several work, e.g. converting either input of `bytes < str`.  Pick
        # the dtype that the arrays promote to.  Object arrays do not count:
        # with them everything promotes to object.
        non_object_dtypes = [
            dt for dt in dtypes if isinstance(dt, dtype) and dt.kind != "O"]
        try:
            promoted = result_type(*non_object_dtypes)
        except TypeError:
            return None  # they have no common dtype
        conversions = {(i, target) for i, target in conversions
                       if type(target) is type(promoted)}
    return conversions.pop() if len(conversions) == 1 else None


def _format_call(ufunc):
    """
    Returns how to write a call of the ufunc: the name to call, the name of
    each input and how many of the inputs the call has to pass.  The name to
    call is None for a private ufunc.
    """
    import numpy as np
    from numpy._core import strings, umath

    name = ufunc.__name__
    inputs = [f"x{j + 1}" for j in range(ufunc.nin)]
    module = getattr(ufunc, "__module__", None)
    if module is not None:
        if module.partition(".")[0] == "numpy":
            module = "np" + module[len("numpy"):]
        return f"{module}.{name}", inputs, ufunc.nin
    if ufunc in strings.WRAPPED_UFUNCS:
        # the caller called the function, so use its parameters
        code = getattr(strings, name).__code__
        defaults = getattr(strings, name).__defaults__ or ()
        if code.co_argcount == ufunc.nin:
            inputs = list(code.co_varnames[:ufunc.nin])
            return f"np.strings.{name}", inputs, ufunc.nin - len(defaults)
    if getattr(umath, name, None) is ufunc:
        # e.g. `clip`, which `np.clip` wraps; otherwise the ufunc is private
        return f"np.{name}" if hasattr(np, name) else None, inputs, ufunc.nin
    # e.g. the name of a `np.frompyfunc` ufunc may not be usable in code
    if not name.isidentifier() or name.startswith("_"):
        name = None
    return name, inputs, ufunc.nin


def _converted(name, dtype_code, has_astype):
    # the code that converts the input called `name`
    if has_astype:
        return f"{name}.astype({dtype_code})"
    return f"np.array({name}, dtype={dtype_code})"


def _numbers_and_strings_hint(ufunc, dtypes, have_astype, are_outputs):
    """
    Returns the hint for a call of `ufunc` that mixes strings and numbers, or
    None if the call does not mix them or the hint would not help.

    The usual cause is strings that hold numbers, e.g. read from a file.  The
    hint says which inputs are strings and how to parse them.  It does not
    say that a loop exists if they are parsed: the hint cannot know that the
    strings hold numbers.
    """
    from numpy._core._multiarray_umath import dtype

    kinds = [dt.kind if isinstance(dt, dtype) else dtype(dt).kind
             for dt in dtypes]
    strings = [j for j, kind in enumerate(kinds) if kind in "SUT"]
    numbers = [j for j, kind in enumerate(kinds) if kind in "iufc"]
    if not strings or not numbers or len(strings + numbers) < len(dtypes):
        return None
    if any(are_outputs[j] for j in strings):
        return None  # the call writes to the strings
    parsed = [dtype(float) if j in strings else dt
              for j, dt in enumerate(dtypes)]
    if not _has_loop(ufunc, parsed, {}):
        return None

    call, inputs, nrequired = _format_call(ufunc)
    string_names = " and ".join(inputs[j] for j in strings)
    number_names = " and ".join(inputs[j] for j in numbers)
    hint = (
        f". {string_names} {'has' if len(strings) == 1 else 'have'} a string "
        f"dtype and {number_names} "
        f"{'has' if len(numbers) == 1 else 'have'} a numeric dtype, and "
        "NumPy does not automatically convert between strings and numbers")
    if call is None:
        return f"{hint}."

    args = inputs[:max(nrequired, strings[-1] + 1)]
    for j in strings:
        args[j] = _converted(inputs[j], "float", have_astype[j])
    return (f"{hint}. If the strings hold values that can be converted to "
            "numbers, convert them explicitly, for example:\n\n"
            f"    {call}({', '.join(args)})")


@_display_as_base
class _UFuncNoLoopError(UFuncTypeError):
    """ Thrown when a ufunc loop cannot be found """
    call_inputs = None
    _hint = None

    def __init__(self, ufunc, dtypes):
        super().__init__(ufunc)
        self.dtypes = tuple(dtypes)

    def __str__(self):
        msg = (
            f"ufunc {self.ufunc.__name__!r} did not contain a loop with signature "
            f"matching types {_unpack_tuple(self.dtypes[:self.ufunc.nin])!r} "
            f"-> {_unpack_tuple(self.dtypes[self.ufunc.nin:])!r}"
        )
        if self.call_inputs is None:
            return msg  # not a plain call `ufunc(x1, x2, ...)`
        if self._hint is None or self._hint[0] is not self.call_inputs:
            self._hint = (self.call_inputs, self._astype_hint())
        return msg + self._hint[1]

    def _astype_hint(self):
        from numpy._core._multiarray_umath import dtype

        # three items for each input
        dtypes = list(self.call_inputs[0::3])
        have_astype = self.call_inputs[1::3]
        are_outputs = self.call_inputs[2::3]
        hint = _numbers_and_strings_hint(
            self.ufunc, dtypes, have_astype, are_outputs)
        if hint is not None:
            return hint
        if isinstance(self.dtypes[0], dtype):
            # Legacy type resolution failed (it reports dtype instances, not
            # DTypes).  Its other errors are left as they are.
            return ""

        conversion = _pick_conversion(
            _working_conversions(self.ufunc, dtypes, are_outputs), dtypes)
        if conversion is None:
            return ""

        i, target = conversion
        call, inputs, nrequired = _format_call(self.ufunc)
        if target.kind in "SU":
            # not the dtype of the other input: its length could truncate
            name = code = "str" if target.kind == "U" else "bytes"
            source = i
        else:
            name = repr(target)
            # an input with that dtype; a list or tuple has no dtype attribute
            source = next((j for j, dt in enumerate(dtypes)
                           if dt is target and have_astype[j]), None)
            code = None if source is None else f"{inputs[source]}.dtype"
        hint = f". A loop exists if {inputs[i]} is converted to {name}"
        if code is None or call is None:
            return f"{hint}."

        args = inputs[:max(nrequired, i + 1, source + 1)]
        args[i] = _converted(inputs[i], code, have_astype[i])
        return f"{hint}, for example:\n\n    {call}({', '.join(args)})"


@_display_as_base
class _UFuncBinaryResolutionError(_UFuncNoLoopError):
    """ Thrown when a binary resolution fails """
    def __init__(self, ufunc, dtypes):
        super().__init__(ufunc, dtypes)
        assert len(self.dtypes) == 2

    def __str__(self):
        return (
            "ufunc {!r} cannot use operands with types {!r} and {!r}"
        ).format(
            self.ufunc.__name__, *self.dtypes
        )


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
