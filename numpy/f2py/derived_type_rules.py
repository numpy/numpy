"""Wrappers for scalar derived types: one Python class per public type."""
import hashlib

from . import capi_maps
from .auxfuncs import (
    isallocatable,
    isarray,
    isexternal,
    isfunction,
    isintent_out,
    isoptional,
    isprivate,
    isstring,
    outmess,
)
from .cfuncs import append_needs
from .crackfortran import undo_rmbadname1

# C type -> (C spelling, Fortran iso_c_binding declaration)
_SCALAR_KINDS = {
    'signed_char': ('signed char', 'integer(c_signed_char)'),
    'char': ('signed char', 'integer(c_signed_char)'),
    'short': ('short', 'integer(c_short)'),
    'int': ('int', 'integer(c_int)'),
    'long': ('long', 'integer(c_long)'),
    'long_long': ('long long', 'integer(c_long_long)'),
    'float': ('float', 'real(c_float)'),
    'double': ('double', 'real(c_double)'),
    'long_double': ('npy_longdouble', 'real(c_long_double)'),
    'complex_float': ('float', 'real(c_float)'),
    'complex_double': ('double', 'real(c_double)'),
}

# char and short converters in cfuncs truncate.  These bounds reject that.
_NARROW_INT = {
    'signed_char': ('SCHAR_MIN', 'SCHAR_MAX'),
    'char': ('SCHAR_MIN', 'SCHAR_MAX'),
    'short': ('SHRT_MIN', 'SHRT_MAX'),
}

# ctype -> existing f2py converter.  int, long and long long already
# raise OverflowError.  Floats use the same converters as other wrappers.
_FROM_PY = {
    'int': 'int_from_pyobj',
    'long': 'long_from_pyobj',
    'long_long': 'long_long_from_pyobj',
    'float': 'float_from_pyobj',
    'double': 'double_from_pyobj',
    'long_double': 'long_double_from_pyobj',
}

_SHARED_C = r'''
#include <limits.h>
/* Fortran derived types: an instance owns one Fortran object. */
typedef struct {
    PyObject_HEAD
    PyObject *capsule;
} f2py_dt_object;

static int
f2py_dt_unwrap(PyObject *obj, PyTypeObject *type, const char *capname,
               void **ptr, const char *where)
{
    f2py_dt_object *dt = (f2py_dt_object *)obj;
    if (obj == NULL || !PyObject_TypeCheck(obj, type)) {
        PyErr_Format(PyExc_TypeError, "%s: expected %s, not %s", where,
                     type->tp_name,
                     obj == NULL ? "nothing" : Py_TYPE(obj)->tp_name);
        return 0;
    }
    if (dt->capsule == NULL) {
        PyErr_Format(PyExc_ValueError, "%s: instance is not initialized",
                     where);
        return 0;
    }
    *ptr = PyCapsule_GetPointer(dt->capsule, capname);
    return *ptr != NULL;
}
'''


def isderivedhandle(var):
    """Check if var is a derived-type dummy passed as a handle."""
    return 'f2py_dt' in var


def _component_kind(var):
    """Return the C type of a scalar component that can be wrapped, or None."""
    if isarray(var) or isstring(var) or isexternal(var) or isallocatable(var):
        return None
    attrs = [a.lower() for a in var.get('attrspec', [])]
    if 'pointer' in attrs or 'kind' in attrs or 'len' in attrs:
        return None
    spec = var.get('typespec', '').lower()
    if spec == 'logical':
        return 'int'
    if spec not in ('integer', 'real', 'complex',
                    'double precision', 'double complex', 'byte'):
        return None
    ctype = capi_maps.getctype(var)
    if ctype not in _SCALAR_KINDS:
        return None
    return ctype


def _type_attrs(module, name):
    var = module.get('vars', {}).get(name, {})
    return [a.lower() for a in var.get('attrspec', [])]


def _describe_type(module, block):
    """Describe one derived type, or return None when it cannot be wrapped."""
    name = block['name']
    attrs = _type_attrs(module, name)
    if 'abstract' in attrs or any(a.startswith('extends') for a in attrs):
        return None
    if module.get('vars', {}).get(name, {}).get('typeparams'):
        return None
    components = []
    for cname in block.get('varnames', list(block.get('vars', {}).keys())):
        var = block['vars'].get(cname)
        if var is None:
            continue
        cattrs = [a.lower() for a in var.get('attrspec', [])]
        if 'kind' in cattrs or 'len' in cattrs:
            return None
        if isprivate(var):
            continue
        ctype = _component_kind(var)
        if ctype is None:
            outmess(f'\t\t\tSkipping derived type {name}: component {cname} '
                    'is not a scalar of numeric or logical type.\n')
            return None
        spec = var.get('typespec', '').lower()
        components.append({
            'name': cname,
            'ctype': ctype,
            'logical': spec == 'logical',
            'complex': ctype.startswith('complex_'),
        })
    return {
        'module': module['name'],
        'name': name,
        'capname': f'f2py.{module["name"]}.{name}',
        'components': components,
    }


def _has_dt_var(module):
    """True when a module variable, not a type declaration, has derived type."""
    return any(
        isinstance(var, dict) and var.get('typespec') == 'type'
        for var in module.get('vars', {}).values())


def describe_module(module):
    """Return ``(types, failed)``. A private type is omitted, not a failure."""
    types = {}
    failed = False
    for block in module.get('body', []):
        if block.get('block') != 'type':
            continue
        name = block['name']
        if 'private' in _type_attrs(module, name):
            continue
        info = _describe_type(module, block)
        if info is None:
            failed = True
            continue
        types[name.lower()] = info
    return types, failed


def _allocate_symbols(catalog, reserved_modules, extension_name):
    """Assign compact internal names once per Python extension."""
    reserved = {name.lower() for name in reserved_modules}
    tag = hashlib.sha256(extension_name.encode('utf-8')).hexdigest()[:8]
    mindex = 0
    tindex = 0
    for module in sorted(catalog):
        while f'f2py_dt_{tag}_m{mindex}' in reserved:
            mindex += 1
        wrapper = f'f2py_dt_{tag}_m{mindex}'
        reserved.add(wrapper)
        mindex += 1
        for name in sorted(catalog[module]):
            info = catalog[module][name]
            info['wrapper_module'] = wrapper
            info['prefix'] = f'f2py_dt_{tag}_t{tindex}'
            info['pytype'] = f'f2py_Pydt_{tag}_t{tindex}_Type'
            info['local_type'] = f'f2py_dt_local{tindex}'
            tindex += 1
            for i, comp in enumerate(info['components']):
                comp['symbol'] = f'c{i}'


def types_for(rout, catalog, defined):
    """Own module's definition wins. Otherwise offer a unique emitted type."""
    own = (rout.get('modulename') or '').lower()
    found = {}
    for name, mods in defined.items():
        chosen = own if own in mods else mods[0] if len(mods) == 1 else None
        if chosen is None:
            continue
        info = catalog.get(chosen, {}).get(name)
        if info is not None:
            found[name] = info
    return found


def has_derived_dummies(rout):
    """Check if rout has a derived-type dummy or derived-type result."""
    for arg in rout.get('args', []):
        if rout['vars'].get(arg, {}).get('typespec') == 'type':
            return True
    if isfunction(rout):
        result = rout.get('result', rout['name'])
        if rout['vars'].get(result, {}).get('typespec') == 'type':
            return True
    return False


def prepare_routine(rout, types):
    """Mark scalar derived-type dummies as handles, or return why not."""
    if isfunction(rout):
        result = rout.get('result', rout['name'])
        if rout['vars'].get(result, {}).get('typespec') == 'type':
            return f'derived-type result {result}'
    marked = []
    for arg in rout.get('args', []):
        var = rout['vars'].get(arg, {})
        if var.get('typespec') != 'type':
            continue
        attrs = [item.lower() for item in var.get('attrspec', [])]
        if 'polymorphic' in attrs:
            return f'derived-type argument {arg} is polymorphic'
        tname = (var.get('typename') or '').lower()
        if tname not in types:
            return f'derived-type argument {arg} of unwrapped type {tname}'
        if isarray(var) or isallocatable(var) or isexternal(var):
            return f'derived-type argument {arg} is not a scalar'
        if isoptional(var) and ('pointer' in attrs or 'value' in attrs):
            return (f'derived-type argument {arg} is an optional pointer '
                    'or value dummy')
        if isintent_out(var):
            return f'derived-type argument {arg} is intent(out)'
        marked.append((var, types[tname]))
    if not marked:
        return None
    rout['hasassumedshape'] = True
    for var, info in marked:
        var['f2py_dt'] = info
    for arg in rout['args']:
        var = rout['vars'].get(arg, {})
        if 'f2py_dt' in var:
            continue
        spec = var.get('attrspec')
        if not spec or not any(item.lower() == 'value' for item in spec):
            continue
        var['attrspec'] = [item for item in spec if item.lower() != 'value']
    return None


def wrapper_prolog(rout, args):
    """Return (uses, locals, prolog, actuals) for the handles of rout."""
    uses, locals_, prolog, actuals = [], [], [], {}
    aliases = {}
    taken = {a.lower() for a in rout.get('args', [])}
    taken.update(a.lower() for a in args)
    name = rout.get('name')
    if name:
        taken.add(name.lower())
        taken.add(f'{name}f2pywrap'.lower())
    result = rout.get('result')
    if result:
        taken.add(result.lower())
    index = 0
    for arg in args:
        var = rout['vars'].get(arg, {})
        if 'f2py_dt' not in var:
            continue
        info = var['f2py_dt']
        tname = undo_rmbadname1(info['name'])
        key = (info['module'].lower(), tname.lower())
        if key not in aliases:
            alias = info.get('local_type') or tname
            if alias.lower() in taken:
                n = 0
                while f'f2py_dt_t{n}' in taken:
                    n += 1
                alias = f'f2py_dt_t{n}'
            taken.add(alias.lower())
            aliases[key] = alias
            if alias != tname:
                uses.append(
                    f"use {info['module']}, only : {alias} => {tname}")
            else:
                uses.append(f"use {info['module']}, only : {tname}")
        alias = aliases[key]
        while f'f2py_dt_h{index}' in taken:
            index += 1
        local = f'f2py_dt_h{index}'
        taken.add(local)
        index += 1
        locals_.append(f'type({alias}), pointer :: {local}')
        if isoptional(var):
            prolog.append(f'{local} => null()')
            prolog.append(
                f'if (c_associated({arg})) call c_f_pointer({arg}, {local})')
        else:
            prolog.append(f'call c_f_pointer({arg}, {local})')
        actuals[arg] = local
    return uses, locals_, prolog, actuals


def _fortran_decl(comp):
    return _SCALAR_KINDS[comp['ctype']][1]


def _c_decl(comp):
    return _SCALAR_KINDS[comp['ctype']][0]


def _binding_names(types):
    names = ['c_ptr', 'c_loc', 'c_f_pointer']
    seen = set(names)
    for info in types.values():
        for comp in info['components']:
            decl = _fortran_decl(comp)
            kind = decl[decl.find('(') + 1:-1]
            if kind not in seen:
                seen.add(kind)
                names.append(kind)
    return ', '.join(names)


def fortran_accessors(module_name, types):
    """Fortran module of bind(c) accessors for the derived types."""
    if not types:
        return ''
    wrapper = next(iter(types.values()))['wrapper_module']
    tnames = ', '.join(
        f"{info['local_type']} => {undo_rmbadname1(info['name'])}"
        for info in types.values())
    out = [
        '',
        f'module {wrapper}',
        f'  use {module_name}, only: {tnames}',
        f'  use iso_c_binding, only: {_binding_names(types)}',
        '  implicit none',
        'contains',
    ]
    for info in types.values():
        prefix = info['prefix']
        tname = info['local_type']
        out += [
            f'  function {prefix}_new() result(h) bind(c)',
            '    type(c_ptr) :: h',
            f'    type({tname}), pointer :: obj',
            '    allocate(obj)',
            '    h = c_loc(obj)',
            f'  end function {prefix}_new',
            f'  subroutine {prefix}_del(h) bind(c)',
            '    type(c_ptr), value :: h',
            f'    type({tname}), pointer :: obj',
            '    call c_f_pointer(h, obj)',
            '    deallocate(obj)',
            f'  end subroutine {prefix}_del',
        ]
        for comp in info['components']:
            cname = comp['symbol']
            fortran = undo_rmbadname1(comp['name'])
            decl = _fortran_decl(comp)
            if comp['complex']:
                kind = decl[decl.find('(') + 1:-1]
                out += [
                    f'  subroutine {prefix}_get_{cname}(h, re, im) bind(c)',
                    '    type(c_ptr), value :: h',
                    f'    {decl}, intent(out) :: re, im',
                    f'    type({tname}), pointer :: obj',
                    '    call c_f_pointer(h, obj)',
                    f'    re = real(obj%{fortran}, kind={kind})',
                    f'    im = aimag(cmplx(obj%{fortran}, kind={kind}))',
                    f'  end subroutine {prefix}_get_{cname}',
                    f'  subroutine {prefix}_set_{cname}(h, re, im) bind(c)',
                    '    type(c_ptr), value :: h',
                    f'    {decl}, value :: re, im',
                    f'    type({tname}), pointer :: obj',
                    '    call c_f_pointer(h, obj)',
                    f'    obj%{fortran} = cmplx(re, im, kind=kind(obj%{fortran}))',
                    f'  end subroutine {prefix}_set_{cname}',
                ]
                continue
            if comp['logical']:
                get = f'v = merge(1_c_int, 0_c_int, obj%{fortran})'
                put = f'obj%{fortran} = (v /= 0)'
            else:
                get = f'v = obj%{fortran}'
                put = f'obj%{fortran} = v'
            out += [
                f'  function {prefix}_get_{cname}(h) result(v) bind(c)',
                '    type(c_ptr), value :: h',
                f'    {decl} :: v',
                f'    type({tname}), pointer :: obj',
                '    call c_f_pointer(h, obj)',
                f'    {get}',
                f'  end function {prefix}_get_{cname}',
                f'  subroutine {prefix}_set_{cname}(h, v) bind(c)',
                '    type(c_ptr), value :: h',
                f'    {decl}, value :: v',
                f'    type({tname}), pointer :: obj',
                '    call c_f_pointer(h, obj)',
                f'    {put}',
                f'  end subroutine {prefix}_set_{cname}',
            ]
    out.append(f'end module {wrapper}')
    return '\n'.join(out) + '\n'


def _to_python(comp, expr):
    if comp['logical']:
        return f'PyBool_FromLong(({expr}) != 0)'
    if comp['ctype'] in ('float', 'double', 'long_double'):
        return f'PyFloat_FromDouble((double)({expr}))'
    return f'PyLong_FromLongLong((long long)({expr}))'


def _from_python(comp, value, target, where):
    if comp['logical']:
        return ('    {\n'
                f'      int f2py_truth = PyObject_IsTrue({value});\n'
                '      if (f2py_truth < 0) return -1;\n'
                f'      {target} = f2py_truth;\n'
                '    }')
    ctype = comp['ctype']
    if ctype in _NARROW_INT:
        lo, hi = _NARROW_INT[ctype]
        append_needs('int_from_pyobj')
        return ('    {\n'
                '      int f2py_i;\n'
                f'      if (!int_from_pyobj(&f2py_i, {value}, "{where}"))\n'
                '        return -1;\n'
                f'      if (f2py_i < {lo} || f2py_i > {hi}) {{\n'
                '        PyErr_Format(PyExc_OverflowError,\n'
                f'                     "{where}: integer out of range");\n'
                '        return -1;\n'
                '      }\n'
                f'      {target} = f2py_i;\n'
                '    }')
    func = _FROM_PY[ctype]
    append_needs(func)
    return f'    if (!{func}(&{target}, {value}, "{where}")) return -1;'


def _c_type(info):
    prefix = info['prefix']
    tname = info['name']
    pytype = info['pytype']
    cap = info['capname']
    comps = info['components']
    out = [
        f'\n/* Derived type {info["module"]}::{tname} */',
        f'extern void *{prefix}_new(void);',
        f'extern void {prefix}_del(void *);',
    ]
    for comp in comps:
        symbol = comp['symbol']
        cd = _c_decl(comp)
        if comp['complex']:
            out.append(f'extern void {prefix}_get_{symbol}(void *, {cd} *, {cd} *);')
            out.append(f'extern void {prefix}_set_{symbol}(void *, {cd}, {cd});')
        else:
            out.append(f'extern {cd} {prefix}_get_{symbol}(void *);')
            out.append(f'extern void {prefix}_set_{symbol}(void *, {cd});')
    out.append(f'static PyTypeObject {pytype};')
    out.append(f'''
static void
{prefix}_capsule_del(PyObject *capsule)
{{
    void *h = PyCapsule_GetPointer(capsule, "{cap}");
    if (h != NULL) {{
        {prefix}_del(h);
    }}
}}

static PyObject *
{prefix}_tp_new(PyTypeObject *type, PyObject *args, PyObject *kwds)
{{
    f2py_dt_object *self = (f2py_dt_object *)type->tp_alloc(type, 0);
    void *h;
    if (self == NULL) return NULL;
    h = {prefix}_new();
    self->capsule = PyCapsule_New(h, "{cap}", {prefix}_capsule_del);
    if (self->capsule == NULL) {{
        {prefix}_del(h);
        Py_DECREF(self);
        return NULL;
    }}
    return (PyObject *)self;
}}

static void
{prefix}_tp_dealloc(PyObject *self)
{{
    Py_XDECREF(((f2py_dt_object *)self)->capsule);
    Py_TYPE(self)->tp_free(self);
}}
''')
    for comp in comps:
        cname = comp['name']
        symbol = comp['symbol']
        cd = _c_decl(comp)
        where = f'{tname}.{cname}'
        if comp['complex']:
            out.append(f'''
static PyObject *
{prefix}_pyget_{symbol}(PyObject *self, void *closure)
{{
    void *h;
    {cd} re, im;
    if (!f2py_dt_unwrap(self, &{pytype}, "{cap}", &h, "{where}")) return NULL;
    {prefix}_get_{symbol}(h, &re, &im);
    return PyComplex_FromDoubles((double)re, (double)im);
}}

static int
{prefix}_pyset_{symbol}(PyObject *self, PyObject *value, void *closure)
{{
    void *h;
    Py_complex z;
    if (value == NULL) {{
        PyErr_SetString(PyExc_TypeError, "cannot delete {where}");
        return -1;
    }}
    if (!f2py_dt_unwrap(self, &{pytype}, "{cap}", &h, "{where}")) return -1;
    z = PyComplex_AsCComplex(value);
    if (z.real == -1.0 && PyErr_Occurred()) return -1;
    {prefix}_set_{symbol}(h, ({cd})z.real, ({cd})z.imag);
    return 0;
}}
''')
        else:
            out.append(f'''
static PyObject *
{prefix}_pyget_{symbol}(PyObject *self, void *closure)
{{
    void *h;
    if (!f2py_dt_unwrap(self, &{pytype}, "{cap}", &h, "{where}")) return NULL;
    return {_to_python(comp, f'{prefix}_get_{symbol}(h)')};
}}

static int
{prefix}_pyset_{symbol}(PyObject *self, PyObject *value, void *closure)
{{
    void *h;
    {cd} v;
    if (value == NULL) {{
        PyErr_SetString(PyExc_TypeError, "cannot delete {where}");
        return -1;
    }}
    if (!f2py_dt_unwrap(self, &{pytype}, "{cap}", &h, "{where}")) return -1;
{_from_python(comp, 'value', 'v', where)}
    {prefix}_set_{symbol}(h, v);
    return 0;
}}
''')
    kw = ''.join(f'"{comp["name"]}", ' for comp in comps)
    fmt = ('|' + 'O' * len(comps)) if comps else ''
    parse_args = ''.join(f', &v{i}' for i in range(len(comps)))
    decls = ''.join(
        f'    PyObject *v{i} = NULL;\n' for i in range(len(comps)))
    sets = ''.join(
        f'    if (v{i} != NULL && {prefix}_pyset_{comp["symbol"]}(self, v{i}, NULL) < 0)'
        ' return -1;\n'
        for i, comp in enumerate(comps))
    out.append(f'''
static int
{prefix}_tp_init(PyObject *self, PyObject *args, PyObject *kwds)
{{
    static char *kwlist[] = {{{kw}NULL}};
{decls}    if (!PyArg_ParseTupleAndKeywords(args, kwds, "{fmt}", kwlist{parse_args}))
        return -1;
{sets}    return 0;
}}
''')
    getset = ''.join(
        f'    {{"{comp["name"]}", {prefix}_pyget_{comp["symbol"]}, '
        f'{prefix}_pyset_{comp["symbol"]}, "{comp["name"]}", NULL}},\n'
        for comp in comps)
    out.append(f'''
static PyGetSetDef {prefix}_getset[] = {{
{getset}    {{NULL, NULL, NULL, NULL, NULL}}
}};

static PyObject *
{prefix}_tp_repr(PyObject *self)
{{
    PyObject *parts = PyList_New(0);
    PyObject *sep, *joined, *res;
    if (parts == NULL) return NULL;''')
    for comp in comps:
        cname = comp['name']
        out.append(f'''    {{
      PyObject *v = {prefix}_pyget_{comp["symbol"]}(self, NULL);
      PyObject *s;
      if (v == NULL) {{
        Py_DECREF(parts);
        return NULL;
      }}
      s = PyUnicode_FromFormat("{cname}=%R", v);
      Py_DECREF(v);
      if (s == NULL || PyList_Append(parts, s) < 0) {{
        Py_XDECREF(s);
        Py_DECREF(parts);
        return NULL;
      }}
      Py_DECREF(s);
    }}''')
    out.append(f'''    sep = PyUnicode_FromString(", ");
    if (sep == NULL) {{
        Py_DECREF(parts);
        return NULL;
    }}
    joined = PyUnicode_Join(sep, parts);
    Py_DECREF(sep);
    Py_DECREF(parts);
    if (joined == NULL) return NULL;
    res = PyUnicode_FromFormat("{tname}(%U)", joined);
    Py_DECREF(joined);
    return res;
}}

static PyTypeObject {pytype} = {{
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "{info["module"]}.{tname}",
    .tp_basicsize = sizeof(f2py_dt_object),
    .tp_dealloc = {prefix}_tp_dealloc,
    .tp_repr = {prefix}_tp_repr,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Fortran derived type {info["module"]}::{tname}",
    .tp_getset = {prefix}_getset,
    .tp_init = {prefix}_tp_init,
    .tp_new = {prefix}_tp_new,
}};
''')
    return '\n'.join(out)


def c_types(types):
    """C definitions of the Python classes for the derived types."""
    return ''.join(_c_type(info) for info in types.values())


def _c_forwards(infos):
    """File-scope declarations.  Routine wrappers are emitted first."""
    lines = [
        ('static int f2py_dt_unwrap(PyObject *, PyTypeObject *, '
         'const char *, void **, const char *);'),
    ]
    for info in infos:
        lines.append(f"static PyTypeObject {info['pytype']};")
    return '\n'.join(lines) + '\n'


def shared_c():
    """C definitions shared by every derived-type class in a module."""
    return _SHARED_C


def c_init(module_name, types):
    """Initialization of the Python classes of one Fortran module."""
    out = []
    for info in types.values():
        out.append(
            '{\n'
            f'  PyObject *f2py_fmod = PyDict_GetItemString(d, "{module_name}");\n'
            f'  if (PyType_Ready(&{info["pytype"]}) < 0) return -1;\n'
            '  if (f2py_fmod != NULL && PyObject_SetAttrString(\n'
            f'          f2py_fmod, "{info["name"]}",\n'
            f'          (PyObject *)&{info["pytype"]}) < 0) return -1;\n'
            f'  if (PyDict_GetItemString(d, "{info["name"]}") == NULL &&\n'
            '      PyDict_SetItemString(\n'
            f'          d, "{info["name"]}",\n'
            f'          (PyObject *)&{info["pytype"]}) < 0)\n'
            '    return -1;\n'
            '}'
        )
    return '\n'.join(out)


__all__ = [
    'c_init', 'c_types', 'describe_module', 'fortran_accessors',
    'has_derived_dummies', 'isderivedhandle', 'prepare_routine',
    'shared_c', 'types_for', 'wrapper_prolog',
]
