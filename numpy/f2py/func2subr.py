"""

Rules for building C/API module with f2py2e.

Copyright 1999 -- 2011 Pearu Peterson all rights reserved.
Copyright 2011 -- present NumPy Developers.
Permission to use, modify, and distribute this software is given under the
terms of the NumPy License.

NO WARRANTY IS EXPRESSED OR IMPLIED.  USE AT YOUR OWN RISK.
"""
import copy

from ._isocbind import isoc_kindmap
from ._isofenv import isof_kindmap
from .auxfuncs import (
    boundary,
    getfortranname,
    isexternal,
    isfunction,
    isfunction_wrap,
    isintent_in,
    isintent_out,
    islogicalfunction,
    ismoduleroutine,
    isscalar,
    issubroutine,
    issubroutine_wrap,
    outmess,
    show,
    storage_checks,
    wraps_deferred_kind,
)


def var2fixfortran(vars, a, fa=None, f90mode=None):
    if fa is None:
        fa = a
    if a not in vars:
        show(vars)
        outmess(f'var2fixfortran: No definition for argument "{a}".\n')
        return ''
    if 'typespec' not in vars[a]:
        show(vars[a])
        outmess(f'var2fixfortran: No typespec for argument "{a}".\n')
        return ''
    vardef = vars[a]['typespec']
    if vardef == 'type' and 'typename' in vars[a]:
        vardef = f"{vardef}({vars[a]['typename']})"
    selector = {}
    lk = ''
    if 'kindselector' in vars[a]:
        selector = vars[a]['kindselector']
        lk = 'kind'
    elif 'charselector' in vars[a]:
        selector = vars[a]['charselector']
        lk = 'len'
    if lk == 'kind' and 'f90kind' in selector:
        selector = {**selector, 'kind': selector['f90kind']}
    if '*' in selector:
        if f90mode:
            if selector['*'] in ['*', ':', '(*)']:
                vardef = f'{vardef}(len=*)'
            else:
                vardef = f"{vardef}({lk}={selector['*']})"
        elif selector['*'] in ['*', ':']:
            vardef = f"{vardef}*({selector['*']})"
        else:
            vardef = f"{vardef}*{selector['*']}"
    elif 'len' in selector:
        vardef = f"{vardef}(len={selector['len']}"
        if 'kind' in selector:
            vardef = f"{vardef},kind={selector['kind']})"
        else:
            vardef = f'{vardef})'
    elif 'kind' in selector:
        vardef = f"{vardef}(kind={selector['kind']})"

    vardef = f'{vardef} {fa}'
    if 'dimension' in vars[a]:
        vardef = f"{vardef}({','.join(vars[a]['dimension'])})"
    return vardef

def useiso_c_binding(rout):
    for value in rout['vars'].values():
        kind_value = value.get('kindselector', {}).get('kind')
        kind_value = (value.get('kindselector') or {}).get('f90kind') or kind_value
        if kind_value in isoc_kindmap:
            return True
    return bool(rout.get('_srk'))


def _srk_plan(rout):
    return {} if not rout.get('_srk_here') else rout.setdefault(
        '_srk', {name: spec for name in rout.get('args', ())
                 if (spec := wraps_deferred_kind(rout.get('vars', {}).get(name, {})))})


def _decl(vars, name, plan, f90mode, fa=None, bound=False):
    if name in plan and (bound or fa is None):
        sel = {**vars[name]['kindselector'], 'kind': boundary(plan[name])[0]}
        vars = {name: {**vars[name], 'kindselector': sel}}
    return var2fixfortran(vars, name, fa=fa, f90mode=f90mode)


def _emit_plan(add, vars, plan, f90mode, skip, stage):
    seen = set()
    for name, spec in plan.items():
        pname, _, expr = boundary(spec)
        if stage == 'param':
            if pname not in seen:
                seen.add(pname)
                add(f'integer, parameter :: {pname} = {expr}')
            continue
        if name in skip:
            continue
        if stage == 'local':
            add(var2fixfortran(vars, name, fa=f'f2py_{name}', f90mode=f90mode))
            continue
        intent = vars[name].get('intent', [])
        pure_in = 'in' in intent and 'out' not in intent and 'inout' not in intent
        cast = 'cmplx' if spec[0] == 'complex' else 'real'
        if stage == 'in':
            add(f'f2py_{name} = {cast}({name}, kind={spec[3]})')
        elif stage == 'out' and not pure_in:
            add(f'{name} = {cast}(f2py_{name}, kind={pname})')

def useiso_fortran_env(rout):
    useisof = False
    for value in rout['vars'].values():
        kind_value = value.get('kindselector', {}).get('kind')
        kind_value = (value.get('kindselector') or {}).get('f90kind') or kind_value
        if kind_value in isof_kindmap:
            return True
    return useisof

def _iso_fortran_env_use(rout, need_interface):
    if not useiso_fortran_env(rout):
        return None
    if not need_interface or not rout.get('use'):
        return 'use iso_fortran_env'

    declared = {
        var.get('kindselector', {}).get('kind')
        for var in rout['vars'].values()
    }
    kinds = isof_kindmap.keys() & declared
    if any(str(kind).lower() in isof_kindmap for kind in declared - kinds):
        return 'use iso_fortran_env'
    provided = {
        name.lower()
        for module, imports in rout['use'].items() if '__user__' not in module
        for name in imports.get('map', {})
    }
    if kinds.isdisjoint(provided):
        return 'use iso_fortran_env'
    missing = kinds - provided
    if missing:
        return f"use iso_fortran_env, only: {', '.join(sorted(missing))}"
    return None

def createfuncwrapper(rout, signature=0):
    assert isfunction(rout)
    plan = _srk_plan(rout)

    extra_args = []
    vars = rout['vars']
    for a in rout['args']:
        v = rout['vars'][a]
        for i, d in enumerate(v.get('dimension', [])):
            if d == ':':
                dn = f'f2py_{a}_d{i}'
                dv = {'typespec': 'integer', 'intent': ['hide']}
                dv['='] = f'shape({a}, {i})'
                extra_args.append(dn)
                vars[dn] = dv
                v['dimension'][i] = dn
    rout['args'].extend(extra_args)
    need_interface = bool(extra_args)

    ret = ['']

    def add(line, ret=ret):
        ret[0] = f'{ret[0]}\n      {line}'
    name = rout['name']
    fortranname = getfortranname(rout)
    f90mode = ismoduleroutine(rout)
    newname = f'{name}f2pywrap'

    if newname not in vars:
        vars[newname] = vars[name]
        args = [newname] + rout['args'][1:]
    else:
        args = [newname] + rout['args']

    l_tmpl = var2fixfortran(vars, name, '@@@NAME@@@', f90mode)
    if l_tmpl[:13] == 'character*(*)':
        if f90mode:
            l_tmpl = 'character(len=10)' + l_tmpl[13:]
        else:
            l_tmpl = 'character*10' + l_tmpl[13:]
        charselect = vars[name]['charselector']
        if charselect.get('*', '') == '(*)':
            charselect['*'] = '10'

    l1 = (_decl(vars, name, plan, f90mode, fa=newname, bound=True) if name in plan
          else l_tmpl.replace('@@@NAME@@@', newname))
    rl = None

    useisoc = useiso_c_binding(rout)
    iso_use = _iso_fortran_env_use(rout, need_interface)
    sargs = ', '.join(args)
    if f90mode:
        # gh-23598 fix warning
        # Essentially, this gets called again with modules where the name of the
        # function is added to the arguments, which is not required, and removed
        sargs = sargs.replace(f"{name}, ", '')
        args = [arg for arg in args if arg != name]
        rout['args'] = args
        add(f"subroutine f2pywrap_{rout['modulename']}_{name} ({sargs})")
        if not signature:
            add(f"use {rout['modulename']}, only : {fortranname}")
        if useisoc:
            add('use iso_c_binding')
        if iso_use:
            add(iso_use)
    else:
        add(f'subroutine f2pywrap{name} ({sargs})')
        if useisoc:
            add('use iso_c_binding')
        if iso_use:
            add(iso_use)
        if not need_interface:
            add(f'external {fortranname}')
            rl = l_tmpl.replace('@@@NAME@@@', '') + ' ' + fortranname

    if need_interface:
        for line in rout['saved_interface'].split('\n'):
            if line.lstrip().startswith('use ') and '__user__' not in line:
                add(line)
    _emit_plan(add, vars, plan, f90mode, set(), 'param')

    args = args[1:]
    dumped_args = []
    for a in args:
        if isexternal(vars[a]):
            add(f'external {a}')
            dumped_args.append(a)
    for a in args:
        if a in dumped_args:
            continue
        if isscalar(vars[a]):
            add(_decl(vars, a, plan, f90mode))
            dumped_args.append(a)
    for a in args:
        if a in dumped_args:
            continue
        if isintent_in(vars[a]):
            add(_decl(vars, a, plan, f90mode))
            dumped_args.append(a)
    for a in args:
        if a in dumped_args:
            continue
        add(_decl(vars, a, plan, f90mode))

    add(l1)
    if rl is not None:
        add(rl)

    if need_interface:
        if f90mode:
            # f90 module already defines needed interface
            pass
        else:
            add('interface')
            add(rout['saved_interface'].lstrip())
            add('end interface')

    skip = {name}
    call = ', '.join(f'f2py_{a}' if a in plan and a not in skip else a
                     for a in args if a not in extra_args)

    if not signature:
        _emit_plan(add, vars, plan, f90mode, skip, 'local')
        _emit_plan(add, vars, plan, f90mode, skip, 'in')
        if islogicalfunction(rout):
            add(f'{newname} = .not.(.not.{fortranname}({call}))')
        elif name in plan:
            cast = 'cmplx' if plan[name][0] == 'complex' else 'real'
            add(f'{newname} = {cast}({fortranname}({call}), '
                f'kind={boundary(plan[name])[0]})')
        else:
            add(f'{newname} = {fortranname}({call})')
        _emit_plan(add, vars, plan, f90mode, skip, 'out')
    if f90mode:
        add(f"end subroutine f2pywrap_{rout['modulename']}_{name}")
    else:
        add('end')
    return ret[0]


def createsubrwrapper(rout, signature=0):
    assert issubroutine(rout)
    plan = _srk_plan(rout)

    extra_args = []
    vars = rout['vars']
    for a in rout['args']:
        v = rout['vars'][a]
        for i, d in enumerate(v.get('dimension', [])):
            if d == ':':
                dn = f'f2py_{a}_d{i}'
                dv = {'typespec': 'integer', 'intent': ['hide']}
                dv['='] = f'shape({a}, {i})'
                extra_args.append(dn)
                vars[dn] = dv
                v['dimension'][i] = dn
    rout['args'].extend(extra_args)
    need_interface = bool(extra_args)

    ret = ['']

    def add(line, ret=ret):
        ret[0] = f'{ret[0]}\n      {line}'
    name = rout['name']
    fortranname = getfortranname(rout)
    f90mode = ismoduleroutine(rout)

    args = rout['args']

    useisoc = useiso_c_binding(rout)
    iso_use = _iso_fortran_env_use(rout, need_interface)
    sargs = ', '.join(args)
    if f90mode:
        add(f"subroutine f2pywrap_{rout['modulename']}_{name} ({sargs})")
        if useisoc:
            add('use iso_c_binding')
        if iso_use:
            add(iso_use)
        if not signature:
            add(f"use {rout['modulename']}, only : {fortranname}")
    else:
        add(f'subroutine f2pywrap{name} ({sargs})')
        if useisoc:
            add('use iso_c_binding')
        if iso_use:
            add(iso_use)
        if not need_interface:
            add(f'external {fortranname}')

    if need_interface:
        for line in rout['saved_interface'].split('\n'):
            if line.lstrip().startswith('use ') and '__user__' not in line:
                add(line)
    _emit_plan(add, vars, plan, f90mode, set(), 'param')

    dumped_args = []
    for a in args:
        if isexternal(vars[a]):
            add(f'external {a}')
            dumped_args.append(a)
    for a in args:
        if a in dumped_args:
            continue
        if isscalar(vars[a]):
            add(_decl(vars, a, plan, f90mode))
            dumped_args.append(a)
    for a in args:
        if a in dumped_args:
            continue
        add(_decl(vars, a, plan, f90mode))

    if need_interface:
        if f90mode:
            # f90 module already defines needed interface
            pass
        else:
            add('interface')
            for line in rout['saved_interface'].split('\n'):
                if line.lstrip().startswith('use ') and '__user__' in line:
                    continue
                add(line)
            add('end interface')

    call = ', '.join(f'f2py_{a}' if a in plan else a
                     for a in args if a not in extra_args)

    if not signature:
        _emit_plan(add, vars, plan, f90mode, set(), 'local')
        _emit_plan(add, vars, plan, f90mode, set(), 'in')
        add(f'call {fortranname}({call})')
        _emit_plan(add, vars, plan, f90mode, set(), 'out')
    if f90mode:
        add(f"end subroutine f2pywrap_{rout['modulename']}_{name}")
    else:
        add('end')
    return ret[0]


def storage_check_source():
    specs = list(storage_checks)
    storage_checks.clear()
    if not specs:
        return ''
    lines = ['subroutine f2py_srk_storage_check()', 'use iso_c_binding']
    _emit_plan(lines.append, {}, dict(enumerate(specs)), True, set(), 'param')
    for i, spec in enumerate(specs):
        pname, cast = boundary(spec)[0], 'complex' if spec[0] == 'complex' else 'real'
        lines.append(f'{cast}(kind={spec[3]}) :: o{i}')
        lines.append(f'{cast}(kind={pname}) :: b{i}')
        lines.append(f'integer, parameter :: z{i} = 1 / merge(1, 0, '
                     f'storage_size(o{i}) == storage_size(b{i}))')
    lines.append('end')
    return '\n'.join(f'      {line}' for line in lines)


def assubr(rout):
    if isfunction_wrap(rout):
        fortranname = getfortranname(rout)
        name = rout['name']
        outmess('\t\tCreating wrapper for Fortran function '
                f'"{name}"("{fortranname}")...\n')
        rout = copy.copy(rout)
        fname = name
        rname = fname
        if 'result' in rout:
            rname = rout['result']
            rout['vars'][fname] = rout['vars'][rname]
        fvar = rout['vars'][fname]
        if not isintent_out(fvar):
            if 'intent' not in fvar:
                fvar['intent'] = []
            fvar['intent'].append('out')
            flag = 1
            for i in fvar['intent']:
                if i.startswith('out='):
                    flag = 0
                    break
            if flag:
                fvar['intent'].append(f'out={rname}')
        rout['args'][:] = [fname] + rout['args']
        return rout, createfuncwrapper(rout)
    if issubroutine_wrap(rout):
        fortranname = getfortranname(rout)
        name = rout['name']
        outmess('\t\tCreating wrapper for Fortran subroutine '
                f'"{name}"("{fortranname}")...\n')
        rout = copy.copy(rout)
        return rout, createsubrwrapper(rout)
    if rout.get('_srk_here'):
        for name in (*rout.get('args', []), rout.get('result', rout.get('name'))):
            var = (rout.get('vars') or {}).get(name)
            if var and wraps_deferred_kind(var):
                var['f2py_raw'] = 1
    return rout, ''
