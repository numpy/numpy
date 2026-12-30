import sys

import pytest

import numpy as np
from numpy.f2py import capi_maps, crackfortran, f2py2e
from numpy.f2py.crackfortran import _selected_int_kind_func as selected_int_kind

from . import util


@pytest.mark.slow
class TestKind(util.F2PyTest):
    sources = [util.getpath("tests", "src", "kind", "foo.f90")]

    @pytest.mark.skipif(sys.maxsize < 2 ** 31 + 1,
                        reason="Fails for 32 bit machines")
    def test_int(self):
        """Test `int` kind_func for integers up to 10**40."""
        selectedintkind = self.module.selectedintkind

        for i in range(40):
            assert selectedintkind(i) == selected_int_kind(
                i
            ), f"selectedintkind({i}): expected {selected_int_kind(i)!r} but got {selectedintkind(i)!r}"

    def test_real(self):
        kind = self.module.selectedrealkind
        for i in range(16):
            assert kind(i) > 0
        assert kind(200) < 0 and all(kind(i) != 0 for i in range(32, 40))

    def test_boundary(self):
        a2, a6, a15, c6, s15 = self.module.kinds()
        assert a2.dtype == a6.dtype == np.float32 and float(a2[0]) == 1.5
        assert a15.dtype == np.float64 and a15.tolist() == [1.5, 0.0] and s15 == 1.5
        assert c6.dtype == np.complex64 and c6[0] == np.complex64(1.5 - 1.5j)
        got = self.module.kindmod.mod_add()
        assert got.dtype == np.float64 and got.tolist() == [2.0, 2.0]
        assert self.module.kindmod.cell.dtype == np.float64
        self.module.kindmod.cell = np.float64(3)
        assert float(self.module.kindmod.cell) == 3.0
        x = np.array(1.5)
        self.module.apply(lambda v: v + 10, x)
        assert float(x) == 11.5 and self.module.cadd(0.5) == 1.5
        assert self.module.mixvalued(3, 1.5) == 4.5


@pytest.mark.slow
@pytest.mark.skipif(np.finfo(np.longdouble).precision <= 15,
                    reason="long double has no extra digits")
class TestKindWide(util.F2PyTest):
    sources = [util.getpath("tests", "src", "kind", "wide.f90")]

    def test_wide(self):
        got = self.module.wide()
        assert got.dtype == np.longdouble and got[1] != np.float64(got[1])


@pytest.mark.slow
class TestKindMap(util.F2PyTest):
    sources = [util.getpath("tests", "src", "kindmap", "mapped.f90"),
               util.getpath("tests", "src", "kindmap", ".f2py_f2cmap")]

    def test_override(self, tmp_path):
        got = self.module.mapped()
        assert got.dtype == np.float64 and got.tolist() == [1.0, 1.0]
        assert self.module.mappedf(1.0) == 1.0
        src = tmp_path / 's.f90'
        src.write_text(
            'subroutine s(x, z, u)\n'
            'integer, parameter :: real64=4, HP=8, wp=SELECTED_REAL_KIND(P=15)\n'
            'real(real64) :: x\ncomplex(HP) :: z\nreal(wp) :: u\nend\n'
            'subroutine t(w)\n'
            'integer, parameter :: real64=selected_real_kind(15)\n'
            'real(real64) :: w\nend\n'
            'subroutine a(x, n)\n'
            'integer, parameter :: dp=real64, ip=int64\n'
            'real(dp) :: x\ninteger(ip) :: n\nend\n'
            'subroutine b(x, y)\n'
            'integer, parameter :: wp=c_double, real64=c_long_double\n'
            'real(wp) :: x\nreal(real64) :: y\nend\n'
            'module hm\ninteger, parameter :: WP=selected_real_kind(15)\n'
            'contains\nsubroutine h1(x)\n'
            'integer, parameter :: wp=4\nreal(WP) :: x\nend\nend\n'
            'module pm\ninteger, parameter :: wp=selected_real_kind(15)\n'
            'contains\nreal(wp) function f(x) result(y)\nend\n'
            'real(kind=SELECTED_REAL_KIND(P=15)) function up(x)\n'
            'end\nend module\n')
        fmap = tmp_path / 'm'

        def check(var, kind, ctype, f90=''):
            assert var['kindselector']['kind'] == kind
            assert capi_maps.getctype(var) == ctype
            if f90:
                assert var['kindselector'].get('f90kind') == f90

        try:
            saved, crackfortran.dolowercase = crackfortran.dolowercase, 0
            capi_maps.load_f2cmap_file(str(self.sources[1]))
            block = crackfortran.crackfortran([str(self.sources[0])])[0]
            check(block['vars']['x'], 'hp', 'double')
            fmap.write_text('dict(complex=dict(hp="complex_float"))\n')
            capi_maps.load_f2cmap_file(str(fmap))
            v = crackfortran.crackfortran([str(src)])[0]['vars']
            assert v['x']['kindselector']['kind'] == '4'
            assert v['u']['kindselector']['kind'] == 'selected_real_kind(15)'
            check(v['z'], 'hp', 'complex_float')
            fmap.write_text('dict(real=dict(wp="float", real64="double"))\n')
            capi_maps.load_f2cmap_file(str(fmap))
            blocks = crackfortran.crackfortran([str(src)])
            body = {b['name']: b for b in blocks[-1]['body']}
            check(body['f']['vars']['y'], 'wp', 'float', 'selected_real_kind(15)')
            check(body['up']['vars']['up'], 'selected_real_kind(15)', 'f2py_real_p15')
            check(blocks[1]['vars']['w'], 'real64', 'double')
            a = blocks[2]['vars']
            check(a['x'], 'real64', 'double')
            check(a['n'], 'int64', 'long_long')
            check(blocks[3]['vars']['x'], 'wp', 'float', 'c_double')
            check(blocks[3]['vars']['y'], 'real64', 'double', 'c_long_double')
            check(blocks[4]['body'][0]['vars']['x'], 'wp', 'float', '4')
            pre = 'integer,parameter::dp=selected_real_kind(15)'
            for spec in (
                    f'subroutine c(x)\n{pre},hp=dp+0,xp=hp+1\nreal(xp)::x\nend\n',
                    f'subroutine c(x)\n{pre}\nreal(kind=DP+0)::x\nend\n',
                    f'subroutine c(x)\n{pre}\nreal(kind=max(dp,8))::x\nend\n',
                    (f'module hm5\n{pre}\ncontains\nsubroutine h(x)\n'
                    'real(kind=dp+0)::x\nend\nend\n'),
                    ('subroutine u(x)\nuse um5\nreal(hp)::x\nend\n'
                    f'program reg\nmodule um5\n{pre},hp=dp+0\nend\nend\n')):
                src.write_text(spec)
                with pytest.raises(ValueError, match='selected_real_kind'):
                    crackfortran.crackfortran([str(src)])
            fmap.write_text('dict(real={"dp+0": "double"})\n')
            capi_maps.load_f2cmap_file(str(fmap))
            src.write_text(f'subroutine m(x)\n{pre}\nreal(kind=dp+0)::x\nend\n')
            got = crackfortran.crackfortran([str(src)])
            check(got[0]['vars']['x'], 'dp+0', 'double')
        finally:
            crackfortran.dolowercase = saved
            capi_maps.load_f2cmap_file(str(tmp_path / 'missing'))


def test_wrapper_file(tmp_path):
    src = tmp_path / 's.f90'
    src.write_text('subroutine s(a)\nreal(kind=selected_real_kind(15))::a\nend\n'
                   'subroutine t(a)\nreal(kind=selected_real_kind(15)),value::a\nend\n')
    f2py2e.run_main([str(src), '-m', 's', '--build-dir', str(tmp_path)])
    got = (tmp_path / 's-f2pywrappers.f').read_text()
    assert 'f2pywraps' in got and 'f2py_srk_storage_check' in got
    assert not (tmp_path / 's-f2pywrappers2.f90').exists()
