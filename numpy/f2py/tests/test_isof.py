import subprocess
import sys

import pytest

import numpy as np
from numpy.f2py.func2subr import _iso_fortran_env_use
from numpy.testing import assert_allclose

from . import util


@pytest.mark.slow
class TestIOSF(util.F2PyTest):
    sources = [
        util.getpath('tests', 'src', 'isofenv', 'isoftests.f90'),
    ]

    def test_f_real64(self):
        out = self.module.foddity.f_add(1.0, 2.0)
        exp_out = 3
        assert out == exp_out

    def test_f_addf(self):
        out = self.module.foddity.f_addf(1.0, 2.0)
        exp_out = 3
        assert out == exp_out

    def test_wat(self):
        out = self.module.foddity.wat(1, 2)
        exp_out = 8
        assert out == exp_out

    def test_f_add_int64(self):
        out = self.module.foddity.f_add_int64(2**32, 2**32)
        exp_out = 2 ** 33
        assert out == exp_out

    def test_f_add_int16_arr(self):
        args = np.arange(6, dtype=np.int16)
        out = self.module.foddity.f_add_int16_arr(args[:3], args[3:])
        exp_out = args[:3] + args[3:]
        assert_allclose(out, exp_out)
        assert exp_out.dtype == out.dtype

    def test_f_add_int8_arr(self):
        args = np.arange(6, dtype=np.int8)
        out = self.module.foddity.f_add_int8_arr(args[:3], args[3:])
        exp_out = args[:3] + args[3:]
        assert_allclose(out, exp_out)
        assert exp_out.dtype == out.dtype

    def test_f_add_arr(self):
        args = np.arange(6, dtype=np.int64)
        out = self.module.foddity.add_arr(args[:3], args[3:])
        exp_out = args[:3] + args[3:]
        assert_allclose(out, exp_out)
        assert out.dtype == exp_out.dtype


@pytest.mark.slow
class TestKindImports(util.F2PyTest):
    sources = [
        util.getpath('tests', 'src', 'isofenv', 'kind_imports.f90'),
        util.getpath('tests', 'src', 'f2cmap', '.f2py_f2cmap'),
    ]

    def test_integer_prefix(self):
        assert self.module.kind_imports.count_values([1.0, 2.0]) == 2

    def test_custom(self):
        # gh-33903
        assert self.module.sum_custom([1.0, 2**-30]) == 1.0 + 2**-30

    @pytest.mark.parametrize(
        'name', ['sum_standard', 'sum_mixed', 'sum_mixed_rename']
    )
    def test_standard_and_mixed(self, name):
        total = getattr(self.module.kind_imports, name)
        assert total([1.25, 2.125], 2**33) == 2**33 + 3.375


@pytest.mark.parametrize('kinds', [('real64', 'INT64'), ('real64', 'int64', 'INT64')])
def test_unresolved_kind_preserves_import(kinds):
    rout = {
        'use': {'kinds': {'map': {'real64': 'real64'}}},
        'vars': {k: {'kindselector': {'kind': k}} for k in kinds},
    }
    assert _iso_fortran_env_use(rout, need_interface=True) == 'use iso_fortran_env'


@pytest.mark.slow
def test_preserve_host_kinds(tmp_path):
    if not util.has_fortran_compiler():
        pytest.skip("No Fortran compiler available")
    source = tmp_path / 'host.f90'
    source.write_text("""
    module host
      use iso_fortran_env, only: real64, int32
      implicit none
    contains
      subroutine length(x, n)
        use iso_fortran_env, only: real64
        real(real64), intent(in) :: x(:)
        integer(INT32), intent(out) :: n
        n = size(x)
      end subroutine length
    end module host
    """)
    name = util.get_temp_module_name()
    subprocess.run(
        [sys.executable, '-m', 'numpy.f2py', '--freethreading-compatible',
         '-m', name, str(source)],
        cwd=tmp_path,
        check=True,
    )
    sources = [source, tmp_path / f'{name}module.c',
               tmp_path / f'{name}-f2pywrappers2.f90']
    mod = util.build_meson(sources, module_name=name, build_dir=tmp_path)
    assert mod.host.length([1.0, 2.0, 3.0]) == 3
