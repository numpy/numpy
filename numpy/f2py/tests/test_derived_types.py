import math
import subprocess
import sys

import pytest

from numpy.f2py.crackfortran import crack2fortran, crackfortran

from . import util


@pytest.mark.slow
class TestDerivedTypes(util.F2PyTest):
    sources = [
        util.getpath("tests", "src", "derived_types", "simple_derived.f90"),
        util.getpath("tests", "src", "derived_types", "free_nudge.f90"),
    ]

    def test_bindc_components(self):
        mod = self.module.simple_derived
        c = mod.cartesian(1.0, 2.0, 3.0)
        assert isinstance(c, mod.cartesian)
        assert (c.x, c.y, c.z) == (1.0, 2.0, 3.0)
        assert c.n == 3
        c.y = -0.0
        assert c.y == 0.0
        assert math.copysign(1.0, c.y) == -1.0
        c.x = float("nan")
        ident = id(c)
        mod.unit_move(c)
        assert id(c) == ident
        assert math.isnan(c.x)
        assert c.y == 0.0

    def test_opaque_components(self):
        mod = self.module.simple_derived
        p = mod.point(x=3.0, y=4.0, c=1.0 + 2.0j, k=7)
        assert not hasattr(p, "hidden")
        assert p.ok is True
        assert p.c == 1.0 + 2.0j
        assert p.k == 7
        assert mod.plen(p) == pytest.approx(5.0)
        ident = id(p)
        mod.pmove(p, 1.0)
        assert id(p) == ident
        assert p.x == 4.0
        assert p.ok is False
        mod.add_iz(p, 3, 1.0 + 1.0j)
        assert p.k == 10
        assert p.c == pytest.approx(2.0 + 3.0j)
        assert mod.mix(p, 0.5) == pytest.approx(4.5)

    def test_optional_dummy(self):
        mod = self.module.simple_derived
        p = mod.point(x=1.0)
        s = mod.point(x=3.0)
        mod.maybe(p, s)
        assert p.x == 4.0
        mod.maybe(p)
        assert p.x == 14.0
        mod.maybe(p, None)
        assert p.x == 24.0

    def test_pointer_and_value_dummies(self):
        mod = self.module.simple_derived
        p = mod.point(x=1.0)
        q = mod.point(x=5.0)
        mod.aim(p, q)
        assert p.x == 5.0
        assert q.x == 5.0
        mod.shift_copy(p, q)
        assert p.x == 105.0
        assert q.x == 5.0

    def test_unspecified_intent(self):
        mod = self.module.simple_derived
        p = mod.point(k=4)
        mod.touch(p)
        assert p.k == 5

    def test_wrong_type(self):
        mod = self.module.simple_derived
        with pytest.raises(TypeError):
            mod.unit_move(mod.point())

    def test_free_procedure(self):
        mod = self.module
        p = mod.simple_derived.point(x=1.5)
        mod.nudge(p, 2.5)
        assert p.x == pytest.approx(4.0)
        assert mod.px(p) == pytest.approx(4.0)

    def test_free_optional(self):
        mod = self.module
        p = mod.simple_derived.point(x=1.0)
        # f2py keeps optional arguments at the end of the Python signature.
        mod.nudge_opt(2.0, p)
        assert p.x == pytest.approx(3.0)
        mod.nudge_opt(2.0, None)
        mod.nudge_opt(2.0)
        assert p.x == pytest.approx(3.0)

    def test_integer_overflow(self):
        c = self.module.simple_derived.cartesian()
        c.n = 2**31 - 1
        assert c.n == 2**31 - 1
        c.n = -(2**31)
        assert c.n == -(2**31)
        with pytest.raises(OverflowError):
            c.n = 2**31
        with pytest.raises(OverflowError):
            c.n = -(2**31) - 1

    def test_contains_and_skipped_constructs(self, tmp_path):
        # class() does not compile with flang 18, so this only generates.
        source = tmp_path / "skipped.f90"
        source.write_text(
            "module with_class\n"
            "  implicit none\n"
            "  type :: counter\n"
            "    integer :: n = 0\n"
            "  contains\n"
            "    procedure :: bump\n"
            "  end type counter\n"
            "  type :: note\n"
            "    character(len=4) :: word\n"
            "  end type note\n"
            "contains\n"
            "  subroutine bump(self)\n"
            "    class(counter), intent(inout) :: self\n"
            "    self%n = self%n + 1\n"
            "  end subroutine bump\n"
            "  subroutine keep(p)\n"
            "    type(counter), intent(inout) :: p\n"
            "    p%n = p%n + 1\n"
            "  end subroutine keep\n"
            "  subroutine read_note(n)\n"
            "    type(note), intent(in) :: n\n"
            "  end subroutine read_note\n"
            "end module with_class\n"
            "module with_common\n"
            "  implicit none\n"
            "  type :: box\n"
            "    integer :: n\n"
            "  end type box\n"
            "  integer :: shared\n"
            "  common /blk/ shared\n"
            "end module with_common\n"
            "subroutine take_box(b)\n"
            "  use with_common, only: box\n"
            "  implicit none\n"
            "  type(box), intent(inout) :: b\n"
            "  b%n = b%n + 1\n"
            "end subroutine take_box\n"
            "module secs\n"
            "  private\n"
            "  public :: poke\n"
            "  type :: counter\n"
            "    integer :: n\n"
            "  end type\n"
            "contains\n"
            "  subroutine poke(b)\n"
            "    type(counter) :: b\n"
            "  end subroutine\n"
            "end module\n"
        )
        proc = subprocess.run(
            [sys.executable, "-m", "numpy.f2py", "-m", "skipped",
             str(source)],
            cwd=tmp_path, capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, proc.stderr
        out = proc.stdout
        assert "skipping subroutine bump" in out
        assert "skipping subroutine keep" not in out
        assert "component word" in out
        assert "skipping subroutine read_note" in out
        assert "common block" in out
        assert "skipping take_box" in out
        assert "skipping subroutine poke" in out

    def test_private_components_and_cross_module(self):
        box = self.module.hidden_box
        assert not hasattr(box, "secret")
        shown = box.shown(n=2)
        assert shown.n == 2
        box.reveal(shown)
        assert shown.n == 3
        locker = self.module.lockers.locker()
        assert locker.shown == 1
        assert not hasattr(locker, "hidden")
        self.module.lockers.open_locker(locker)
        assert locker.shown == 2
        wide = self.module.early_pub.wide(n=1)
        assert not hasattr(self.module.early_pub, "quiet")
        self.module.early_pub.widen(wide)
        assert wide.n == 2
        point = self.module.simple_derived.point(x=1.0)
        self.module.user_mod.cross_nudge(point, 2.0)
        assert point.x == pytest.approx(3.0)
        src = util.getpath("tests", "src", "derived_types", "simple_derived.f90")
        text = crack2fortran(crackfortran([str(src)]))
        assert "type, private :: secret" in text
        assert "type, private :: shown" not in text


@pytest.mark.slow
class TestDerivedTypeNames(util.F2PyTest):
    sources = [
        util.getpath("tests", "src", "derived_types", "derived_names.f90"),
    ]

    def test_long_and_colliding_names(self):
        mod = self.module.reaction_path_model
        a = mod.saddle_search_options()
        assert a.maximum_curvature_tolerance == 0.125
        a.maximum_curvature_tolerance = 0.25
        assert a.maximum_curvature_tolerance == 0.25
        mod.bump_long(a)
        assert a.maximum_curvature_tolerance == 0.5

        a = self.module.alpha_beta.gamma()
        b = self.module.alpha.beta_gamma()
        assert type(a) is not type(b)
        assert (a.x, b.x) == (11, 22)
        a.x = 33
        assert b.x == 22
        b.x = 44
        assert (a.x, b.x) == (33, 44)

    def test_maximum_component_and_obj_type(self):
        field = "component_" + "x" * 53
        mod = self.module.f2py_dt_m0
        obj = mod.obj()
        assert getattr(obj, field) == 73
        setattr(obj, field, 74)
        assert getattr(obj, field) == 74
        mod.touch_obj(obj)
        assert getattr(obj, field) == 75


def test_generated_name_registry():
    from numpy.f2py.derived_type_rules import _allocate_symbols

    def catalog():
        return {
            "alpha_beta": {
                "gamma": {"components": [{"name": "z"}, {"name": "a"}]},
            },
            "alpha": {
                "beta_gamma": {"components": [{"name": "x"}]},
            },
        }

    a = catalog()
    b = dict(reversed(list(catalog().items())))
    _allocate_symbols(a, set(), "example")
    _allocate_symbols(b, set(), "example")
    assert a == b
    a0 = a["alpha"]["beta_gamma"]
    a1 = a["alpha_beta"]["gamma"]
    assert a0["prefix"] != a1["prefix"]
    assert a0["pytype"] != a1["pytype"]
    assert len(a0["wrapper_module"]) <= 63
    assert len(a0["prefix"] + "_get_" + a0["components"][0]["symbol"]) <= 63
    assert [c["symbol"] for c in a1["components"]] == ["c0", "c1"]

    c = catalog()
    _allocate_symbols(c, {a0["wrapper_module"].upper()}, "example")
    assert c["alpha"]["beta_gamma"]["wrapper_module"] != a0["wrapper_module"]

    d = catalog()
    _allocate_symbols(d, set(), "different_extension")
    assert d["alpha"]["beta_gamma"]["prefix"] != a0["prefix"]
    assert d["alpha"]["beta_gamma"]["wrapper_module"] != a0["wrapper_module"]


def test_wrapper_prolog_long_arg_and_alias():
    from numpy.f2py.derived_type_rules import wrapper_prolog

    long_arg = "arg_" + "x" * 59
    info = {
        "module": "mod",
        "name": "c_ptr",
        "local_type": "f2py_dt_local0",
    }
    rout = {
        "name": "step",
        "args": [long_arg, "f2py_dt_h0"],
        "vars": {
            long_arg: {"typespec": "type", "f2py_dt": info},
            "f2py_dt_h0": {"typespec": "integer"},
        },
    }
    uses, locals_, prolog, actuals = wrapper_prolog(rout, rout["args"])
    assert uses == ["use mod, only : f2py_dt_local0 => c_ptr"]
    local = actuals[long_arg]
    assert len(local) <= 63
    assert local != "f2py_dt_h0"
    assert locals_ == [f"type(f2py_dt_local0), pointer :: {local}"]
    assert prolog == [f"call c_f_pointer({long_arg}, {local})"]
