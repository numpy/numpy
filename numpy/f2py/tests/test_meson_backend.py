import pytest

from numpy.f2py._backends._meson import _prepare_objects, _prepare_sources

from . import util


def _write_fortran(path):
    path.write_bytes(b"      subroutine hello()\n      end subroutine hello\n")
    return path


def test_prepare_sources_in_build_dir(tmp_path):
    source = _write_fortran(tmp_path / "hello.f90")
    assert _prepare_sources("hello", [source], tmp_path) == ["hello.f90"]
    assert source.read_bytes() == (
        b"      subroutine hello()\n      end subroutine hello\n"
    )


def test_prepare_sources_relative_and_symlink_build_dir(tmp_path, monkeypatch):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source = _write_fortran(source_dir / "hello.f90")
    build_link = tmp_path / "build_link"
    build_link.symlink_to(source_dir, target_is_directory=True)

    monkeypatch.chdir(source_dir)
    assert _prepare_sources("hello", ["hello.f90"], ".") == ["hello.f90"]
    assert _prepare_sources("hello", [source], build_link) == ["hello.f90"]


def test_prepare_sources_with_symlink_to_source(tmp_path):
    external = tmp_path / "external" / "hello.f90"
    external.parent.mkdir()
    _write_fortran(external)
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    link = build_dir / "hello.f90"
    link.symlink_to(external)

    assert _prepare_sources("hello", [external], build_dir) == ["hello.f90"]
    assert link.is_symlink()


def test_prepare_sources_keeps_generated_sources_in_build_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module_c = tmp_path / "hellomodule.c"
    wrapper = tmp_path / "hello-f2pywrappers.f"
    module_c.write_bytes(b"generated module")
    wrapper.write_bytes(b"generated wrapper")

    result = _prepare_sources("hello", [], tmp_path)
    assert result == ["hellomodule.c", "hello-f2pywrappers.f"]
    assert module_c.read_bytes() == b"generated module"
    assert wrapper.read_bytes() == b"generated wrapper"


def test_prepare_sources_copies_outside_sources(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    build = tmp_path / "build"
    source = _write_fortran(tmp_path / "hello.f90")
    pyf = tmp_path / "hello.pyf"
    pyf.write_bytes(b"python module hello")
    generated = work / "hellomodule.c"
    generated.write_bytes(b"generated module")
    monkeypatch.chdir(work)

    result = _prepare_sources("hello", [source, pyf], build)
    assert result == ["hello.f90", "hellomodule.c"]
    assert (build / "hello.f90").read_bytes() == source.read_bytes()
    assert (build / "hellomodule.c").read_bytes() == b"generated module"
    assert not generated.exists()


def test_prepare_objects_in_build_dir(tmp_path):
    obj = tmp_path / "hello.o"
    obj.write_bytes(b"object")
    _prepare_objects("hello", [obj], tmp_path)
    assert obj.read_bytes() == b"object"


def test_prepare_objects_relative_and_symlink(tmp_path, monkeypatch):
    obj = tmp_path / "hello.o"
    obj.write_bytes(b"object")
    build_link = tmp_path / "build_link"
    build_link.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    _prepare_objects("hello", ["hello.o"], ".")
    _prepare_objects("hello", [obj], build_link)
    assert obj.read_bytes() == b"object"


@pytest.mark.slow
class TestBuildInSourceDirectory(util.F2PyTest):
    sources = [
        util.getpath(
            "tests", "src", "modules", "gh26920", "two_mods_with_one_public_routine.f90"
        )
    ]
    only = ["mod1_func1"]
    options = ["--build-dir", "."]

    def test_build(self):
        pass
