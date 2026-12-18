"""Which SDMA library build.py loads or builds, and which libraries an image build compiles."""

from pathlib import Path

import pytest

from xfuser.core.distributed.sdma import build


# Two option sets that build different code from one source.
_OPTIONS = ("-O3",)
_FLUSHED = ("-O3", "-fgpu-flush-denormals-to-zero")


def _library(tmp_path, monkeypatch, arch="gfx950", options=_OPTIONS):
    """`build.library` for a source in tmp_path, recording each compile; returns (path, compiles)."""
    monkeypatch.setenv("XDIT_CACHE_DIR", str(tmp_path / "cache"))
    compiles = []

    def compile_into(out_dir, archs):
        compiles.append((out_dir, archs))
        (out_dir / "lib.so").write_bytes(b"")

    return build.library(tmp_path / "src" / "kernel.hip", "lib.so", options, compile_into, arch, "7.18"), compiles


def test_a_library_is_built_once_per_source_options_and_arch(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "kernel.hip").write_text("one")
    first, compiles = _library(tmp_path, monkeypatch)
    assert compiles == [(first.parent, ["gfx950"])]
    assert _library(tmp_path, monkeypatch) == (first, [])
    other_arch, compiles = _library(tmp_path, monkeypatch, "gfx942")
    assert other_arch != first and compiles == [(other_arch.parent, ["gfx942"])]
    other_options, compiles = _library(tmp_path, monkeypatch, options=_FLUSHED)
    assert other_options not in (first, other_arch) and compiles == [(other_options.parent, ["gfx950"])]
    (tmp_path / "src" / "kernel.hip").write_text("two")
    changed, compiles = _library(tmp_path, monkeypatch)
    assert changed not in (first, other_arch, other_options) and compiles == [(changed.parent, ["gfx950"])]


@pytest.mark.parametrize(
    ("edited", "options", "packaged"), [(False, _OPTIONS, True), (True, _OPTIONS, False), (False, _FLUSHED, False)]
)
def test_a_packaged_library_is_loaded_while_its_source_and_options_are_unchanged(
    tmp_path, monkeypatch, edited, options, packaged
):
    src = tmp_path / "src"
    src.mkdir()
    source = src / "kernel.hip"
    source.write_text("one")

    def hipcc(command, check):
        Path(command[command.index("-o") + 1]).write_bytes(b"")

    # As an image build leaves it, with _OPTIONS.
    monkeypatch.setattr(build.subprocess, "run", hipcc)
    build._compile("hipcc", source, "lib.so", src, _OPTIONS, ["gfx950"])
    if edited:
        source.write_text("two")
    path, compiles = _library(tmp_path, monkeypatch, options=options)
    assert (path == src / "lib.so") == packaged
    assert len(compiles) == (not packaged)


@pytest.mark.parametrize(
    ("archs", "unpack_archs"),
    [("gfx942,gfx950", ["gfx950"]), ("gfx950", ["gfx950"]), ("gfx942", None)],
)
def test_an_image_build_compiles_the_fp8_unpack_for_gfx950_only(tmp_path, monkeypatch, archs, unpack_archs):
    built = {}
    monkeypatch.setattr(build, "build", lambda out, archs: built.setdefault("transport", archs))
    monkeypatch.setattr(build, "build_unpack_fp8", lambda out, archs: built.setdefault("unpack", archs))
    build.main(["--out", str(tmp_path), "--offload-arch", archs])
    assert built == {"transport": archs.split(","), **({"unpack": unpack_archs} if unpack_archs else {})}
