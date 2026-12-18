"""Build the SDMA transport (transport.hip) into a shared library; needs hipcc, not a GPU.

Standard library only, so an image build can run it without importing xfuser
(whose dependencies may look for a GPU on import):

    python xfuser/core/distributed/sdma/build.py --out DIR [--offload-arch gfx942,gfx950]

The library, DIR/libxdit_sdma.so, is what XDIT_SDMA_LIB points at. Built into
this directory, transport.py loads it while it matches the source and the compiler
options. The same run builds the output unpack for per-token FP8 linears
(unpack_fp8.hip, gfx950 only) into DIR/libxdit_sdma_unpack_fp8.so, which
unpack_fp8.py loads from this directory on the same terms. Either library is
otherwise built on first use and cached (`library`).

Where the KFD thunk is installed as a static library (libhsakmt.a, with its
headers), the library also gets the kernel-issued path (transport.hip): ROCr
keeps its own thunk to itself, so the library links one, against the DRM and
NUMA libraries that ROCr itself loads, so that both thunks drive one DRM
device. Elsewhere it builds without that path.
"""

import argparse
import fcntl
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

SOURCE = Path(__file__).with_name("transport.hip")
LIB_NAME = "libxdit_sdma.so"
OPTIONS = ("-O2",)
# What `build` compiles for by default.
BUILD_ARCHS = ("gfx942", "gfx950")
UNPACK_FP8_SOURCE = Path(__file__).with_name("unpack_fp8.hip")
UNPACK_FP8_LIB_NAME = "libxdit_sdma_unpack_fp8.so"
# Denormals flushed to zero, as AITER compiles its quantization: the FP8 codes depend on it.
UNPACK_FP8_OPTIONS = ("-O3", "-fgpu-flush-denormals-to-zero")
# It writes gfx950's FP8 format (float8_e4m3fn) with AITER's clamp for it.
UNPACK_FP8_ARCHS = ("gfx950",)
# The libraries the thunk needs, as ROCr names its own (bundled or the system's).
_THUNK_NEEDS = ("drm_amdgpu", "drm", "numa")


def source_hash(source: Path, options) -> str:
    """What a library built from `source` with the compiler `options` is stamped with."""
    return hashlib.sha1(source.read_bytes() + " ".join(options).encode()).hexdigest()


def thunk_flags(hipcc: str) -> list:
    """Compiler and linker flags that build the kernel-issued path in, or [] where it cannot be."""
    roots = [os.environ.get("ROCM_PATH"), Path(hipcc).parent.parent, "/opt/rocm"]
    for root in (Path(r) for r in roots if r):
        thunk, runtime = root / "lib" / "libhsakmt.a", root / "lib" / "libhsa-runtime64.so"
        if thunk.is_file() and runtime.exists() and (root / "include" / "hsakmt" / "hsakmt.h").is_file():
            break
    else:
        return []
    ldd = shutil.which("ldd")
    if ldd is None:
        return []
    listed = subprocess.run([ldd, str(runtime)], capture_output=True, text=True).stdout
    # Libraries by name: hipcc takes a path to one for a source file.
    flags = ["-DXDIT_SDMA_THUNK=1", f"-L{thunk.parent}", f"-l:{thunk.name}", f"-Wl,--exclude-libs,{thunk.name}"]
    for need in _THUNK_NEEDS:
        found = re.search(rf"^\s*(\S*{need}\.so\S*) => (\S+)", listed, re.MULTILINE)
        if found is None:
            return []
        directory = str(Path(found.group(2)).parent)
        flags += [f"-l:{found.group(1)}"]
        if f"-L{directory}" not in flags:
            flags += [f"-L{directory}", f"-Wl,-rpath,{directory}"]
    return flags


def find_hipcc() -> str:
    """hipcc on PATH, else where ROCM_PATH (or /opt/rocm) would have it."""
    return shutil.which("hipcc") or str(Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "bin" / "hipcc")


def _hipcc(missing: str) -> str:
    hipcc = find_hipcc()
    if not Path(hipcc).exists():
        raise RuntimeError(missing)
    return hipcc


def _compile(hipcc: str, source: Path, lib_name: str, out_dir, options, archs, libraries=()) -> Path:
    """Compile `source` with `options` for `archs` into out_dir/lib_name, stamped with the source and
    options it was built from."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    so = out / lib_name
    tmp = so.with_suffix(f".{os.getpid()}.tmp")
    arch_flags = [f"--offload-arch={a}" for a in archs]
    command = [hipcc, *options, *arch_flags, "-shared", "-fPIC", "-o", str(tmp), str(source), *libraries]
    subprocess.run(command, check=True)
    tmp.rename(so)
    (out / (lib_name + ".source-sha1")).write_text(source_hash(source, options) + "\n")
    return so


def build(out_dir, archs) -> Path:
    """Compile the transport for `archs` (e.g. ["gfx942", "gfx950"]) into out_dir/LIB_NAME."""
    hipcc = _hipcc(
        "the SDMA transport needs hipcc to build. Build it where hipcc is available with `python "
        f"{Path(__file__)} --out DIR` and set XDIT_SDMA_LIB=DIR/{LIB_NAME}"
    )
    return _compile(hipcc, SOURCE, LIB_NAME, out_dir, OPTIONS, archs, ["-lhsa-runtime64", *thunk_flags(hipcc)])


def build_unpack_fp8(out_dir, archs) -> Path:
    """Compile the output unpack for per-token FP8 linears for `archs` into out_dir/UNPACK_FP8_LIB_NAME."""
    hipcc = _hipcc(
        f"{UNPACK_FP8_SOURCE.name} needs hipcc to build. Build it where hipcc is available with `python "
        f"{Path(__file__)} --out {UNPACK_FP8_SOURCE.parent}`"
    )
    return _compile(hipcc, UNPACK_FP8_SOURCE, UNPACK_FP8_LIB_NAME, out_dir, UNPACK_FP8_OPTIONS, archs)


def library(source: Path, lib_name: str, options, compile, arch: str, hip_version: str) -> Path:
    """`lib_name` built from `source` with the compiler `options`: the one built into this directory
    from the current source and options (`main`), else one `compile(directory, [arch])` builds on
    first use, cached by source, options, arch and HIP version under XDIT_CACHE_DIR (default
    ~/.cache/xfuser)."""
    packaged = source.with_name(lib_name)
    stamp = source.with_name(lib_name + ".source-sha1")
    built_from = source_hash(source, options)
    if packaged.is_file() and stamp.is_file() and stamp.read_text().strip() == built_from:
        return packaged
    key = hashlib.sha1(f"{built_from} {arch} {hip_version}".encode()).hexdigest()[:12]
    cache = Path(os.environ.get("XDIT_CACHE_DIR", Path.home() / ".cache" / "xfuser")) / f"sdma_{key}"
    so = cache / lib_name
    if not so.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with open(cache / "build.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not so.exists():
                compile(cache, [arch])
    return so


def main(argv=None, prog=None) -> None:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=f"compile the SDMA transport into DIR/{LIB_NAME}, and on gfx950 DIR/{UNPACK_FP8_LIB_NAME}",
    )
    parser.add_argument("--out", required=True, metavar="DIR")
    parser.add_argument("--offload-arch", default=",".join(BUILD_ARCHS), help="comma-separated GPU architectures")
    args = parser.parse_args(argv)
    archs = [a for a in args.offload_arch.split(",") if a]
    print(build(args.out, archs))
    unpack_archs = [a for a in archs if a in UNPACK_FP8_ARCHS]
    if unpack_archs:
        print(build_unpack_fp8(args.out, unpack_archs))


if __name__ == "__main__":
    main()
