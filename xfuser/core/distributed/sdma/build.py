"""Build the SDMA transport (transport.hip) into a shared library; needs hipcc, not a GPU.

Standard library only, so an image build can run it without importing xfuser
(whose dependencies may look for a GPU on import):

    python xfuser/core/distributed/sdma/build.py --out DIR [--offload-arch gfx942,gfx950]

The library, DIR/libxdit_sdma.so, is what XDIT_SDMA_LIB points at. Built into
this directory, transport.py loads it while it matches the source.

Where the KFD thunk is installed as a static library (libhsakmt.a, with its
headers), the library also gets the kernel-issued path (transport.hip): ROCr
keeps its own thunk to itself, so the library links one, against the DRM and
NUMA libraries that ROCr itself loads, so that both thunks drive one DRM
device. Elsewhere it builds without that path.
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

SOURCE = Path(__file__).with_name("transport.hip")
LIB_NAME = "libxdit_sdma.so"
# What `build` compiles for by default.
BUILD_ARCHS = ("gfx942", "gfx950")
# The libraries the thunk needs, as ROCr names its own (bundled or the system's).
_THUNK_NEEDS = ("drm_amdgpu", "drm", "numa")


def source_hash() -> str:
    return hashlib.sha1(SOURCE.read_bytes()).hexdigest()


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


def build(out_dir, archs) -> Path:
    """Compile the transport for `archs` (e.g. ["gfx942", "gfx950"]) into out_dir/LIB_NAME."""
    hipcc = find_hipcc()
    if not Path(hipcc).exists():
        raise RuntimeError(
            "the SDMA transport needs hipcc to build. Build it where hipcc is available with `python "
            f"{Path(__file__)} --out DIR` and set XDIT_SDMA_LIB=DIR/{LIB_NAME}"
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    so = out / LIB_NAME
    tmp = so.with_suffix(f".{os.getpid()}.tmp")
    arch_flags = [f"--offload-arch={a}" for a in archs]
    cmd = [hipcc, "-O2", "-shared", "-fPIC", *arch_flags, "-o", str(tmp), str(SOURCE), "-lhsa-runtime64"]
    subprocess.run(cmd + thunk_flags(hipcc), check=True)
    tmp.rename(so)
    (out / (LIB_NAME + ".source-sha1")).write_text(source_hash() + "\n")
    return so


def main(argv=None, prog=None) -> None:
    parser = argparse.ArgumentParser(prog=prog, description=f"compile the SDMA transport into DIR/{LIB_NAME}")
    parser.add_argument("--out", required=True, metavar="DIR")
    parser.add_argument("--offload-arch", default=",".join(BUILD_ARCHS), help="comma-separated GPU architectures")
    args = parser.parse_args(argv)
    print(build(args.out, [a for a in args.offload_arch.split(",") if a]))


if __name__ == "__main__":
    main()
