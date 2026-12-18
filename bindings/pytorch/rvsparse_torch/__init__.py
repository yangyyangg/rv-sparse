# Copyright (C) 2026 rv-sparse contributors
#
# SPDX-License-Identifier: GPL-3.0-only
#
# This file is part of rv-sparse.
"""PyTorch bindings for rv-sparse CSR SpGEMM.

Importing this module builds rv-sparse as position-independent code, compiles
the operator with torch.utils.cpp_extension, and registers
``torch.ops.rvsparse.spgemm_csr``.

    import rvsparse_torch
    C = rvsparse_torch.spgemm(A, B, algo="contig")   # A, B: sparse CSR fp32

Environment variables:
    RVSP_CFLAGS      extra C flags for the library, e.g. "-march=rv64gcv".
                     On riscv64 hosts the default is "-march=rv64gcv
                     -mabi=lp64d", which builds the RVV strategies.
    RVSP_BUILD_DIR   where build products go (default: ~/.cache/rvsparse_torch)
"""

from __future__ import annotations

import hashlib
import os
import platform
import shlex
import subprocess
from pathlib import Path

import torch
from torch.utils import cpp_extension

__all__ = ["ALGOS", "available_algos", "spgemm", "version"]

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
_SRC = _REPO / "src"
_INC = _REPO / "include"
_CSRC = _HERE.parent / "csrc" / "rvsp_torch.cpp"

# Must match rvsp_spgemm_algo_t in include/rv_sparse_types.h.
ALGOS = {"default": 0, "scalar": 0, "rvv": 1, "contig": 2, "adaptive": 3}

# Mirrors the Makefile: the legacy prototype has its own main(), and the vector
# kernels only compile when the target enables the V extension.
_EXCLUDED = {"src/matmul/AxBRowIP.c"}
_VECTOR_SRCS = {
    "src/kernels/spgemm/accum_rvv_f32.c",
    "src/kernels/spgemm/accum_contig_f32.c",
    "src/kernels/spgemm/accum_adaptive_f32.c",
}


def _cflags() -> list[str]:
    env = os.environ.get("RVSP_CFLAGS")
    if env is not None:
        return shlex.split(env)
    if platform.machine() == "riscv64":
        return ["-march=rv64gcv", "-mabi=lp64d"]
    return []


def _has_vector(cc: str, flags: list[str]) -> bool:
    out = subprocess.run(
        [cc, *flags, "-dM", "-E", "-x", "c", "/dev/null"],
        capture_output=True, text=True, check=True,
    ).stdout
    return "__riscv_vector" in out


def _build_static_lib(build_dir: Path) -> Path:
    cc = os.environ.get("CC", "cc")
    flags = _cflags()
    vector = _has_vector(cc, flags)

    srcs = []
    for p in sorted(_SRC.rglob("*.c")):
        rel = p.relative_to(_REPO).as_posix()
        if rel in _EXCLUDED or (not vector and rel in _VECTOR_SRCS):
            continue
        srcs.append(p)

    # Name the archive after its inputs so that a change to the library
    # sources or flags also changes the extension's link flags, which is what
    # makes cpp_extension relink the operator.
    h = hashlib.sha256(" ".join([cc, *flags]).encode())
    for p in [*srcs, *sorted(_INC.glob("*.h")), *sorted(_SRC.rglob("*.h")),
              *sorted(_SRC.rglob("*.inc"))]:
        h.update(p.as_posix().encode())
        h.update(p.read_bytes())
    lib = build_dir / f"librvsparse_pic_{h.hexdigest()[:16]}.a"
    if lib.exists():
        return lib

    obj_dir = build_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    objs = []
    for p in srcs:
        obj = obj_dir / (p.relative_to(_SRC).as_posix().replace("/", "__") + ".o")
        subprocess.run(
            [cc, *flags, "-std=c11", "-O3", "-fPIC", "-I", str(_INC),
             "-c", str(p), "-o", str(obj)],
            check=True,
        )
        objs.append(str(obj))

    tmp = lib.with_suffix(".a.tmp")
    tmp.unlink(missing_ok=True)
    subprocess.run(["ar", "rcs", str(tmp), *objs], check=True)
    tmp.replace(lib)
    return lib


def _load() -> None:
    build_dir = Path(os.environ.get(
        "RVSP_BUILD_DIR", Path.home() / ".cache" / "rvsparse_torch"))
    build_dir.mkdir(parents=True, exist_ok=True)
    lib = _build_static_lib(build_dir)
    cpp_extension.load(
        name="rvsparse_torch_ext",
        sources=[str(_CSRC)],
        extra_include_paths=[str(_INC)],
        extra_cflags=["-O3"],
        extra_ldflags=[str(lib)],
        build_directory=str(build_dir),
        is_python_module=False,
        verbose=bool(os.environ.get("RVSP_VERBOSE")),
    )


_load()


def version() -> str:
    """rv-sparse library version."""
    return torch.ops.rvsparse.version()


def available_algos() -> list[str]:
    """Accumulation strategies provided by this build."""
    return [name for name, v in ALGOS.items()
            if name != "default" and torch.ops.rvsparse.supports_algo(v)]


def spgemm(a: torch.Tensor, b: torch.Tensor, algo: str = "default") -> torch.Tensor:
    """C = A @ B for sparse CSR float32 CPU tensors, computed by rv-sparse.

    Returns a sparse CSR tensor with int32 indices. Not differentiable.
    """
    try:
        code = ALGOS[algo]
    except KeyError:
        raise ValueError(
            f"unknown algo {algo!r}, expected one of {sorted(ALGOS)}") from None
    return torch.ops.rvsparse.spgemm_csr(a, b, code)
