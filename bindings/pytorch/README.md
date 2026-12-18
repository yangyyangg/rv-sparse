# PyTorch bindings (prototype)

`torch.ops.rvsparse.spgemm_csr` computes `C = A @ B` for `torch.sparse_csr`
FP32 CPU tensors with rv-sparse. It is registered with `torch.library` under the
`SparseCsrCPU` dispatch key, so it takes and returns ordinary PyTorch sparse
CSR tensors.

```python
import torch
import rvsparse_torch as rvsp

A = torch.rand(512, 512).mul_(torch.rand(512, 512) < 0.01).to_sparse_csr()
C = rvsp.spgemm(A, A, algo="adaptive")   # or torch.ops.rvsparse.spgemm_csr(A, A, 3)

rvsp.available_algos()   # x86: ['scalar']; rv64gcv: ['scalar', 'rvv', 'contig', 'adaptive']
```

## Build and test

Importing `rvsparse_torch` compiles the library with `-fPIC` and JIT-builds the
operator with `torch.utils.cpp_extension` (needs a C/C++ compiler and `ninja`).
Products are cached in `~/.cache/rvsparse_torch` (override with
`RVSP_BUILD_DIR`).

```bash
pip install torch pytest ninja
cd bindings/pytorch
python -m pytest tests
python bench.py --n 4096 --density 0.002
```

On a `riscv64` host the library is built with `-march=rv64gcv -mabi=lp64d`,
which enables the RVV strategies. Set `RVSP_CFLAGS` to choose other flags.

`torch.utils.cpp_extension` does not quote paths when it links, so neither the
Python environment nor `RVSP_BUILD_DIR` may contain spaces.

## Behaviour

* Inputs: 2-D `torch.sparse_csr`, `float32`, CPU, with sorted, unique column
  indices in each row (what `to_sparse_csr()` produces). int32 and int64 index
  tensors are accepted. Non-canonical input is rejected, not silently miscomputed.
* Output: canonical `torch.sparse_csr`, `float32`, int32 indices.
* Zero-sized and all-zero operands return an empty result without calling the
  library, which requires positive dimensions and non-null arrays.
* Requesting a strategy this build lacks (for example `rvv` on x86) raises
  `RuntimeError` naming `set_algo`.

## Status and next steps

Tested: `tests/test_spgemm.py` checks every available strategy against
`torch.sparse.mm`, plus the edge cases above. The library's own RVV kernels
pass `make test` under QEMU at VLEN 128, 256 and 512. The operator itself has so
far only run on x86 (scalar strategy). Running it with the RVV strategies needs
a PyTorch build on a RISC-V board.

Not done yet:

* Autograd. The op has no backward. For `C = A @ B`, `dA = dC @ Bᵀ` (masked
  to A's sparsity) and `dB = Aᵀ @ dC`, both of which are SpGEMMs themselves.
* Dispatch from `torch.sparse.mm` / `aten::mm` on RISC-V, so that existing
  models (e.g. GNN layers) use rv-sparse without code changes.
* Descriptor reuse across calls with an unchanged sparsity pattern, which the
  library supports and which matters for repeated GNN propagation steps.
* Packaging as a wheel instead of JIT compilation.
