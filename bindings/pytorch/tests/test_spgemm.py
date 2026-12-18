# Copyright (C) 2026 rv-sparse contributors
#
# SPDX-License-Identifier: GPL-3.0-only
#
# This file is part of rv-sparse.
"""Checks torch.ops.rvsparse.spgemm_csr against torch.sparse.mm."""

import pytest
import torch

import rvsparse_torch as rvsp

ALGOS = rvsp.available_algos()


def rand_csr(m, n, density, seed):
    g = torch.Generator().manual_seed(seed)
    dense = torch.rand(m, n, generator=g)
    dense = dense * (torch.rand(m, n, generator=g) < density)
    return dense.to_sparse_csr()


def assert_csr_close(c, ref):
    assert c.layout == torch.sparse_csr
    assert c.shape == ref.shape
    torch.testing.assert_close(c.to_dense(), ref.to_dense(),
                               rtol=1e-5, atol=1e-5)


def test_scalar_always_available():
    assert "scalar" in ALGOS


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("m,k,n,density", [
    (1, 1, 1, 1.0),
    (8, 8, 8, 0.5),
    (64, 32, 48, 0.1),       # non-square
    (200, 300, 100, 0.02),
    (17, 1000, 5, 0.3),      # long inner dimension
])
def test_matches_torch(algo, m, k, n, density):
    a = rand_csr(m, k, density, seed=m * 31 + k)
    b = rand_csr(k, n, density, seed=n * 17 + k)
    assert_csr_close(rvsp.spgemm(a, b, algo), torch.sparse.mm(a, b))


@pytest.mark.parametrize("algo", ALGOS)
def test_output_is_canonical(algo):
    a = rand_csr(50, 60, 0.2, seed=1)
    b = rand_csr(60, 40, 0.2, seed=2)
    c = rvsp.spgemm(a, b, algo)
    crow, col = c.crow_indices(), c.col_indices()
    for i in range(c.shape[0]):
        row = col[crow[i]:crow[i + 1]]
        assert torch.all(row[1:] > row[:-1])


@pytest.mark.parametrize("shapes", [
    ((0, 4), (4, 3)),
    ((3, 0), (0, 5)),
    ((3, 4), (4, 0)),
])
def test_zero_sized(shapes):
    a = torch.zeros(shapes[0]).to_sparse_csr()
    b = torch.zeros(shapes[1]).to_sparse_csr()
    c = rvsp.spgemm(a, b)
    assert c.shape == (shapes[0][0], shapes[1][1])
    assert c._nnz() == 0


def test_all_zero_operand():
    a = torch.zeros(5, 6).to_sparse_csr()
    b = rand_csr(6, 7, 0.5, seed=3)
    c = rvsp.spgemm(a, b)
    assert c._nnz() == 0
    assert_csr_close(c, torch.sparse.mm(a, b))


def test_structurally_empty_product():
    # A only touches column 0, B only has entries in row 1: C has no entries.
    a = torch.tensor([[1.0, 0.0], [2.0, 0.0]]).to_sparse_csr()
    b = torch.tensor([[0.0, 0.0], [3.0, 4.0]]).to_sparse_csr()
    c = rvsp.spgemm(a, b)
    assert c._nnz() == 0
    assert_csr_close(c, torch.sparse.mm(a, b))


def test_int64_indices_accepted():
    a = rand_csr(10, 10, 0.3, seed=4)
    assert a.crow_indices().dtype == torch.int64
    assert_csr_close(rvsp.spgemm(a, a), torch.sparse.mm(a, a))


def test_shape_mismatch():
    a = rand_csr(3, 4, 0.5, seed=5)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        rvsp.spgemm(a, a)


def test_rejects_dense():
    with pytest.raises(NotImplementedError):
        rvsp.spgemm(torch.ones(2, 2), torch.ones(2, 2))


def test_rejects_float64():
    a = rand_csr(4, 4, 0.5, seed=6).to(torch.float64)
    with pytest.raises(RuntimeError, match="float32"):
        rvsp.spgemm(a, a)


def test_rejects_unsorted_columns():
    a = torch.sparse_csr_tensor(
        torch.tensor([0, 2]), torch.tensor([1, 0]), torch.tensor([1.0, 2.0]),
        (1, 2), check_invariants=False)
    b = rand_csr(2, 2, 1.0, seed=7)
    with pytest.raises(RuntimeError, match="not canonical"):
        rvsp.spgemm(a, b)


def test_unknown_algo():
    a = rand_csr(2, 2, 1.0, seed=8)
    with pytest.raises(ValueError):
        rvsp.spgemm(a, a, "fastest")


@pytest.mark.skipif("rvv" in ALGOS, reason="RVV build")
def test_rvv_unavailable_reports_error():
    a = rand_csr(2, 2, 1.0, seed=9)
    with pytest.raises(RuntimeError, match="set_algo"):
        rvsp.spgemm(a, a, "rvv")
