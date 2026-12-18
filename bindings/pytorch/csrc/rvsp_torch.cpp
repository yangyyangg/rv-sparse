/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * This file is part of rv-sparse.
 *
 * PyTorch operator for CSR SpGEMM backed by rv-sparse.
 *
 *     torch.ops.rvsparse.spgemm_csr(A, B, algo) -> C
 *
 * A and B are torch.sparse_csr FP32 CPU tensors. C is returned as a
 * torch.sparse_csr tensor with int32 indices.
 */

#include <ATen/ATen.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>

#include "rv_sparse.h"

namespace
{

    void check_status(rvsp_status_t status, const char *what)
    {
        TORCH_CHECK(status == RVSP_SUCCESS, "rvsparse: ", what, " failed: ",
                    rvsp_status_to_string(status));
    }

    /* Owns a descriptor for the duration of one call. */
    struct DescrGuard
    {
        rvsp_spgemm_descr_t d = nullptr;
        ~DescrGuard() { rvsp_spgemm_descr_destroy(d); }
    };

    /* Index and value tensors of one operand, kept alive while the library
     * reads them. */
    struct CsrView
    {
        at::Tensor row_ptr;
        at::Tensor col_idx;
        at::Tensor values;
        rvsp_csr_matrix_t m{};
    };

    void check_operand(const at::Tensor &t, const char *name)
    {
        TORCH_CHECK(t.layout() == at::kSparseCsr, "rvsparse: ", name,
                    " must be a sparse CSR tensor, got layout ", t.layout());
        TORCH_CHECK(t.device().is_cpu(), "rvsparse: ", name,
                    " must be on CPU");
        TORCH_CHECK(t.dim() == 2, "rvsparse: ", name,
                    " must be 2-D (batched CSR is not supported)");
        TORCH_CHECK(t.dense_dim() == 0, "rvsparse: ", name,
                    " must not have dense dimensions");
        TORCH_CHECK(t.scalar_type() == at::kFloat, "rvsparse: ", name,
                    " must be float32, got ", t.scalar_type());

        constexpr int64_t max_i32 = std::numeric_limits<int32_t>::max();
        TORCH_CHECK(t.size(0) <= max_i32 && t.size(1) <= max_i32 &&
                        t._nnz() <= max_i32,
                    "rvsparse: ", name, " exceeds int32 index range");
    }

    /* rv-sparse assumes canonical CSR: strictly increasing column indices
     * within each row. rvsp_csr_validate() does not check ordering, so do it
     * here rather than return a silently wrong result. */
    void check_canonical(const CsrView &v, const char *name)
    {
        const int32_t *rp = v.row_ptr.data_ptr<int32_t>();
        const int32_t *ci = v.col_idx.data_ptr<int32_t>();

        for (int32_t i = 0; i < v.m.rows; i++)
        {
            for (int32_t k = rp[i] + 1; k < rp[i + 1]; k++)
            {
                TORCH_CHECK(ci[k - 1] < ci[k], "rvsparse: ", name,
                            " is not canonical CSR (row ", i,
                            " has unsorted or duplicate column indices)");
            }
        }
    }

    CsrView make_view(const at::Tensor &t, const char *name)
    {
        CsrView v;
        v.row_ptr = t.crow_indices().to(at::kInt).contiguous();
        v.col_idx = t.col_indices().to(at::kInt).contiguous();
        v.values = t.values().contiguous();

        check_status(rvsp_csr_create(&v.m,
                                     static_cast<int32_t>(t.size(0)),
                                     static_cast<int32_t>(t.size(1)),
                                     static_cast<int32_t>(t._nnz()),
                                     v.row_ptr.data_ptr<int32_t>(),
                                     v.col_idx.data_ptr<int32_t>(),
                                     v.values.data_ptr<float>(),
                                     RVSP_DTYPE_FP32),
                     name);
        check_canonical(v, name);
        return v;
    }

    at::Tensor empty_csr(int64_t rows, int64_t cols)
    {
        auto idx = at::TensorOptions().dtype(at::kInt);
        return at::sparse_csr_tensor(at::zeros({rows + 1}, idx),
                                     at::empty({0}, idx),
                                     at::empty({0}, at::kFloat),
                                     {rows, cols},
                                     at::TensorOptions().dtype(at::kFloat));
    }

    at::Tensor spgemm_csr(const at::Tensor &a, const at::Tensor &b,
                          int64_t algo)
    {
        check_operand(a, "A");
        check_operand(b, "B");
        TORCH_CHECK(a.size(1) == b.size(0),
                    "rvsparse: shape mismatch, A is ", a.sizes(),
                    " and B is ", b.sizes());

        const int64_t m = a.size(0);
        const int64_t n = b.size(1);

        /* rv-sparse rejects zero-sized and zero-nnz operands (it requires
         * non-null arrays and positive dimensions). The product is all zeros
         * in every one of these cases, so return it directly. */
        if (m == 0 || n == 0 || a.size(1) == 0 || a._nnz() == 0 ||
            b._nnz() == 0)
        {
            return empty_csr(m, n);
        }

        CsrView A = make_view(a, "A");
        CsrView B = make_view(b, "B");

        DescrGuard g;
        check_status(rvsp_spgemm_descr_create(&g.d), "descr_create");
        check_status(rvsp_spgemm_set_algo(
                         g.d, static_cast<rvsp_spgemm_algo_t>(algo)),
                     "set_algo");

        size_t ws_bytes = 0;
        int32_t c_nnz = 0;
        check_status(rvsp_spgemm_work_estimation(g.d, &A.m, &B.m, &ws_bytes,
                                                 &c_nnz),
                     "work_estimation");

        if (c_nnz == 0)
        {
            return empty_csr(m, n);
        }

        auto idx = at::TensorOptions().dtype(at::kInt);
        at::Tensor c_row_ptr = at::empty({m + 1}, idx);
        at::Tensor c_col_idx = at::empty({c_nnz}, idx);
        at::Tensor c_values = at::empty({c_nnz}, at::kFloat);
        /* +1 keeps the pointer non-null when no workspace is needed. */
        at::Tensor ws = at::empty({static_cast<int64_t>(ws_bytes) + 1},
                                  at::kByte);

        rvsp_csr_matrix_t C{};
        C.rows = static_cast<int32_t>(m);
        C.cols = static_cast<int32_t>(n);
        C.nnz = c_nnz;
        C.dtype = RVSP_DTYPE_FP32;
        C.format = RVSP_FORMAT_CSR;
        C.row_ptr = c_row_ptr.data_ptr<int32_t>();
        C.col_idx = c_col_idx.data_ptr<int32_t>();
        C.values = c_values.data_ptr<float>();

        check_status(rvsp_spgemm_compute(g.d, &A.m, &B.m, &C, ws.data_ptr()),
                     "compute");

        return at::sparse_csr_tensor(c_row_ptr, c_col_idx, c_values, {m, n},
                                     at::TensorOptions().dtype(at::kFloat));
    }

    /* Whether this build of rv-sparse provides the given accumulation
     * strategy. The RVV strategies exist only in RISC-V Vector builds. */
    bool supports_algo(int64_t algo)
    {
        rvsp_spgemm_descr_t d = nullptr;
        if (rvsp_spgemm_descr_create(&d) != RVSP_SUCCESS)
        {
            return false;
        }
        bool ok = rvsp_spgemm_set_algo(
                      d, static_cast<rvsp_spgemm_algo_t>(algo)) ==
                  RVSP_SUCCESS;
        rvsp_spgemm_descr_destroy(d);
        return ok;
    }

    std::string version() { return rvsp_get_version(); }

} // namespace

TORCH_LIBRARY(rvsparse, m)
{
    m.def("spgemm_csr(Tensor a, Tensor b, int algo=0) -> Tensor");
    m.def("supports_algo(int algo) -> bool", &supports_algo);
    m.def("version() -> str", &version);
}

TORCH_LIBRARY_IMPL(rvsparse, SparseCsrCPU, m)
{
    m.impl("spgemm_csr", &spgemm_csr);
}
