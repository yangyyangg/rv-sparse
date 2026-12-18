# Copyright (C) 2026 rv-sparse contributors
#
# SPDX-License-Identifier: GPL-3.0-only
#
# This file is part of rv-sparse.
"""Times rvsparse_torch.spgemm against torch.sparse.mm on random CSR inputs.

    python bench.py [--n 4096] [--density 0.001] [--repeats 10]

Each strategy available in this build is timed, and every result is checked
against torch.sparse.mm before it is reported. Timings include the wrapper's
index conversion and structure analysis, i.e. what a caller of the op pays.
"""

import argparse
import statistics
import time

import torch

import rvsparse_torch as rvsp


def rand_csr(n, density, seed):
    g = torch.Generator().manual_seed(seed)
    nnz = max(1, int(n * n * density))
    idx = torch.randint(0, n, (2, nnz), generator=g)
    vals = torch.rand(nnz, generator=g)
    return torch.sparse_coo_tensor(idx, vals, (n, n)).coalesce().to_sparse_csr()


def median_time(fn, repeats):
    fn()  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--density", type=float, default=0.001)
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args()

    torch.set_num_threads(1)  # rv-sparse kernels are single-threaded
    a = rand_csr(args.n, args.density, 1)
    b = rand_csr(args.n, args.density, 2)
    ref = torch.sparse.mm(a, b)

    print(f"rv-sparse {rvsp.version()}, torch {torch.__version__}, "
          f"n={args.n}, nnz(A)={a._nnz()}, nnz(B)={b._nnz()}, "
          f"nnz(C)={ref._nnz()}, 1 thread")

    t_ref = median_time(lambda: torch.sparse.mm(a, b), args.repeats)
    print(f"  {'torch.sparse.mm':<20} {t_ref * 1e3:9.3f} ms")

    for algo in rvsp.available_algos():
        c = rvsp.spgemm(a, b, algo)
        torch.testing.assert_close(c.to_dense(), ref.to_dense(),
                                   rtol=1e-4, atol=1e-5)
        t = median_time(lambda: rvsp.spgemm(a, b, algo), args.repeats)
        print(f"  {'rvsparse/' + algo:<20} {t * 1e3:9.3f} ms  "
              f"({t_ref / t:.2f}x vs torch)")


if __name__ == "__main__":
    main()
