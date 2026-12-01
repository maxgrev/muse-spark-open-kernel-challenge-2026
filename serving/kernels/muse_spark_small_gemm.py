# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# The CUDA source beside this file (muse_spark_small_gemm.cu) is MIT, Copyright (c) 2026 Nathen Fernandes; see its header.
"""y = x @ w^T in BF16 for decode and verify steps on SM90, in one cluster launch (muse_spark_small_gemm.cu).

The router kernel (muse_spark_router.cu) reads its 8.4 MB in 4.0 µs past a CUDA graph's fixed cost on H200, where
cuBLAS takes 7.0 µs for Patch G's pooler slice of the same size (results/batch/router-h200-2). This is that kernel
with one BF16 weight and a BF16 output, for any n and k that are multiples of 64 (k also of 64 times the cluster).
Development copy: the bench picks the configs.
"""

from __future__ import annotations

import os

import torch

# (BN, S, ST, PIPE): BN tokens a CTA (wgmma's N), S CTAs a cluster splitting K, ST ring stages, PIPE bit 0 one group
# in flight, bit 1 a producer warpgroup
CONFIGS = ((32, 16, 4, 1), (32, 8, 4, 1), (32, 4, 4, 1), (32, 2, 6, 1), (32, 1, 4, 1), (64, 8, 4, 1), (64, 4, 8, 3),
           (64, 2, 8, 3), (64, 1, 6, 1), (16, 16, 4, 1), (16, 8, 4, 1), (8, 16, 4, 1), (8, 8, 4, 1), (16, 4, 4, 1),
           (16, 2, 6, 1), (16, 1, 4, 1),
           # 16-25: for 64-256 tokens, sized so the grid fits in one wave (two CTAs a SM where the ring allows)
           (64, 2, 4, 1), (64, 1, 4, 1), (128, 2, 3, 1), (128, 4, 3, 1), (128, 1, 4, 1), (64, 4, 4, 1), (128, 8, 3, 1),
           (256, 1, 3, 1), (32, 2, 4, 1), (256, 2, 2, 1))
_EXT = None


def extension():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "muse_spark_small_gemm.cu")) as f:
            cuda = f.read()
        _EXT = load_inline(
            "muse_spark_small_gemm",
            cpp_sources="#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
            "int sg_launch(int,int64_t,int,int,int,int64_t,int,int64_t,int,int,int64_t,int,int);\n"
            "int sgn_launch(int,int64_t,int,int,int,int64_t,int,int64_t,int,float,int64_t,int,int,int64_t);\n",
            cuda_sources=cuda,
            functions=["sg_launch", "sgn_launch"],
            no_implicit_headers=True,
            with_pytorch_error_handling=False,
            verbose=False,
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
        )
    return _EXT


def fits(cfg: int, m: int, n: int, k: int) -> bool:
    bn, s, _, _ = CONFIGS[cfg]
    return n % 64 == 0 and k % (64 * s) == 0 and m >= 1


def ctas(cfg: int, m: int, n: int) -> int:
    bn, s, _, _ = CONFIGS[cfg]
    return n // 64 * s * -(-m // bn)


def forward(x: torch.Tensor, w: torch.Tensor, cfg: int, out: torch.Tensor | None = None, pdl: bool = False) -> torch.Tensor:
    """x [m, k] and w [n, k] BF16 with unit stride in k and 16-byte aligned rows; returns y [m, n] BF16. pdl: launch
    with programmatic stream serialization (the weights' first stages load while the previous kernel ends)."""
    m, k = x.shape
    n = w.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = extension().sg_launch(cfg, w.data_ptr(), n, k, w.stride(0), x.data_ptr(), x.stride(0), out.data_ptr(),
                               out.stride(0), m, torch.cuda.current_stream().cuda_stream, 0, int(pdl))
    if rc:
        raise RuntimeError(f"small GEMM failed: config {cfg}, m {m}, n {n}, k {k}, rc {rc}")
    return out


def query(cfg: int, what: int) -> int:
    """1: clusters that fit at once; 2: registers * 1000 + local bytes."""
    return extension().sg_launch(cfg, 0, 64 * CONFIGS[cfg][1], 64 * CONFIGS[cfg][1], 64, 0, 64, 0, 64, 1, 0, what, 0)


# the norm-gate o GEMM: (BN, S, ST), ids as in the .cu's sgn_launch
NG_CONFIGS = ((8, 2, 6), (16, 2, 6), (32, 2, 6), (16, 1, 4), (32, 1, 4), (8, 1, 4))


def ng_forward(x: torch.Tensor, g: torch.Tensor, eps: float, w: torch.Tensor, cfg: int) -> torch.Tensor:
    """Muse's o-gate step folded into the o GEMM: (rms_norm(x per 128-wide head) * sigmoid(g)) @ w^T, the norm-gate
    as stock's norm_gate kernel forms it below 133 tokens. x [m, k], g [m, k] (row stride free), w [n, k], BF16."""
    m, k = x.shape
    n = w.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = extension().sgn_launch(cfg, w.data_ptr(), n, k, w.stride(0), x.data_ptr(), x.stride(0), g.data_ptr(), g.stride(0),
                                float(eps), out.data_ptr(), n, m, torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"norm-gate GEMM failed: config {cfg}, m {m}, n {n}, k {k}, rc {rc}")
    return out
