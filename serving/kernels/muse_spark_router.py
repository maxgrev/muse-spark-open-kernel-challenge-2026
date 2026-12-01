# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# The CUDA source beside this file is MIT (Nathen Fernandes); see its header.
"""Muse Spark's router GEMM on SM90 for 9 to 256 tokens, in one launch (muse_spark_router.cu).

Stock's MuseSpark1xRouter.forward_split2 (m > 8) runs two cuBLAS GEMMs on the BF16 hi / lo split of the FP32 weight
and adds them: 13-17 µs on H200 against 1.8 µs of bytes, and it sits on the MoE block's critical path (the side
stream it runs on finishes after the pooler: results/batch/router-h200-1). This module computes the same products
with FP32 sums in one cluster kernel. Up to 8 tokens stock runs a TF32 GEMM instead; that path stays stock's.
"""

from __future__ import annotations

import os

import torch

E, K = 256, 8192
# (BN, S, ST, SW, RED, PIPE), as v078 tuned them on the kernel track's judge; 3 is 0 with 8-CTA clusters
CONFIGS = ((32, 16, 4, 1, 2, 1), (32, 8, 4, 0, 2, 1), (64, 4, 8, 1, 2, 3), (32, 8, 4, 1, 2, 1))
MIN_M, MAX_M = 9, 256
_EXT = None


def config_for(m: int) -> int:
    return 0 if m <= 32 else 1 if m <= 128 else 2


def rows_of(cfg: int) -> int:
    bn, _, _, sw, _, _ = CONFIGS[cfg]
    return 64 if sw else bn


def extension():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "muse_spark_router.cu")) as f:
            cuda = f.read()
        _EXT = load_inline(
            "muse_spark_router",
            cpp_sources="#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
            "int rr_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n",
            cuda_sources=cuda,
            functions=["rr_launch"],
            no_implicit_headers=True,
            with_pytorch_error_handling=False,
            verbose=False,
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
        )
    return _EXT


@torch.no_grad()
def pack(w: torch.Tensor, nr: int) -> torch.Tensor:
    """The FP32 weight [256, 8192] as the kernel reads it: per group of nr experts and 64-K block, the hi tile then the
    lo tile (nr rows of 64 BF16 each), as a [rows, 64] BF16 tensor (a permutation of the split's values)."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    return torch.stack([p.view(E // nr, nr, K // 64, 64).permute(0, 2, 1, 3) for p in (hi, lo)], dim=2).contiguous().view(-1, 64)


def forward(packed: dict, x: torch.Tensor, cfg: int | None = None) -> torch.Tensor:
    """Router logits [m, 256] FP32 for x [m, 8192] BF16 (contiguous, 16-byte aligned); packed: {rows: pack(w, rows)}."""
    m = x.shape[0]
    cfg = config_for(m) if cfg is None else cfg
    out = torch.empty((m, E), dtype=torch.float32, device=x.device)
    rc = extension().rr_launch(cfg, packed[rows_of(cfg)].data_ptr(), x.data_ptr(), out.data_ptr(), m,
                               torch.cuda.current_stream().cuda_stream, 0)
    if rc:
        raise RuntimeError(f"Muse router kernel failed: config {cfg}, rc {rc}")
    return out
