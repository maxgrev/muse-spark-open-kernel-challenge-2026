# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
"""One GPU's column slice of Muse Spark's pooler or unpooler at verify sizes on Hopper (muse_spark_slice_gemm.cu).

``slice_gemm(x, w)`` returns ``x @ w.T`` (BF16, FP32 sums) for x [M, K] with 1 <= M <= 64 and a weight slice w [N, K]
with N a multiple of 64 and K a multiple of 512 such that (N / 64) x (K / 512) is 32 to 128 (the pooler and unpooler
slices at TP8: 128), or None when it does not serve the call (the caller then runs stock's dispatcher). Results repeat bit for bit; against cuBLAS only the order of the FP32 sums differs. The split sums run through
distributed shared memory in clusters of K / 512 CTAs, so no state outlives a call.
``prepare(device)`` builds the kernel and its scratch; call it before CUDA graph capture.
"""

from __future__ import annotations

import os

import torch

_CPP = """
#include <pybind11/pybind11.h>
#include <stdint.h>
int64_t sg_scratch_bytes();
int sg_init();
int sg_run(int64_t x, int64_t w, int64_t out, int64_t scratch, int64_t M, int64_t N, int64_t K, int64_t stream);
"""
_EXT = None
_SCRATCH: dict = {}
_DISABLED = False


def supported(device) -> bool:
    return (
        not _DISABLED
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


def _extension():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "muse_spark_slice_gemm.cu")
        with open(path) as f:
            cuda = f.read()
        ext = load_inline(
            "muse_spark_slice_gemm",
            cpp_sources=_CPP,
            cuda_sources=cuda,
            functions=["sg_scratch_bytes", "sg_init", "sg_run"],
            no_implicit_headers=True,
            with_pytorch_error_handling=False,
            verbose=False,
            extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
        )
        if ext.sg_init() != 0:
            raise RuntimeError("Muse slice GEMM: could not set the kernels' shared memory")
        _EXT = ext
    return _EXT


def prepare(device) -> None:
    """Build the kernel and zero its scratch on this device (before capture)."""
    device = torch.device(device)
    if not supported(device):
        return
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _SCRATCH:
        ext = _extension()
        _SCRATCH[index] = torch.zeros(ext.sg_scratch_bytes(), dtype=torch.uint8, device=device)


def slice_gemm(x: torch.Tensor, w: torch.Tensor):
    if not (
        x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.dim() == 2
        and w.dim() == 2
        and x.shape[1] == w.shape[1]
        and 1 <= x.shape[0] <= 64
        and w.shape[0] % 64 == 0
        and w.shape[1] % 512 == 0
        and 32 <= (w.shape[0] // 64) * (w.shape[1] // 512) <= 128
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and x.device == w.device
        and supported(x.device)
    ):
        return None
    index = x.device.index if x.device.index is not None else torch.cuda.current_device()
    scratch = _SCRATCH.get(index)
    if scratch is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # never allocate inside a graph: stock's path serves this call
        prepare(x.device)
        scratch = _SCRATCH[index]
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.bfloat16, device=x.device)
    rc = _extension().sg_run(x.data_ptr(), w.data_ptr(), out.data_ptr(), scratch.data_ptr(), x.shape[0], w.shape[0],
                             w.shape[1], torch.cuda.current_stream(x.device).cuda_stream)
    return out if rc == 0 else None
