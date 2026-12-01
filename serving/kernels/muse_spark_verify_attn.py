# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): new file.
"""Target-verify attention for Muse Spark's full layers on SM90 (muse_spark_verify_attn.cu).

verify_attention() serves one case: 8 query tokens per request, E4M3 q [8B, 16, 64], an E4M3 paged cache of 128-byte
rows (2 KV heads x 64) with page size 1, an int32 page table of token slots, int32 cache_seqlens (context + 8), causal,
no window or a left window (each query sees itself and window_left keys before it, as FA3's window (window_left, 0)),
BF16 out [8B, 16, 64]. It returns None for anything else, and the caller runs FA3. It reads lengths on the
device only, launches a fixed grid and keeps no state between calls, so it is CUDA-graph safe once prepare() has made
the workspace (before capture).
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch

_CPP = """
#include <pybind11/pybind11.h>
#include <stdint.h>
int va_init();
int va_smem();
int va_max_b();
int va_regs(int which);
int64_t va_ws_bytes(int G, int maxb);
int va_run(int64_t q, int64_t k, int64_t v, int64_t pt, int64_t lens, int64_t ws, int64_t out, int64_t pt_stride,
           int B, int G, int charge, int max_len, int maxb, int window, double scl, int64_t stream_);
"""
_FUNCTIONS = ["va_init", "va_smem", "va_max_b", "va_regs", "va_ws_bytes", "va_run"]

# Requests per call served here, by layer kind (the kernel holds up to 64); below them FA3 runs.
MIN_B = int(os.environ.get("SGLANG_MUSE_VERIFY_ATTN_MIN_B", "1"))
MIN_B_SLIDE = int(os.environ.get("SGLANG_MUSE_VERIFY_ATTN_MIN_B_SLIDE", "1"))
MAX_B = 64
# Start charge per request in the flat split, in keys: the cost of a segment's start and its partial.
CHARGE = int(os.environ.get("SGLANG_MUSE_VERIFY_ATTN_CHARGE", "128"))
# CTAs per call, fixed by the request count (graph-safe): full layers two per SM, one per SM for a single request;
# sliding layers (at most 2,055 keys a request) a quarter of the SMs for one request, half for two, one per SM from
# three. Each was the fastest of 16-264 CTAs on an H200 (Nov 12) at 8K-120K contexts.
def _ctas(B: int, sliding: bool, grid_: int, sms: int) -> int:
    if sliding:
        return max(1, min(grid_, sms // 4 if B == 1 else sms // 2 if B == 2 else sms))
    return max(1, min(grid_, sms if B == 1 else grid_))
ENABLED = os.environ.get("SGLANG_MUSE_VERIFY_ATTN", "1") != "0"

_EXT = {}     # by extra nvcc flags: the loaded module
_GRID = {}    # by (flags, device index): CTAs per call
_WS = {}      # by (flags, device index): workspace
_LOG2E = 1.0 / math.log(2.0)


def _source_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "muse_spark_verify_attn.cu")


def extension(flags: tuple = ()):
    """Build (once per process and flag set) and load the CUDA extension."""
    ext = _EXT.get(flags)
    if ext is None:
        from torch.utils.cpp_extension import load_inline

        with open(_source_path()) as f:
            cuda = f.read()
        tag = "".join(ch if ch.isalnum() else "_" for ch in "".join(flags))
        ext = load_inline(
            "muse_spark_verify_attn" + ("_" + tag if tag else ""),
            cpp_sources=_CPP,
            cuda_sources=cuda,
            functions=_FUNCTIONS,
            no_implicit_headers=True,
            with_pytorch_error_handling=False,
            verbose=False,
            extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a", *flags],
        )
        _EXT[flags] = ext
    return ext


def _device_index(device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def grid(device, flags: tuple = ()) -> int:
    key = (flags, _device_index(device))
    g = _GRID.get(key)
    if g is None:
        with torch.cuda.device(device):
            g = extension(flags).va_init()
        if g <= 0:
            raise RuntimeError("Muse verify attention: no CTA fits on this GPU (%d)" % g)
        _GRID[key] = g
    return g


_SMS = {}


def _sms(device) -> int:
    i = _device_index(device)
    n = _SMS.get(i)
    if n is None:
        n = _SMS[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return n


def prepare(device, flags: tuple = ()) -> Optional[torch.Tensor]:
    """Make the workspace for this device; call it before CUDA graph capture. Returns None off SM90."""
    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return None
    key = (flags, _device_index(device))
    ws = _WS.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        g = grid(device, flags)
        ws = torch.empty(extension(flags).va_ws_bytes(g, MAX_B), dtype=torch.uint8, device=device)
        _WS[key] = ws
    return ws


def _rows_ok(cache: torch.Tensor) -> bool:
    """An E4M3 cache of back-to-back 128-byte rows: [rows, 2, 64] or the page-size-1 view [rows, 1, 2, 64]."""
    if cache.dtype not in (torch.float8_e4m3fn, torch.uint8) or cache.dim() not in (3, 4):
        return False
    if tuple(cache.shape[-2:]) != (2, 64) or cache.stride(-1) != 1 or cache.stride(-2) != 64:
        return False
    if cache.dim() == 4 and cache.shape[1] != 1:
        return False
    return cache.stride(0) == 128


def verify_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    softmax_scale: float,
    out: Optional[torch.Tensor] = None,
    window_left: int = -1,
    charge: Optional[int] = None,
    min_b: Optional[int] = None,
    flags: tuple = (),
    slide_units: Optional[int] = None,
    parts: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """The verify attention, or None when this call is not the one case served here. window_left: -1 for a full
    layer, else FA3's left window (Muse's sliding layers pass 2047)."""
    if not ENABLED:
        return None
    if q.dtype != torch.float8_e4m3fn or q.dim() != 3 or tuple(q.shape[1:]) != (16, 64) or not q.is_contiguous():
        return None
    rows = q.shape[0]
    if rows % 8:
        return None
    B = rows // 8
    if B < ((MIN_B_SLIDE if window_left >= 0 else MIN_B) if min_b is None else min_b) or B > MAX_B:
        return None
    if not (_rows_ok(k_cache) and _rows_ok(v_cache)):
        return None
    if page_table.dtype != torch.int32 or page_table.dim() != 2 or page_table.stride(1) != 1 or page_table.shape[0] < B:
        return None
    if cache_seqlens.dtype != torch.int32 or cache_seqlens.dim() != 1 or cache_seqlens.shape[0] != B:
        return None
    if not cache_seqlens.is_contiguous():
        return None
    dev = q.device
    if any(t.device != dev for t in (k_cache, v_cache, page_table, cache_seqlens)):
        return None
    ws = prepare(dev, flags)
    if ws is None:
        return None
    if out is None:
        out = torch.empty(rows, 16, 64, dtype=torch.bfloat16, device=dev)
    elif out.dtype != torch.bfloat16 or tuple(out.shape) != (rows, 16, 64) or not out.is_contiguous():
        return None
    c = CHARGE if charge is None else int(charge)
    width = page_table.shape[1]
    window_left = int(window_left)
    sliding = window_left >= 0
    keys = min(width, window_left + 8) if sliding else width
    G = _ctas(B, sliding, grid(dev, flags), _sms(dev))
    if slide_units is not None and sliding:   # tests: CTAs from units per CTA
        G = max(1, min(grid(dev, flags), -(-B * (keys + c) // int(slide_units))))
    if parts is not None:   # tests: a fixed CTA count
        G = max(1, min(grid(dev, flags), int(parts)))
    if G * B * (keys + c) >= 1 << 32:   # the split's unsigned 32-bit products
        return None
    rc = extension(flags).va_run(
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), page_table.data_ptr(), cache_seqlens.data_ptr(),
        ws.data_ptr(), out.data_ptr(), page_table.stride(0), B, G, c, width, MAX_B, window_left,
        float(softmax_scale) * _LOG2E, torch.cuda.current_stream(dev).cuda_stream)
    if rc != 0:
        raise RuntimeError("Muse verify attention: launch failed (%d)" % rc)
    return out
