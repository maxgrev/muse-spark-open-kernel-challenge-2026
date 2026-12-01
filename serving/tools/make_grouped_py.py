"""Writes muse_spark_grouped_moe.py for the serving patch: the repack code of muse_decode_layer/pmoe_s1.py plus the layer hooks.

    python3 serving/tools/make_grouped_py.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'muse_decode_layer' / 'pmoe_s1.py'
OUT = ROOT / 'serving' / 'sglang' / 'sglang' / 'python' / 'sglang' / 'srt' / 'layers' / 'muse_spark_grouped_moe.py'

text = SRC.read_text()
pack = text[text.index('def _place(c, pos):'): text.index('def _moe_prepare(weights, state):')].rstrip() + '\n'
assert 'def pack_experts' in pack and 'def row_map' in pack and 'def pack_expert' in pack

HEAD = '''"""Grouped NVFP4 experts for Muse Spark on Hopper: the expert kernels of the kernel track's prefill and decode-layer problems.

Weights stay NVFP4. prepare_layer() rewrites each layer's native expert tensors into 9,216-byte stages (the 4-bit codes in the
register layout of the wgmma A fragments, then the E4M3 block scales) and frees the natives, so no second copy is kept. Activations
stay BF16: the tensor cores multiply BF16 tokens with FP4 codes decoded to BF16 in registers and the block scales applied in BF16.
One kernel set serves every token count: tiles of 16 to 128 tokens for decode and verify blocks, 128 x 256 tiles for prefill chunks.
The pre-expert RMSNorm, the post-expert RMSNorm and the weighted top-k sum are fused into the kernels as in stock SGLang.
"""

import os
from types import SimpleNamespace

import torch

D = 4096  # expert hidden size, which is also the intermediate size: K of both GEMMs
NEXP = 32  # experts per GPU
STAGE_BYTES = 9216
# Register j of a decoded word takes (sign, e1, e0, m) of both halves at these bit positions of the half.
F1 = True
F1_POS = ((15, 8, 7, 6), (12, 5, 4, 3), (13, 11, 10, 9), (14, 2, 1, 0))
PRE_NORM_EPS = 1e-5  # compiled into the kernel
POST_NORM_EPS = 1e-8  # compiled into the kernel

_CPP = """
#include <pybind11/pybind11.h>
#include <stdint.h>
int moe_init();
int moe_regs(int which);
int moe_set_abl(int v);
int moe_set_opt(int64_t v);
int moe_set_prof(int64_t p);
int moe_zero(int64_t ctl, int64_t sumsq, int rows, int64_t stream_);
int moe_route(int T, int64_t ids, int64_t local_start, int64_t loc, int64_t rank, int64_t ctl, int64_t stream_);
int moe_forward(int T, int64_t xin, int64_t normw, int64_t ids, int64_t tw, int64_t local_start, int64_t w1, int64_t w2,
                int64_t gsk1, int64_t gsk2, int64_t gain, int64_t ctl, int64_t loc, int64_t rank, int64_t plan, int64_t xs,
                int64_t inter, int64_t sumsq, int64_t out, int nkst, int mask, int vmask, int64_t stream_);
"""
_FUNCTIONS = ["moe_init", "moe_regs", "moe_forward", "moe_set_abl", "moe_set_opt", "moe_set_prof", "moe_zero", "moe_route"]
_EXT = None


def _extension():
    """Build (once per process) and load the CUDA extension; ranks that start together wait on torch's build lock."""
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "muse_spark_grouped_moe.cu")) as f:
            cuda = f.read()
        _EXT = load_inline(
            "muse_spark_grouped_moe",
            cpp_sources=_CPP,
            cuda_sources=cuda,
            functions=_FUNCTIONS,
            no_implicit_headers=True,
            with_pytorch_error_handling=False,
            verbose=False,
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--ptxas-options=--register-usage-level=10"],
        )
    return _EXT


'''

TAIL = '''

_NATIVE_PARAMS = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
)


def enabled(layer) -> bool:
    """True when this layer's shapes and device are the ones the kernels are built for."""
    if os.environ.get("SGLANG_MUSE_GROUPED_MOE", "1") == "0":
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    return (
        layer.hidden_size == D
        and layer.intermediate_size_per_partition == D
        and layer.num_local_experts == NEXP
        and not layer.expert_tp
    )


@torch.no_grad()
def prepare_layer(layer) -> None:
    """Pack the native expert tensors of one layer into the kernel layout and drop them."""
    ext = _extension()
    sms = ext.moe_init()
    if sms <= 0:
        raise RuntimeError(f"grouped MoE init failed: {sms}")
    w13, w13_sf = layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data
    w2, w2_sf = layer.down_proj.data, layer.down_proj_weight_scale.data
    if tuple(w13.shape) != (NEXP, 2 * D, D // 2) or tuple(w2.shape) != (NEXP, D, D // 2):
        raise ValueError(f"unexpected expert shapes {tuple(w13.shape)} {tuple(w2.shape)}")
    gs1 = layer.gate_up_proj_weight_scale_2.data
    # Stock Marlin keeps one global scale per expert for gate and up: the gate column.
    gs1 = gs1[:, 0] if gs1.dim() == 2 else gs1
    gs2 = layer.down_proj_weight_scale_2.data
    layer.grouped = SimpleNamespace(
        w1=pack_experts(w13, w13_sf.view(torch.uint8), 1),
        w2=pack_experts(w2, w2_sf.view(torch.uint8), 2),
        gsk1=(256.0 * gs1.float()).contiguous(),
        gsk2=(256.0 * gs2.float()).contiguous(),
        local_start=torch.tensor([layer.local_expert_offset], dtype=torch.int32, device=w13.device),
        gain=None,
        normw=None,
    )
    for name in _NATIVE_PARAMS:
        if name in layer._parameters:
            del layer._parameters[name]


def bind_norms(layer, post_expert_norm, pre_expert_norm) -> None:
    """Take the effective norm weights once. They exist only after the model has loaded, and the copies must run eagerly:
    a CUDA graph capture records kernels without running them."""
    if post_expert_norm is None or pre_expert_norm is None:
        raise ValueError("grouped MoE needs the pre- and post-expert norms")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("grouped MoE norm weights must be bound before CUDA graph capture")
    if layer._post_expert_norm is not post_expert_norm:
        layer.set_post_expert_norm(post_expert_norm)
    if not layer._post_expert_norm_weight_first or layer._post_expert_norm_eps != POST_NORM_EPS:
        raise ValueError("grouped MoE is built for the weight-first post-expert norm with eps 1e-8")
    if pre_expert_norm.eps != PRE_NORM_EPS:
        raise ValueError("grouped MoE is built for the pre-expert norm with eps 1e-5")
    packed = layer.grouped
    packed.gain = layer._post_expert_norm_weight.float().contiguous()
    packed.normw = pre_expert_norm._get_effective_weight().float().contiguous()


def _buffers(T: int, device) -> dict:
    rows = T * 8 + 256
    return {
        "xs": torch.empty((rows, D), dtype=torch.bfloat16, device=device),
        "inter": torch.empty((rows, D), dtype=torch.bfloat16, device=device),
        "sumsq": torch.empty(rows, dtype=torch.float32, device=device),
        "ctl": torch.empty(64, dtype=torch.int32, device=device),
        "loc": torch.empty(T * 8, dtype=torch.int32, device=device),
        "rank": torch.empty(T * 8, dtype=torch.int32, device=device),
        "plan": torch.empty(4 * (T // 16 + 64), dtype=torch.int32, device=device),
        "out": torch.empty((T, D), dtype=torch.bfloat16, device=device),
        "rows": rows,
    }


def forward_layer(layer, hidden_states, topk_scores, topk_ids, post_expert_norm, pre_expert_norm) -> torch.Tensor:
    """Routed experts of one layer for the local experts: [T, 4096] BF16, before the all-reduce."""
    packed = layer.grouped
    if packed.normw is None:
        bind_norms(layer, post_expert_norm, pre_expert_norm)
    T = hidden_states.shape[0]
    if T == 0:
        return hidden_states.new_empty((0, D))
    x = hidden_states.contiguous()
    ids = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
    tw = topk_scores if (topk_scores.dtype == torch.float32 and topk_scores.is_contiguous()) else topk_scores.to(torch.float32).contiguous()
    b = _buffers(T, x.device)
    # nkst 64 (K / 64); mask 63 = memsets, route, scatter with the pre-expert norm, gate/up, down, combine with the post-expert norm;
    # up to 64 tokens no expert has more than 64 rows, so the heavy and big kernels are skipped (vmask 16)
    rc = _extension().moe_forward(
        T, x.data_ptr(), packed.normw.data_ptr(), ids.data_ptr(), tw.data_ptr(), packed.local_start.data_ptr(),
        packed.w1.data_ptr(), packed.w2.data_ptr(), packed.gsk1.data_ptr(), packed.gsk2.data_ptr(), packed.gain.data_ptr(),
        b["ctl"].data_ptr(), b["loc"].data_ptr(), b["rank"].data_ptr(), b["plan"].data_ptr(), b["xs"].data_ptr(),
        b["inter"].data_ptr(), b["sumsq"].data_ptr(), b["out"].data_ptr(), 64, 63, 16 if T <= 64 else 0,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"grouped MoE forward failed: {rc}")
    return b["out"]
'''

out = HEAD + pack + TAIL
bad = [(i + 1, len(l)) for i, l in enumerate(out.split('\n')) if len(l) > 399]
assert not bad, bad
OUT.write_text(out)
print('wrote', OUT, len(out), 'bytes,', out.count('\n') + 1, 'lines, longest', max(len(l) for l in out.split('\n')))
