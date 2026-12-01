"""Builds serving/work/pf_glue.py: the prefill submission s1.py with its experts run through the serving patch's glue module and
CUDA file, so that `okc check` tests them at prefill sizes (753 to 16,384 tokens) against the problem's reference.

    python3 serving/tools/make_pf_glue_test.py
"""
import base64
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYERS = ROOT / 'serving' / 'sglang' / 'sglang' / 'python' / 'sglang' / 'srt' / 'layers'
OUT = ROOT / 'serving' / 'work' / 'pf_glue.py'


def enc(p):
    return base64.b64encode(zlib.compress(p.read_bytes(), 9)).decode()


base = (ROOT / 'muse_prefill_layer' / 's1.py').read_text()
extra = '''

# ---------------------------------------------------------------- the serving patch's grouped experts (test harness)
import base64 as _b64
import importlib.util as _ilu
import os as _os
import tempfile as _tempfile
import types as _types
import zlib as _zlib

_GLUE_PY = "%s"
_GLUE_CU = "%s"


def _glue():
    d = _tempfile.mkdtemp(prefix="grouped_moe_")
    with open(_os.path.join(d, "muse_spark_grouped_moe.cu"), "w") as f:
        f.write(_zlib.decompress(_b64.b64decode(_GLUE_CU)).decode())
    path = _os.path.join(d, "muse_spark_grouped_moe.py")
    with open(path, "w") as f:
        f.write(_zlib.decompress(_b64.b64decode(_GLUE_PY)).decode())
    spec = _ilu.spec_from_file_location("muse_spark_grouped_moe", path)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _standin_layer(weights):
    n = weights["w13"].shape[0]
    layer = _types.SimpleNamespace(
        hidden_size=D_EXPERT, intermediate_size_per_partition=D_EXPERT, num_local_experts=n, expert_tp=0, local_expert_offset=0,
        gate_up_proj=nn.Parameter(weights["w13"], requires_grad=False),
        gate_up_proj_weight_scale=nn.Parameter(weights["w13_sf"], requires_grad=False),
        gate_up_proj_weight_scale_2=nn.Parameter(torch.stack((weights["w13_gs"], weights["w13_gs"]), dim=1), requires_grad=False),
        down_proj=nn.Parameter(weights["w2"], requires_grad=False),
        down_proj_weight_scale=nn.Parameter(weights["w2_sf"], requires_grad=False),
        down_proj_weight_scale_2=nn.Parameter(weights["w2_gs"], requires_grad=False),
        _parameters={}, _post_expert_norm=None, _post_expert_norm_weight=None, _post_expert_norm_eps=1e-8,
        _post_expert_norm_weight_first=True,
    )

    def set_post_expert_norm(norm):
        layer._post_expert_norm = norm
        layer._post_expert_norm_weight = norm._get_effective_weight().detach().to(torch.bfloat16)
        layer._post_expert_norm_eps = float(norm.eps)
        layer._post_expert_norm_weight_first = isinstance(norm, MuseSpark1xRMSNormWithInputScale)

    layer.set_post_expert_norm = set_post_expert_norm
    return layer


_orig_prepare = prepare


def prepare(weights):
    state = _orig_prepare(weights)
    mod = _glue()
    layer = _standin_layer(weights)
    mod.prepare_layer(layer)
    state["g_mod"], state["g_layer"], state["g_post"] = mod, layer, state["_modules"][4]
    torch.cuda.synchronize()
    return state


def _my_experts(x, topk_weights, topk_ids, data, state, bufs=None):
    layer = state["g_layer"]
    layer.grouped.local_start = data["local_start"]
    return state["g_mod"].forward_layer(layer, x, topk_weights, topk_ids, state["g_post"], state["pre_expert_norm"])
''' % (enc(LAYERS / 'muse_spark_grouped_moe.py'), enc(LAYERS / 'muse_spark_grouped_moe.cu'))
OUT.write_text(base + extra)
print('wrote', OUT, len(base + extra) // 1024, 'KB')
