"""Builds serving/work/class_test.py: a judge probe (vehicle: muse_prefill_layer) that makes the real stock MuseSpark1xFp4Experts (Marlin)
and the patched one (grouped kernels, loaded from the patch's files) from the same weights, runs both on random tokens and prints the
difference and the time per token count. It ends by raising in prepare(), so the check "fails" on purpose; the lines are in the log.

    python3 serving/tools/make_class_test.py
"""
import base64
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRT = ROOT / 'serving' / 'sglang' / 'sglang' / 'python' / 'sglang' / 'srt'
OUT = ROOT / 'serving' / 'work' / 'class_test.py'


def enc(p):
    return base64.b64encode(zlib.compress(p.read_bytes(), 9)).decode()


SOURCES = {
    'glue_py': SRT / 'layers' / 'muse_spark_grouped_moe.py',
    'glue_cu': SRT / 'layers' / 'muse_spark_grouped_moe.cu',
    'fp4_moe': SRT / 'layers' / 'muse_spark_fp4_moe.py',
    'nvfp4_moe': SRT / 'layers' / 'quantization' / 'muse_spark_nvfp4_moe.py',
    'model': SRT / 'models' / 'muse_spark.py',
}

BODY = r'''# okc: problem=muse_prefill_layer
"""Class-level test of the serving patch (measurement only; ends by raising in prepare)."""
import base64
import importlib.util
import linecache
import os
import tempfile
import time
import traceback
import types
import zlib
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

_SRC = {
@@SOURCES@@
}


def _unz(k):
    return zlib.decompress(base64.b64decode(_SRC[k])).decode()


def _exec_module(name, text):
    fname = "<" + name + ">"
    linecache.cache[fname] = (len(text), None, text.splitlines(True), fname)
    mod = types.ModuleType(name)
    mod.__file__ = fname
    exec(compile(text, fname, "exec"), mod.__dict__)
    return mod


def _glue():
    d = tempfile.mkdtemp(prefix="grouped_moe_")
    with open(os.path.join(d, "muse_spark_grouped_moe.cu"), "w") as f:
        f.write(_unz("glue_cu"))
    path = os.path.join(d, "muse_spark_grouped_moe.py")
    with open(path, "w") as f:
        f.write(_unz("glue_py"))
    spec = importlib.util.spec_from_file_location("muse_spark_grouped_moe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def say(*a):
    print("PROBE", *a, flush=True)


def _timed(fn, flush, reps=5):
    best = 1e9
    for _ in range(reps):
        flush.zero_()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) * 1e3)
    return best, out


def run(weights):
    from sglang.srt.layers import muse_spark_expert_tp, muse_spark_fp4_moe as stock_fp4
    from sglang.srt.layers import muse_spark_layers as L
    from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
    from sglang.srt.layers.quantization import modelopt_quant
    import sglang.srt.layers as layers_pkg

    glue = _glue()
    layers_pkg.muse_spark_grouped_moe = glue            # what `from sglang.srt.layers import muse_spark_grouped_moe` finds
    quant = _exec_module("patched_muse_spark_nvfp4_moe", _unz("nvfp4_moe"))
    patched_fp4 = _exec_module("patched_muse_spark_fp4_moe", _unz("fp4_moe"))
    patched_fp4.MuseSparkNvFp4FusedMoEMethod = quant.MuseSparkNvFp4FusedMoEMethod

    marlin = MoeRunnerBackend.MARLIN
    qc = SimpleNamespace(group_size=16, is_checkpoint_nvfp4_serialized=True, use_per_token_activation=False)
    a2a = MoeA2ABackend.NONE

    def make(cls, grouped):
        os.environ["SGLANG_MUSE_GROUPED_MOE"] = "1" if grouped else "0"
        with torch.device("cuda"):
            inst = cls(num_experts=256, num_local_experts=32, local_expert_offset=0, hidden_size=4096, intermediate_size=4096,
                       top_k=8, quant_config=qc, params_dtype=torch.bfloat16)
        inst.gate_up_proj.data.copy_(weights["w13"])
        inst.gate_up_proj_weight_scale.data.copy_(weights["w13_sf"])
        inst.gate_up_proj_weight_scale_2.data.copy_(torch.stack((weights["w13_gs"], weights["w13_gs"]), dim=1))
        inst.down_proj.data.copy_(weights["w2"])
        inst.down_proj_weight_scale.data.copy_(weights["w2_sf"])
        inst.down_proj_weight_scale_2.data.copy_(weights["w2_gs"])
        torch.cuda.synchronize()
        t0 = time.time()
        inst.quant_method.process_weights_after_loading(inst)
        torch.cuda.synchronize()
        say("process_weights_after_loading", "grouped" if grouped else "stock", "%.2f s" % (time.time() - t0))
        return inst

    ctx = (mock.patch.object(muse_spark_expert_tp, "get_parallel", return_value=SimpleNamespace(moe_tp_size=1, moe_ep_size=8)),
           mock.patch.object(modelopt_quant, "get_moe_runner_backend", return_value=marlin),
           mock.patch.object(modelopt_quant, "get_moe_a2a_backend", return_value=a2a),
           mock.patch.object(stock_fp4, "_resolve_moe_runner_backend", return_value=marlin),
           mock.patch.object(patched_fp4, "_resolve_moe_runner_backend", return_value=marlin))
    for c in ctx:
        c.__enter__()
    try:
        ref = make(stock_fp4.MuseSpark1xFp4Experts, False)
        mine = make(patched_fp4.MuseSpark1xFp4Experts, True)
        say("grouped set on patched layer:", mine.grouped is not None, "| stock layer grouped attribute:", getattr(ref, "grouped", "absent"))
        say("memory after both layers (GB): %.2f" % (torch.cuda.memory_allocated() / 1e9))
        pre = L.MuseSpark1xRMSNorm(4096, eps=1e-5, has_weight=True, zero_centered_gamma=True, residual_id=2)
        pre.weight = nn.Parameter(weights["pre_expert_norm"].contiguous(), requires_grad=False)
        pre.precompute_effective_weight()
        post = L.MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                                  post_norm_gain_center_type="one", residual_id=2)
        post.weight = nn.Parameter(weights["post_expert_norm"].contiguous(), requires_grad=False)
        post.precompute_effective_weight()
        flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(7)
        for T in (8, 16, 24, 64, 128, 256, 1024, 4096, 16384):
            x = torch.randn(T, 4096, device="cuda", generator=gen).to(torch.bfloat16)
            # a few experts take most tokens: the first slot is drawn from a skewed local set, the rest is uniform over 256
            ids = torch.randint(0, 256, (T, 8), device="cuda", generator=gen, dtype=torch.int32)
            skew = (torch.rand(T, device="cuda", generator=gen) ** 3 * 32).to(torch.int32).clamp(max=31)
            ids[:, 0] = skew
            scores = torch.softmax(torch.randn(T, 8, device="cuda", generator=gen), dim=-1).to(torch.float32)
            t_ref, o_ref = _timed(lambda: ref(x, scores, ids, post, pre_expert_norm=pre), flush)
            t_mine, o_mine = _timed(lambda: mine(x, scores, ids, post, pre_expert_norm=pre), flush)
            d = (o_ref.float() - o_mine.float())
            rel = (d.norm() / o_ref.float().norm()).item()
            say("T=%5d  stock %8.1f us  grouped %8.1f us  x%.2f  rel_L2 %.3e  max_abs %.3e  ref_rms %.3e" % (
                T, t_ref, t_mine, t_ref / t_mine, rel, d.abs().max().item(), o_ref.float().pow(2).mean().sqrt().item()))
        # repack time of a second layer (the extension is built by now) and its peak memory
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        mine2 = make(patched_fp4.MuseSpark1xFp4Experts, True)
        say("second grouped layer: peak extra memory during repack (GB): %.2f" % ((torch.cuda.max_memory_allocated() - base_mem) / 1e9))
        # graph capture of the patched layer
        for T in (8, 128, 256):
            x = torch.randn(T, 4096, device="cuda", generator=gen).to(torch.bfloat16)
            ids = torch.randint(0, 256, (T, 8), device="cuda", generator=gen, dtype=torch.int32)
            ids[:, 0] = (torch.rand(T, device="cuda", generator=gen) ** 3 * 32).to(torch.int32).clamp(max=31)
            scores = torch.softmax(torch.randn(T, 8, device="cuda", generator=gen), dim=-1).to(torch.float32)
            eager = mine(x, scores, ids, post, pre_expert_norm=pre).clone()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = mine(x, scores, ids, post, pre_expert_norm=pre)
            g.replay()
            torch.cuda.synchronize()
            say("graph T=%d  max_abs vs eager %.3e" % (T, (out.float() - eager.float()).abs().max().item()))
        # the model hook binds the norms before any forward; then one warmup call and a graph capture, as the server does
        try:
            model_mod = _exec_module("patched_muse_spark_model", _unz("model"))
            mine3 = make(patched_fp4.MuseSpark1xFp4Experts, True)
            mine3.post_expert_norm = post
            moe = model_mod.MuseSpark1xMoE.__new__(model_mod.MuseSpark1xMoE)
            object.__setattr__(moe, "experts", mine3)
            object.__setattr__(moe, "pre_expert_norm", pre)
            fake_model = SimpleNamespace(modules=lambda: [moe])
            model_mod.MuseSpark1xForCausalLM.prepare_before_cuda_graph_capture(fake_model, None)
            say("hook bound the norms:", mine3.grouped.normw is not None and mine3.grouped.gain is not None)
            T = 64
            x = torch.randn(T, 4096, device="cuda", generator=gen).to(torch.bfloat16)
            ids = torch.randint(0, 256, (T, 8), device="cuda", generator=gen, dtype=torch.int32)
            ids[:, 0] = (torch.rand(T, device="cuda", generator=gen) ** 3 * 32).to(torch.int32).clamp(max=31)
            scores = torch.softmax(torch.randn(T, 8, device="cuda", generator=gen), dim=-1).to(torch.float32)
            other = mine(x, scores, ids, post, pre_expert_norm=pre).clone()
            mine3(x, scores, ids, post, pre_expert_norm=pre)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out3 = mine3(x, scores, ids, post, pre_expert_norm=pre)
            g.replay()
            torch.cuda.synchronize()
            say("hooked layer, graph vs the other layer eager: max_abs %.3e" % (out3.float() - other.float()).abs().max().item())
            empty = mine3(x[:0], scores[:0], ids[:0], post, pre_expert_norm=pre)
            say("T=0 output shape", tuple(empty.shape), empty.dtype)
        except Exception:  # noqa: BLE001
            say("HOOK ERROR", traceback.format_exc().replace("\n", " | ")[-1500:])
    finally:
        for c in reversed(ctx):
            c.__exit__(None, None, None)


def prepare(weights):
    try:
        run(weights)
    except Exception:  # noqa: BLE001
        say("ERROR", traceback.format_exc().replace("\n", " | ")[-1500:])
    raise RuntimeError("probe done")


def kernel_fn(data, state):
    raise RuntimeError("probe done")
'''
lines = ['    "%s": "%s",' % (k, enc(p)) for k, p in SOURCES.items()]
OUT.write_text(BODY.replace('@@SOURCES@@', '\n'.join(lines)))
print('wrote', OUT, OUT.stat().st_size // 1024, 'KB')
