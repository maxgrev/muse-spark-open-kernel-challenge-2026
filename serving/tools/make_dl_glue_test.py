"""Builds serving/work/dl_glue.py: the decode-layer submission (d11x) with the grouped experts run through the serving patch's own
glue module and CUDA file (muse_spark_grouped_moe.py / .cu), so that `okc check` tests them against the problem's reference.

    python3 serving/tools/make_dl_glue_test.py
"""
import base64
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYERS = ROOT / 'serving' / 'sglang' / 'sglang' / 'python' / 'sglang' / 'srt' / 'layers'
OUT = ROOT / 'serving' / 'work' / 'dl_glue.py'

text = (ROOT / 'muse_decode_layer' / 'dl_main.py').read_text()


def sub(old, new):
    global text
    assert text.count(old) == 1, (text.count(old), old[:80])
    text = text.replace(old, new)


sub('import base64\nimport concurrent.futures\nimport linecache\nimport time\n',
    'import base64\nimport concurrent.futures\nimport importlib.util\nimport linecache\nimport os\nimport tempfile\nimport time\n')
sub('''def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)
''', '''def _glue():
    """The serving patch's module and CUDA file, written next to each other and imported by path."""
    d = tempfile.mkdtemp(prefix="grouped_moe_")
    with open(os.path.join(d, "muse_spark_grouped_moe.cu"), "w") as f:
        f.write(_unz(_SRC["glue_cu"]))
    path = os.path.join(d, "muse_spark_grouped_moe.py")
    with open(path, "w") as f:
        f.write(_unz(_SRC["glue_py"]))
    spec = importlib.util.spec_from_file_location("muse_spark_grouped_moe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _standin_layer(weights, post_expert):
    """The attributes of MuseSpark1xFp4Experts that the glue reads, with the problem's tensors in SGLang's native layout."""
    n = weights["w13"].shape[0]
    layer = types.SimpleNamespace(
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


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)
''')
sub('''            mod = _module("pmoe")
            pst = {"post_expert_w": post_expert_w}
            mod._moe_prepare(weights, pst)
            return mod, pst''', '''            mod = _glue()
            layer = _standin_layer(weights, post_expert)
            mod.prepare_layer(layer)
            return mod, layer''')
sub('''        "post_expert_w": post_expert_w,
''', '''        "post_expert_w": post_expert_w,
        "post_expert_module": post_expert,
''')
sub('''        pmod, pst = state["pmoe"]
        if bufs is None:
            bufs = pmod._moe_buffers(tokens, expert_input.device)
            pmod._moe_zero(bufs)
            pmod._moe_route(topk_ids, bufs, data)
        # Up to 64 tokens no expert has more than 64 rows: only the light kernels have work.
        expert_output = _pmoe_experts(pmod, expert_input, topk_weights, data, pst, bufs, 16 if tokens <= 64 else 0)''',
    '''        pmod, layer = state["pmoe"]
        layer.grouped.local_start = data["local_start"]
        expert_output = pmod.forward_layer(layer, expert_input, topk_weights, topk_ids, state["post_expert_module"],
                                           state["pre_expert_norm"])''')

sources = {
    'proj': ROOT / 'muse_bf16_proj' / 'experiments' / 'v086.py',
    'att': ROOT / 'muse_attention_decode' / 'submission_hybrid.py',
    'moe': ROOT / 'muse_decode_layer' / 'm2dl_ks.py',
    'glue_py': LAYERS / 'muse_spark_grouped_moe.py',
    'glue_cu': LAYERS / 'muse_spark_grouped_moe.cu',
}
lines = ['    "%s": "%s",' % (k, base64.b64encode(zlib.compress(p.read_bytes(), 9)).decode()) for k, p in sources.items()]
for old, new in (('@@USE_PROJ@@', 'True'), ('@@USE_ATT@@', 'True'), ('@@MOE_TOKENS@@', '(1,)'), ('@@PMOE_TOKENS@@', '(8, 16, 32, 128, 256)'),
                 ('@@M2_RAW@@', 'True'), ('@@PAD_BUFFER@@', 'False'), ('@@OVERLAP@@', 'True'), ('@@OVERLAP_ZR@@', 'False'),
                 ('@@SOURCES@@', '\n'.join(lines))):
    sub(old, new)
OUT.write_text('# okc: problem=muse_decode_layer\n' + text)
print('wrote', OUT, len(text) // 1024, 'KB')
