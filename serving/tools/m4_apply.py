#!/usr/bin/env python3
# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
"""Apply part M4 (lane M4B, Nov 19; research/2026-11-19/m4b.md) to a tree by code anchors only (no anchor is a comment),
so it applies to OPTd (0b381b2f7c), OPTd + D3Y (decd), PTd and PTdD3Y. Each anchor must occur exactly once; on any miss
nothing is written. Files: muse_spark_seq_split.py, muse_spark_grouped_moe.py, models/muse_spark.py.

    python3 serving/tools/m4_apply.py TREE [--check]
"""
import os
import sys

SRT = "python/sglang/srt/"
BLOCK = '# Part M4 (MSOKC_M4=0: off): 16,384-row expert sums by multimem reads (FP32, one rounding) in 4 bands on stream X,\n# each band\'s unpooler and FFN boundary on main beside the next pull.\n_m4 = []\ndef m4_setup(group) -> None:\n    from torch._C._distributed_c10d import _SymmetricMemory as SM\n    from sglang.srt.layers.communication.muse_spark_ce import _agreed\n    ca, buf = group.ca_comm, None\n    if group.world_size != 8 or not _agreed(group, os.environ.get("MSOKC_M4", "1") != "0" and getattr(ca, "has_multicast", 0)\n                                            and not ca.disabled and ca.pull_enabled and ca.config.num_pull_blocks >= 32):\n        return\n    try:\n        buf = SM.empty_strided_p2p((2**27,), [1], torch.uint8, ca.device, ca.group.group_name)\n    except Exception as e:\n        logger.warning("M4: %s", e)\n    if _agreed(group, buf is not None):\n        mc = int(SM.rendezvous(buf).multicast_ptr)\n        if _agreed(group, mc != 0):\n            b, sp = buf.view(torch.bfloat16).view(16384, -1), _sp_collective(group)\n            try:\n                sp._jit_module(8)\n            except Exception as e:\n                logger.warning("M4: %s", e)\n                mc = 0\n        if _agreed(group, mc != 0):\n            sp.reduce_scatter_pull(8, b[:4096], b[:512].clone(), input_mc_ptr=mc, tuning=sp.Tuning(32, 1024))\n            torch.cuda.synchronize()\n            _m4[:] = [b, mc, torch.cuda.Stream(priority=-1), sp, ca.rank]\n    logger.warning("M4 GPU %d: %s", ca.rank, "set up" if _m4 else "off")\ndef m4_ok(L, rows: int) -> bool:\n    bd = L._fused_ffn_boundary\n    return bool(_m4) and rows == 16384 and L.is_moe_layer and L.operator_dtype == torch.bfloat16 and bd is not None and bd.jit_selected()\ndef m4_block(L, x, router_input, stream):\n    from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import fused_norm_residual\n    from sglang.srt.layers.communication.muse_spark_ce import _gemm\n    from sglang.srt.layers.muse_spark import muse_spark_grouped_moe as gm\n    buf, mc, X, sp, me = _m4[:5]\n    gm.M4_OUT[:] = [buf]\n    out = L.mlp._forward_experts(x, router_input, seq_split=True)\n    gm.M4_OUT.clear()\n    if out.data_ptr() != buf.data_ptr():\n        buf.copy_(out)\n    if len(_m4) == 5:\n        _m4.append(logger.warning("M4 GPU %d: on, experts wrote in place: %s", me, out.data_ptr() == buf.data_ptr()))\n    n, w, cur = 512, buf.shape[1], torch.cuda.current_stream()\n    sums, nxt, st, evs = buf.new_empty((4 * n, w)), stream.new_empty(stream.shape, dtype=buf.dtype), torch.empty_like(stream), []\n    X.wait_stream(cur)\n    with torch.cuda.stream(X):\n        for k in range(4):\n            # band k: rows me * 2048 + k * n; the kernel adds me * n\n            sp.reduce_scatter_pull(8, buf[: 8 * n], sums[k * n : k * n + n], input_mc_ptr=mc + (me * 3 + k) * n * w * 2, tuning=sp.Tuning(32, 1024))\n            evs.append(torch.cuda.Event())\n            evs[k].record(X)\n    kw = L._fused_ffn_boundary.jit_kernel_kwargs()  # forward_jit\'s call, a band at a time\n    for k in range(4):\n        r = slice(k * n, k * n + n)\n        cur.wait_event(evs[k])\n        fused_norm_residual(_gemm(sums[r], L.mlp.post_expert_proj.weight), stream[r], **kw, output=nxt[r], new_stream_out=st[r])\n    cur.wait_stream(X)\n    return st, nxt\n'
SITE = '        if not last_layer and seq_split_ops.m4_ok(self, num_tokens):  # part M4: alike on every rank\n            stream, nxt = seq_split_ops.m4_block(self, ffn_input, router_input, stream)\n            return stream, nxt if ce is not None and ce.ag else seq_split_ops.all_gather_rows(tp_group, nxt)\n'
EDITS = {
    "layers/communication/muse_spark_seq_split.py": [
        ("after", "    summed = reduce_scatter_rows(group, x)\n    return bf16_gemm_dispatch(summed, weight, None)\n", BLOCK),
    ],
    "layers/muse_spark/muse_spark_grouped_moe.py": [
        ("before", "def _buffers(T: int, device) -> dict:\n",
         "M4_OUT = []  # part M4: the next call's out\n"),
        ("replace", '        "out": torch.empty((T, D), dtype=torch.bfloat16, device=device),\n',
         '        "out": M4_OUT.pop() if M4_OUT and M4_OUT[0].shape == (T, D) else torch.empty((T, D), dtype=torch.bfloat16, device=device),\n'),
    ],
    "models/muse_spark.py": [
        ("before", "        if self.is_moe_layer:\n            ffn_output = self.mlp(ffn_input, router_input, forward_batch, seq_split=True)\n", SITE),
        ("after", "        ce_ops.opf_setup(get_parallel().tp_group, {m.layer_idx: m for m in self.modules() if isinstance(m, MuseSpark1xAttention)})\n",
         "        seq_split_ops.m4_setup(get_parallel().tp_group)\n"),
    ],
}


def apply(src, edits, name):
    for kind, anchor, text in edits:
        n = src.count(anchor)
        if n != 1:
            raise SystemExit("%s: anchor %r found %d times" % (name, anchor[:70], n))
        a = src.index(anchor)
        new = {"before": text + anchor, "after": anchor + text, "replace": text}[kind]
        src = src[:a] + new + src[a + len(anchor):]
    return src


def main():
    tree, check = sys.argv[1], "--check" in sys.argv
    out = {}
    for f, edits in EDITS.items():
        p = os.path.join(tree, SRT, f)
        src = open(p).read()
        if "m4_" in src or "M4_OUT" in src:
            raise SystemExit("%s already holds M4" % f)
        out[p] = apply(src, edits, f)
    if not check:
        for p, s in out.items():
            with open(p, "w") as fh:
                fh.write(s)
    print("M4 %s: %s" % ("would apply" if check else "applied", ", ".join(sorted(os.path.basename(p) for p in out))))


if __name__ == "__main__":
    main()
