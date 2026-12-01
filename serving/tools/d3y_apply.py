#!/usr/bin/env python3
# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
"""Apply part D3Y (lane DEC, Nov 19) to a tree by code anchors only, so it applies to OPT (e0e8ce64b3) and to a comment-cut
twin of it (no anchor is a comment). Each anchor must occur exactly once; on any miss nothing is written.

    python3 serving/tools/d3y_apply.py TREE [--check]

Checked: on OPT the result is byte-equal to lane DEC's tree (/home/user/wt/dec, branch dec).
"""
import os
import re
import sys

MS = "python/sglang/srt/layers/muse_spark/"

CU = [
    ("before", "#include <cuda_bf16.h>\n",
     "// Modified by team maxgrev, Nov 19 (part D3Y): DM_REP=1 runs REPRT's copies in verify steps.\n"),
    ("after", "  __nv_bfloat16* out;\n", "#if DM_REP\n  const int* tab;\n  const int64_t* w1r;\n  const int64_t* w2r;\n#endif\n"),
    ("after_re", r"  short pos\[EMAX\];[^\n]*\n",
     "#if DM_REP\n  unsigned am[8];\n  signed char xm[32], rm[256];\n  int tb[164];\n#endif\n"),
    ("before", "__device__ void route(const Params& p, Smem& S) {\n", """#if DM_REP
// warp 0, the same moves on every GPU
__device__ __noinline__ void rep_choose(Smem& S) {
  const int lane = threadIdx.x & 31, *t = S.tb, me = t[2];
  int e = -1, o = 0, best = -1, bj = 0, cb = 1 << 30;
  if (lane < min(t[0], 16)) {
    const int* b = t + 4 + lane * 10;
    e = b[0];
    if (e >= 0 && e < 256 && ((S.am[e >> 5] >> (e & 31)) & 1u)) {
      o = e >> 5;
      for (int j = 1; j < min(b[1], 4); ++j) {
        const int h = b[2 + j];
        if (h >= 0 && h < 8 && h != o && __popc(S.am[h]) < cb) { cb = __popc(S.am[h]); best = h; bj = j; }
      }
      if (__popc(S.am[o]) - cb < 2) best = -1;
    }
  }
  int k = 0;
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    const unsigned m = __ballot_sync(0xffffffffu, best == h);
    if (best == h) k = __popc(m & ((1u << lane) - 1u));
  }
  if (best < 0 || k >= 32 - __popc(S.am[best])) return;
  if (me == o) {
    S.rm[e] = -1;
  } else if (me == best) {
    const int ci = t[4 + lane * 10 + 6 + bj] - 32;
    unsigned idle = ~S.am[best];
    for (int q = 0; q < k; ++q) idle &= ~(1u << (31 - __clz(idle)));
    if (ci >= 0 && ci < 4) { const int sl = 31 - __clz(idle); S.rm[e] = (signed char)sl; S.xm[sl] = (signed char)ci; }
  }
}
#endif
"""),
    ("after", "      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);\n    }\n",
     """#if DM_REP
    CTA_SYNC();
    if (S.tb[0] > 0) {
#pragma unroll
      for (int k = 0; k < LPT; ++k) {
        const int i4 = tid + k * NT;
        if (i4 < E4 && (p.keep == nullptr || ((i4 >> 1) & 7) < __ldg(p.keep + (i4 >> 4)))) {
          const int* v = &ev[k].x;
#pragma unroll
          for (int q = 0; q < 4; ++q) atomicOr(&S.am[(v[q] >> 5) & 7], 1u << (v[q] & 31));
        }
      }
      CTA_SYNC();
      if (tid < 32) rep_choose(S);
      CTA_SYNC();
    }
#endif
"""),
    ("after", "        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);\n", """#if DM_REP
        const int* u = &ev[k].x;
        signed char* cq = &c.x;
#pragma unroll
        for (int q = 0; q < 4; ++q) if (S.rm[u[q] & 255] != 127) cq[q] = S.rm[u[q] & 255];
#endif
"""),
    ("wrap", "      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;\n", """#if DM_REP
      const int xs = S.xm[S.jE[j]];
      const unsigned char* src = (xs < 0 ? base + ((size_t)S.jE[j] << ubl) * 16 * UNIT_BYTES : (const unsigned char*)(pb ? p.w2r : p.w1r)[xs]) + (size_t)(ub * 16 + st) * UNIT_BYTES;
#else
"""),
    ("after_re", r"  const int tid = threadIdx\.x;\n(?=  asm volatile\(\"griddepcontrol\.wait)", """#if DM_REP
  if (tid < 256) {
    if (tid < 8) S.am[tid] = 0u;
    if (tid < 32) S.xm[tid] = -1;
    S.rm[tid] = 127;
    if (tid < 164) S.tb[tid] = p.tab != nullptr ? __ldg(p.tab + tid) : 0;
  }
#endif
"""),
    ("wrap", "  if (tid < S.njF + S.njS) { const int e = S.jE[tid]; wcs0 = p.gs1[e]; wcs1 = p.gs2[e]; }\n", """#if DM_REP
  if (tid < S.njF + S.njS) { const int e = S.jE[tid], g = S.xm[e] < 0 ? e : 32 + S.xm[e]; wcs0 = p.gs1[g]; wcs1 = p.gs2[g]; }
#else
"""),
    ("replace", "int64_t stream_, int64_t keep) {\n", "int64_t stream_, int64_t keep, int64_t tab, int64_t w1r,\n             int64_t w2r) {\n"),
    ("after", "  p.out = reinterpret_cast<__nv_bfloat16*>(out);\n", """#if DM_REP
  p.tab = reinterpret_cast<const int*>(tab);
  p.w1r = reinterpret_cast<const int64_t*>(w1r);
  p.w2r = reinterpret_cast<const int64_t*>(w2r);
#endif
"""),
]

PY = [
    ("before", "import logging\nimport os\n",
     "# Modified by team maxgrev, Nov 19 2026 (part D3Y): the decode kernel runs REPRT's copies (MSOKC_D3Y=0: off).\n"),
    ("after_re", r'P28 = os\.environ\.get\("MSOKC_P28", "1"\) != "0"[^\n]*\n', 'D3Y = os.environ.get("MSOKC_D3Y", "1") != "0"\n'),
    ("replace", "int64_t stream_, int64_t keep);\n", "int64_t stream_, int64_t keep, int64_t tab, int64_t w1r,\n             int64_t w2r);\n"),
    ("after", "_DEC_SCRATCH = {}\n", "_D3Y_SEEN = []\n"),
    ("replace_re", r'ext = load_cuda\("muse_spark_decode_moe_b4" if b4 else "muse_spark_decode_moe", "muse_spark_decode_moe\.cu", _DCPP,\n'
                   r'\s+_DFUNCTIONS, flags=\[f"-DDM_B4=\{int\(b4\)\}"\]\)\n',
     'ext = load_cuda(("muse_spark_decode_moe_b4" if b4 else "muse_spark_decode_moe") + "_rep" * D3Y, "muse_spark_decode_moe.cu",\n'
     '                        _DCPP, _DFUNCTIONS, flags=[f"-DDM_B4={int(b4)}", f"-DDM_REP={int(D3Y)}"])\n'),
    ("after", "    ext = _decode_extension(DECODE_B4_T[0] <= T <= DECODE_B4_T[1])\n",
     """    rep = getattr(packed, "rep", None) if D3Y else None
    if rep is not None and not _D3Y_SEEN:
        _D3Y_SEEN.append(1)
        logger.warning("Muse D3Y GPU %s: decode expert calls read REPRT's copy table", x.device.index)
    gs1, gs2 = (rep.gsk1x, rep.gsk2x) if rep is not None else (packed.gsk1, packed.gsk2)
"""),
    ("replace", "packed.w1.data_ptr(), packed.w2.data_ptr(), packed.gsk1.data_ptr(), packed.gsk2.data_ptr(), packed.gain.data_ptr(),\n"
                "        _decode_scratch(x.device).data_ptr(), out.data_ptr(), torch.cuda.current_stream().cuda_stream,\n"
                "        KEEP.data_ptr() if VERIFY and KEEP is not None and T % 8 == 0 else 0,\n",
     "packed.w1.data_ptr(), packed.w2.data_ptr(), gs1.data_ptr(), gs2.data_ptr(), packed.gain.data_ptr(),\n"
     "        _decode_scratch(x.device).data_ptr(), out.data_ptr(), torch.cuda.current_stream().cuda_stream,\n"
     "        KEEP.data_ptr() if VERIFY and KEEP is not None and T % 8 == 0 else 0,\n"
     "        *((rep.tab.data_ptr(), rep.w1r.data_ptr(), rep.w2r.data_ptr()) if rep is not None else (0, 0, 0)),\n"),
]


def apply(src, edits, name):
    for kind, anchor, text in edits:
        if kind.endswith("_re"):
            ms = list(re.finditer(anchor, src))
            if len(ms) != 1:
                raise SystemExit("%s: anchor %r found %d times" % (name, anchor[:70], len(ms)))
            a, b, hit = ms[0].start(), ms[0].end(), ms[0].group(0)
        else:
            n = src.count(anchor)
            if n != 1:
                raise SystemExit("%s: anchor %r found %d times" % (name, anchor[:70], n))
            a = src.index(anchor)
            b, hit = a + len(anchor), anchor
        if kind.startswith("before"):
            new = text + hit
        elif kind.startswith("after"):
            new = hit + text
        elif kind == "wrap":
            new = text + hit + "#endif\n"
        else:
            new = text
        src = src[:a] + new + src[b:]
    return src


def main():
    tree = sys.argv[1]
    check = "--check" in sys.argv
    out = {}
    for f, edits in (("muse_spark_decode_moe.cu", CU), ("muse_spark_grouped_moe.py", PY)):
        p = os.path.join(tree, MS, f)
        src = open(p).read()
        if "MSOKC_D3Y" in src or "DM_REP" in src:
            raise SystemExit("%s already holds D3Y" % f)
        out[p] = apply(src, edits, f)
    if not check:
        for p, s in out.items():
            with open(p, "w") as fh:
                fh.write(s)
    print("D3Y %s: %s" % ("would apply" if check else "applied", ", ".join(sorted(os.path.basename(p) for p in out))))


if __name__ == "__main__":
    main()
