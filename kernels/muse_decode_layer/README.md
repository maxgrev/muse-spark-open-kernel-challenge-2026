# ag34 (team maxgrev, Nov 4)
ag34.py = ag34a.py = ag33 + work_dn/apply_dn.py + work_gl/apply_gl.py (b1x at T 8, st.async exchange at T 16)
+ work_am/apply_q8.py + work_ws0/apply_pt.py --bits 7 --rx 2,0 --slim, then strip_cuda_comments.py (986,309 bytes).
Built by `python3 make_variant.py ag34a.py dn gl q8 pt`.
- Decode check 7fbf40d984574ada: passed 13/13, 2.3185 [2.284, 2.353] (node n-eltcnswy54zytx2pxubvj3jaur).
- ag34b (dn gl b4fp q8, no PT): 69ca2e7c38704ff4 passed, 2.3046 (node n-ylawlh2urn5puf2qv62d6ccela).
- The full stack with both b4fp and PT (first ag34.py, 997,281 bytes): 6ac6cf72c90c4481 failed the judge test
  "batch 3, ctx 6000, layer full, q_len 8, dist outliers" (T = 24) with an unspecified launch failure: the PT build is
  made from the b4 source after b4fp's edits, a mix no lab tested. The b4 agent owns the fix.

# ag35 (Nov 4, 23:40 UTC)
ag35.py = `python3 make_variant.py ag35.py dnn gl b4fp q8 pt b4fppt`, then work_gl/slim_file.py (999,218 bytes):
ag34 + dn's T = 2..8 narrow qkv race fix (nar=1) + gl final (T = 32 b2, MB exchange) + b4fp with apply_b4fp_pt (the
FP 2 barrier setup inside pt_start; lab mtp1 28fa600c792f4bec: d32s -1.66, d32f -1.23 us against PT alone, no failures
on the T = 24 outlier tests). Decode check f7ff38ee10a847f6.
Room for more: strip_trailing.py drops trailing // comments inside CUDA sources only (rows inside triple-quoted strings
holding __global__ or #include; lines with quotes or a closing backslash skipped; anchor check as before): -27.8 KB on
ag35 (971,453 bytes). Not yet used in a checked file.
- ag35 decode check f7ff38ee10a847f6: passed 13/13, 2.2968 [2.262, 2.331] on n-inespekiexhkaykscufvmyulra (d32f 272.1,
  d16s 119.1 us). Not scored alone (board row ag34 2.2993); it is the base for the next build.
- strip_trailing.py removed: its anchor check sees only literal strings, but _h0_from matches lines of MOE_CUDA_SRC
  in an unbounded loop, and 8 of its anchor lines lost their trailing comments, so the file hung at import (found by
  the attention agent). Use work_am/strip_cuda_tails.py instead: it keeps every source row that any literal of 10 or
  more characters covers.
- Every patch's fallback prints a line ("... off: ..."); ag35's check log printed none, so all its modules built.

# ag36 (Nov 4, 23:30 UTC)
ag36.py = run_nolimit apply_pool on ag35.py, then work_am/strip_cuda_tails.py (981,003 bytes, sha256 c1f581444206e14f,
same as work_am/ag35_pool.py). POOL: the flat full-layer kernels hand the last f/64 of each request's keys out as
one-tile chunks from a counter (lab pl1 in the layer: d16f -1.05, d32f -2.11, v16f -2.31, v32f -1.97 us, 8/8 each).
Imports in 6 s offline (moe_helper0 and b4_wgsa_s3k_pt built). Decode check 0bbf56803c5c4f69.
- ag36 decode check 0bbf56803c5c4f69: passed 13/13, 2.2998 [2.265, 2.334] on n-5rkvcpsm7nyf2tflythnu72y6s; log has no
  "off" lines (every patch, POOL included, prints one on fallback). Above the board row (2.2993), so per the user's
  standing rule it went out as scored run c1a63ec316494182 (posted 23:53 UTC Nov 4).
- ag36 scored c1a63ec316494182: 2.2952 [2.261, 2.330] on n-u6bdu2mavhbq33kzcbbykmzftf. Board keeps ag34's 2.2993
  (#104 at 00:00 UTC Nov 5; #100 2.3014, #75 2.3316, #50 2.3777). Note for the close: the row's file is ag34, while the
  labs put ag36 about 0.3% ahead; if organizer reruns use the row's file, ask the user about withdrawing the older run.

# ag37 (Nov 5, ~00:55 UTC)
ag37.py = work_d12/ag36_d12on.py = ag36 + `work_d12/apply_d12.py --on --slim` (999,128 bytes, sha256 84b8baf7e9c92824):
the T = 128 unpooler as a 128-row RS-wgmma kernel on the 12-bit sk2 weights, split-K over 2-CTA clusters, PDL
(lab d12L d42cc0cb3e1c42e3: v16s -1.73, v16f -1.83 us, 6/6). Prepare selftest: decoded weights equal BF16 bit for
bit, output vs stock and FP32; a miss prints "d12 un off". Decode check 35873b24f33b4f3a. Room left: ~870 bytes.
Closed today (numbers in the notes): full-attention finalize changes (attn-full2.md), a pool shared across requests
(not built: a segment switch costs 7-10 us against a 1.3-2.2 us tail), 12-bit pooler / qkv / o at T = 128, retune of
every knob on ag36 (retune.md).
- strip_docstrings.py (Nov 5): drops Python docstrings on lines of their own (keeps any naming a license, copyright,
  SPDX, attribution or a team change), proves the syntax tree is otherwise equal (ast.dump without positions), refuses
  if code reads __doc__; no code uses inspect / __file__. On ag37: -16,988 bytes (982,140), imports in 5 s. Run it
  last, after every apply script (their anchors may sit in docstrings).

# ag38 (Nov 5, 04:15 UTC) — the final file
ag38.py = run_nolimit work_am/apply_b1.py on ag37.py, then strip_docstrings.py (983,806 bytes, sha256
dc6e909c6fb75e97). B1: single-request cooperative grids let CTAs with nothing to finalize leave after the arrive
(v1f -0.22 us, 8/8 on four nodes). Check 8413494024c94d32: 13/13, 2.3017. Scored run 4678d1dfa694489a.
