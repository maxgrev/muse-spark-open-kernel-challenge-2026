#!/usr/bin/env python3
"""diet5_apply.py TREE [--check] : cut the comment blocks of lane DIET5 from a source tree.

Each block is (file, old text, new text, flag); flag "opt" lets a block be absent (old and new text both missing: the part it sat in is not in this tree, reported as n/a). A block applies when its old text occurs exactly once in the file; it counts as
already applied when the old text is gone and the new text is there. Anything else (old text missing and new text missing,
or old text twice) stops the run with exit 2 and changes nothing. Applied twice, the second run changes nothing.
--check only reports. Prints bytes saved per file. The cut text sits in research/2026-11-18/diet5-comments.md.
--ast adds BLOCKS_AST, the code changes that are not comment-only (off by default). Only comments change otherwise; prove it with serving/tools/ast_equal.py (.py) and serving/tools/ctok_equal.py (.cu).
"""
import os, sys

BLOCKS = [
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     '// P28: the second 128 rows of a big tile run WGMMA at N = 80, 96 or 112 when its rows fit. The first N columns are the same\n// dot products (same K order, FP32 sums) at any N; the accumulators past N / 2 stay zero and their rows are never stored.',
     '// P28: the second 128 rows of a big tile run WGMMA at N = 80, 96 or 112 when its rows fit (same K order, FP32 sums).',
     'opt'),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     "  // Marlin's output step (marlin_template.h, write): res = bf16(acc), then res = res * global_scale in BF16, with the global\n  // scale rounded to BF16 at load. Here acc * 256 is the plain dot product, and gs2 is that BF16-rounded scale times 256.",
     "  // Marlin's output step: res = bf16(acc), then res * global_scale in BF16; acc * 256 is the plain dot product, gs2 the BF16 scale times 256.",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     '    // down projection: y = bf16(acc * scale), as Marlin writes it; keep the sum of (y * gain)^2 of each row, in FP32 as stock',
     '    // down projection: y = bf16(acc * scale) as Marlin; row sums of (y * gain)^2 in FP32 as stock',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     "// ---- combine, as SGLang's post-expert finalize: out[t] = sum over the token's live slots, in slot order, of\n// ((y * w) * rsqrt(mean((y * w)^2) + eps)) * score, in FP32, rounded once ----",
     "// ---- combine, as SGLang's post-expert finalize: FP32, in slot order, rounded once ----",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     '// LW: whole-K WGMMA light tiles, four compute warpgroups and one producer warp. The route plan,\n// packed weights, BF16 pair rounding and global buffers stay unchanged.',
     '// LW: whole-K WGMMA light tiles, four compute warpgroups and one producer warp.',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     '// LW uses whole-K grouped tasks; it adds no split-K fixups, grid barrier or global scratch.\n// The K loop steps by LW_KS: nkst must be a multiple of it (the host passes 64).',
     '// LW adds no split-K fixups, grid barrier or global scratch; nkst must be a multiple of LW_KS (the host passes 64).',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     '  if (t) {  // SG: such a block writes no global memory (all its slots skip); block 0 writes the plan',
     '  if (t) {',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     '  if (soff[NEXP] > cap) {  // XS2: more routes than rows; no group runs (ctl stays zeroed) and the slabs take the call',
     '  if (soff[NEXP] > cap) {',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     "  if (soff[NEXP] > cap) return;  // XS2: the slabs write this call's rows",
     '  if (soff[NEXP] > cap) return;',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     'static cudaStream_t g_side[2] = {}, g_side2[2] = {};  // XS2: set 1 serves the slabs (a conditional body is its own capture)',
     'static cudaStream_t g_side[2] = {}, g_side2[2] = {};',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     '  if (rows < 256 || z < 0 || z > 1) return -300;  // XS2: rows of xs, inter and sumsq; z picks the side streams',
     '  if (rows < 256 || z < 0 || z > 1) return -300;',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_decode_moe.cu',
     "// Marlin's output step: the dot product rounded to BF16, then times the BF16 global scale in BF16. The decoded codes\n// carry 2^-126 and the decoded block scales 2^118, so acc * 256 is the plain dot product.",
     "// Marlin's output step: the dot product rounded to BF16, then times the BF16 global scale in BF16 (acc * 256 is the plain dot product).",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_decode_moe.cu',
     '// D[64 x 8 NTT] (+)= A (registers, 64 x 16 BF16) * B (shared memory, 16 x 8 NTT BF16), FP32 accumulators. mma0 writes D\n// (scale-d 0), mma adds to it (scale-d 1).',
     '// D[64 x 8 NTT] (+)= A (registers, BF16) * B (shared memory, BF16), FP32 accumulators; mma0 overwrites D, mma adds.',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_decode_moe.cu',
     "// ---- phase A's x gather\n// All compute threads of every CTA, once, at the start: this CTA's share of the jobs' padded rows copied into xA's\n// per-stage wgmma B layout, then counted into xready (padding rows are counted, not written). With normw set it also applies the pre-expert\n// RMSNorm as PyTorch's fused rms_norm does: w * (rstd * x) in FP32, rstd = rsqrt(mean(x^2) + 1e-5), rounded once.",
     "// ---- phase A's x gather: padded rows into xA's wgmma B layout, counted into xready. With normw set it also applies the pre-expert\n// RMSNorm as PyTorch's fused rms_norm does: w * (rstd * x) in FP32, rstd = rsqrt(mean(x^2) + 1e-5), rounded once.",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_decode_moe.cu',
     "          // both rows' block scales as BF16: [x_js, 0, y_js, 0] (the zero bytes are the sign of a scale byte, which\n          // the load-time guard keeps under 0x80), times 16 plus 0x7700 per half puts the E4M3 exponent and mantissa\n          // in place, times 2^118. Low half row g, high half row g + 8.",
     "          // both rows' block scales as BF16 times 2^118 (the E4M3 scale byte's exponent and mantissa put in place); low half row g, high half row g + 8.",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_decode_moe.cu',
     "  // The final pass, as SGLang's post-expert finalize: out = sum over the token's local slots, in slot order, of\n  // ((y * gain) * rsqrt(mean((y * gain)^2) + eps)) * weight, in FP32, rounded once. It runs from a cold instruction\n  // cache at every launch, so CTAs that arrive early first run their first item dry (y loads off, L2 prefetches on).",
     "  // The final pass, as SGLang's post-expert finalize: weighted sum over the token's local slots in slot order, in FP32, rounded once.\n  // CTAs that arrive early first run their first item dry (y loads off, L2 prefetches on).",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_decode_moe.cu',
     "        // the 8 routes' 8 columns as raw BF16 pairs, kept for the second pass (after rohanarun, MIT); y * gain is\n        // formed where it is used, the same FP32 product both times",
     "        // the 8 routes' columns as raw BF16 pairs, kept for the second pass (after rohanarun, MIT)",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_decode_moe.cu',
     "// out [T][4096] = this GPU's routed experts of one layer for x [T][4096], as stock's Marlin path and its fused\n// post-expert norm and weighted sum compute them. x is after the pre-expert norm, or before it when normw (its\n// effective weight, FP32) is given. ids [T][8] are global expert ids (16-byte aligned), tw [T][8] the routing\n// weights; experts lo .. lo + nloc - 1 live here. Returns 0 or an error code.",
     "// out [T][4096] = this GPU's routed experts (lo .. lo + nloc - 1) of one layer for x, as stock's Marlin path with its fused post-expert norm\n// and weighted sum. x is after the pre-expert norm, or before it when normw (FP32) is given; ids and tw are [T][8]. Returns 0 or an error code.",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_decode_moe.cu',
     "//   Changed by team maxgrev (DMOE2s, Nov 16): the release warp does the launch's barrier and flag inits and reads the\n//   barrier generation, off the compute warps' path into route(); the x gather takes rows two at a time. Same sums.",
     "//   Changed by team maxgrev (DMOE2s, Nov 16): barrier and flag inits by the release warp, off the compute warps' path; the x gather takes rows\n//   two at a time. Same sums.",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_verify_attn.cu',
     "// Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): attention only (no fused QK-norm, KV store or\n// gate); FA3's softmax steps in FP32; FP32 split partials and a separate combine kernel. Patch D3yb (Nov 16): both kernels launch\n// as programmatic dependents and wait (griddepcontrol.wait) before their first read; va_main lets va_combine launch at its end;\n// a launch the driver refuses with that attribute is repeated without it.",
     "// Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): attention only (no fused QK-norm, KV store or\n// gate); FA3's softmax steps in FP32; FP32 split partials and a separate combine kernel. Patch D3yb (Nov 16): both kernels launch\n// as programmatic dependents (griddepcontrol.wait before the first read; a launch the driver refuses is repeated without it).",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_verify_attn.cu',
     "  // L2::evict_first on the K/V row copies. The policy is made next to each copy, as gauravjain14's builds do: one made before\n  // the loop and kept live across it came out of ptxas 13.0.88 as a copy that faults (illegal instruction).",
     '  // L2::evict_first on the K/V row copies; the policy is made next to each copy (one kept live across the loop made ptxas 13.0.88 emit a faulting copy).',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_verify_attn.cu',
     "// R = 8, 4, 2 or 1 rows per CTA; S = 8 / R part lanes per row. The parts' (max offset, row sum) go to shared memory at\n// once; weights 2^(m - M) in FP32; O is summed over parts with S lanes per row, then the lanes are added in a fixed order.",
     '// R = 8, 4, 2 or 1 rows per CTA; S = 8 / R part lanes per row. Weights 2^(m - M) in FP32; O is summed over parts, then the lanes in a fixed order.',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_verify_attn.cu',
     "  const u64 cbase = (u64)(cisv ? p.v : p.k) + (u64)(cch * 16);   // row r's chunk: cbase + 128 r (one IMAD.WIDE)",
     '  const u64 cbase = (u64)(cisv ? p.v : p.k) + (u64)(cch * 16);',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_verify_attn.cu',
     "      const int t0 = ct * TT, ka = cur.k0 + t0;   // the absolute key of this tile's first column",
     '      const int t0 = ct * TT, ka = cur.k0 + t0;',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_verify_attn.cu',
     "      const bool right = t0 + TT > cur.len || ka + TT > cur.n - 7;   // the tightest right limit is token 0's",
     '      const bool right = t0 + TT > cur.len || ka + TT > cur.n - 7;',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_verify_attn.cu',
     "      const bool left = W >= 0 && ka < cur.n - 1 - W;                 // the tightest left limit is token 7's",
     '      const bool left = W >= 0 && ka < cur.n - 1 - W;',
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_small_gemm.cu',
     '// multiples of 64; the SGLang glue (muse_spark_small_gemm.py) picks a config by shape and token count. Patch D3yb (Nov 16):\n// programmatic dependent launch: the weight tiles of the first ring stages load before griddepcontrol.wait, so they\n// stream while the kernel before ends; x and the output wait for it. A launch that the driver refuses with the attribute is\n// repeated without it.',
     "// multiples of 64; the SGLang glue (muse_spark_small_gemm.py) picks a config by shape and token count. Patch D3yb (Nov 16):\n// programmatic dependent launch: the first ring stages' weight tiles are read before griddepcontrol.wait; x and the output wait for it.",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.py',
     "# XS2: routes a GPU's scratch holds in a captured prefill graph (or its warm-up), where today's 8 a token would size the\n# graph pool; a call with more routes on this GPU writes nothing and reruns in token slabs of XS_ROUTES // 8 (_run).",
     "# XS2: routes a GPU's scratch holds in a captured prefill graph; a call with more routes writes nothing and reruns in slabs of XS_ROUTES // 8 (_run).",
     ''),
    ('python/sglang/srt/models/muse_spark.py',
     "# Patch FLT2: rows per eager slab of the last layer's rest, for a cut body whose logits read other rows. Every slab has\n# this row count (the last one padded), so the path's device memory is the same for every batch.",
     "# Patch FLT2: rows per eager slab of the last layer's rest (every slab has this row count, the last one padded).",
     ''),
    ('python/sglang/srt/managers/prefill_delayer.py',
     '        # Without DP attention every rank of the gather group holds the same\n        # waiting queue and chunked request (see note_empty_queue), so a pass\n        # with nothing queued is "none" on all of them and needs no gather.',
     '        # Without DP attention every rank holds the same queue (see note_empty_queue): an empty pass is "none" on all and needs no gather.',
     'opt'),  # opt since Nov 19: PD0 rewrote this block (no gather under plain TP)
    ('python/sglang/kernels/ops/communication/muse_spark_all_gather_norm_residual.py',
     "    # SM90 runs only the C == 1 row kernel, at stock's one-CTA thread count: its arithmetic is stock's SM90 kernel's\n    # (norm_residual.cuh, muse_spark_norm_residual_kernel) line for line, so the pre-norm statistic is the sum of squares\n    # of the new stream itself. The cluster form (SM100 only, as in stock) expands it over the unrounded branch.",
     "    # SM90 runs only the C == 1 row kernel, at stock's one-CTA thread count: stock's SM90 arithmetic line for line (norm_residual.cuh),\n    # so the pre-norm statistic is the sum of squares of the new stream itself. The cluster form is SM100 only, as in stock.",
     ''),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     "// Rounding follows stock SGLang's Marlin path step by step: each GEMM output is rounded to BF16 and then scaled by\n// the BF16 global scale in BF16, SiLU times up rounds once, and the post-expert norm and the weighted sum run in\n// FP32 in slot order, as stock's Triton finalize. Only the order of the FP32 sums inside each GEMM differs.\n// The epilogues round BF16 pairs with cvt.rn.bf16x2 and mul.rn.bf16x2 (the BF16 multiply Marlin uses). Only the order of the\n// FP32 sums of squares may differ.",
     "// Rounding follows stock SGLang's Marlin path: each GEMM output is rounded to BF16, then scaled by the BF16 global scale in\n// BF16 (cvt.rn.bf16x2, mul.rn.bf16x2); SiLU times up rounds once; the post-expert norm and the weighted sum run in FP32\n// in slot order, as stock's Triton finalize. Only the order of the FP32 sums inside each GEMM and of the sums of squares may differ.",
     'opt'),
    ('python/sglang/srt/layers/muse_spark/muse_spark_verify_attn.cu',
     "The layout follows the same work: whole 128-byte rows with both KV heads per CTA, one\n// 64-row wgmma tile per KV head (8 tokens x 8 query heads), a flat split of all requests' keys with a start charge per\n// request, page-table entries by 4-byte cp.async ahead of the row copies, L2::evict_first on K/V, and a fresh PV\n// accumulator per tile.",
     "The layout follows the same work: whole 128-byte rows with both KV heads per CTA, one\n// 64-row wgmma tile per KV head, a flat split of all requests' keys with a start charge per request, 4-byte cp.async page-table\n// entries ahead of the row copies, L2::evict_first on K/V, a fresh PV accumulator per tile.",
     'opt'),
    ('python/sglang/srt/layers/muse_spark/muse_spark_prefill_attn.cu',
     '// Modified by team maxgrev (Nov 2026): attn_fwd variant 43 and its K/V staging, cut for SGLang prefill on full layers:\n// ragged batches, any page size, BF16 out, no key splits, the row sum of FP32 P before rounding (as FA3). QK^T and P.V\n// sum in FP32 (.f32.e4m3.e4m3); softmax in FP32 with ex2.approx.ftz.f32; P rounded to E4M3 as FA3; O / l to BF16 once.',
     '// Modified by team maxgrev (Nov 2026): attn_fwd variant 43 and its K/V staging, cut for SGLang prefill on full layers:\n// ragged batches, any page size, BF16 out, no key splits. QK^T and P.V sum in FP32 (.f32.e4m3.e4m3); the row sum of FP32 P\n// before rounding, softmax in FP32 with ex2.approx.ftz.f32, P rounded to E4M3, O / l to BF16 once (all as FA3).',
     'opt'),
    ('python/sglang/srt/models/muse_spark.py',
     "# Patch RB: every input of this test is the same on every rank (row count, agreed set-up, config); MSOKC_RB=0: today's calls.",
     "# Patch RB: the same on every rank; MSOKC_RB=0: today's calls.",
     'opt'),
    ('python/sglang/srt/models/muse_spark.py',
     "# Patch RBO: every input of this test is the same on every rank (row count, agreed set-up, config); MSOKC_RBO=0: today's calls.",
     "# Patch RBO: the same on every rank; MSOKC_RBO=0: today's calls.",
     'opt'),
    ('python/sglang/srt/layers/communication/muse_spark_ce.py',
     '    """Patch RB: a property of the forward\'s row count and of the set-up all ranks agreed on: 16,384 rows on an OPF layer."""\n',
     '',
     'opt'),
    ('python/sglang/srt/layers/communication/muse_spark_ce.py',
     '    """Patch RB: my rows\' o_proj, boundary and pooler a band at a time; after each band one flag a peer (channel 1 + band, OPF\'s handle),\n    and my copy stream pulls the peers\' band into today\'s gather layout while main runs the next band. Each pooled row is the same call\n    on the same row as today\'s (row-wise kernels; GEMMs at 512 rows read bit-equal on H200). Region b is layer parity, as in _full_oproj.\n    The caller joins _rb[2] before reading the pooled rows."""',
     '    """Patch RB: o_proj, boundary and pooler a band at a time; my copy stream pulls each peer\'s band. Each pooled row is the same call\n    on the same row as today\'s (row-wise kernels; GEMMs at 512 rows read bit-equal on H200). The caller joins _rb[2] before reading."""',
     'opt'),
    ('python/sglang/srt/layers/communication/muse_spark_ce.py',
     '    """Patch RBO: the experts write my partial of all rows into my symmetric buffer; after it my copy stream pulls each peer\'s\n    partial of my rows a band at a time (flag on channel 5) while main sums a band (_reduce: FP32, rank order, one rounding),\n    unpools it and runs the FFN boundary. A peer rewrites its buffer after its next routes gather, which waits for every rank."""',
     '    """Patch RBO: my copy stream pulls each peer\'s partial of my rows a band at a time while main sums a band (_reduce: FP32, rank\n    order, one rounding), unpools it and runs the FFN boundary."""',
     'opt'),
    ('python/sglang/srt/layers/communication/muse_spark_seq_split.py',
     "# Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): new file. Sequence-split residual stream for\n# prefill chunks: each TP rank keeps 1/tp of the rows of the residual stream between the layer's collectives, so the\n# norm and residual kernels read and write 1/tp of the bytes. From FP32_MIN_TOKENS rows its sums are FP32 (below). Patch RTG (Nov 17).",
     "# Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): new file. Sequence-split residual stream for\n# prefill chunks: each TP rank keeps 1/tp of the rows between the layer's collectives. From FP32_MIN_TOKENS rows its sums\n# are FP32 (below). Patch RTG (Nov 17).",
     'opt'),
    ('python/sglang/srt/layers/communication/muse_spark_seq_split.py',
     "# Patch RTG: each rank routes its own rows, then one gather moves the routes as int32 words; NCCL copies them bit for bit,\n# so every rank holds the tensors stock's routing of all T rows writes. Only from SEQ_SPLIT_MIN_TOKENS rows; MSOKC_RTG=0 restores the logits gather.",
     "# Patch RTG (MSOKC_RTG=0: the logits gather): each rank routes its own rows, then one gather moves the routes as int32 words;\n# NCCL copies them bit for bit, so every rank holds the tensors stock's routing of all T rows writes. From SEQ_SPLIT_MIN_TOKENS rows.",
     'opt'),
    ('python/sglang/srt/layers/communication/muse_spark_seq_split.py',
     "# Stage the partial in the pull buffer, then sum this rank's rows by the multimem load: FP32, one rounding. A block holds every\n        # rank's j-th run of at most _block_rows rows, so each rank's rows stay one run.",
     "# Stage the partial in the pull buffer, then sum this rank's rows by the multimem read: FP32, one rounding. Each rank's rows\n        # stay one run of at most _block_rows rows.",
     'opt'),
    ('python/sglang/srt/layers/muse_spark/muse_spark_decode_moe.cu',
     "// Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): the kernel reads Patch A's stages (F1 code\n// bits; gate/up in Patch A's K order, one block scale per lane quad and piece; down in natural order, a scale per 16-K\n// step), and rounds where stock SGLang's Marlin path rounds.",
     "// Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): the kernel reads Patch A's stages (F1 code bits;\n// gate/up in Patch A's K order with a block scale per lane quad and piece; down in natural order with a scale per 16-K step)\n// and rounds where stock SGLang's Marlin path rounds.",
     'opt'),
    ('python/sglang/srt/layers/muse_spark/muse_spark_router.cu',
     "// Muse's router logits [m, 256] as stock's MuseSpark1xRouter.forward_split2 forms them: the FP32 weight [256, 8192]\n// split into BF16 hi and lo parts ([256, 8192] each, row-major), x (BF16) times both with FP32 sums. One launch: a cluster splits K and adds in rank order.",
     "// Muse's router logits [m, 256] as stock's MuseSpark1xRouter.forward_split2 forms them: the FP32 weight [256, 8192] split into\n// BF16 hi and lo parts, x (BF16) times both with FP32 sums. One launch: a cluster splits K and adds in rank order.",
     'opt'),
    ('python/sglang/srt/layers/muse_spark/muse_spark_small_gemm.cu',
     "// y [m, n] = x [m, k] @ w [n, k]^T in BF16 with FP32 sums, for few rows of x (decode and verify steps). A cluster\n// of S CTAs splits K; each CTA streams its share of a 64-row weight tile and of x by TMA into a ring of ST stages and\n// multiplies with wgmma (the weight rows are wgmma's M, the tokens its N = BN); the partial sums meet in distributed shared memory and add in rank order.",
     '// y [m, n] = x [m, k] @ w [n, k]^T in BF16 with FP32 sums, for few rows of x (decode and verify steps). A cluster of S CTAs\n// splits K; each CTA streams its share of a 64-row weight tile and of x by TMA into a ring of ST stages and multiplies with\n// wgmma (weight rows are M, tokens are N = BN); the partial sums meet in distributed shared memory and add in rank order.',
     'opt'),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.py',
     "# patch NARB: KEEP[r], rows request r keeps in a verify of 8 rows a request (the DFlash worker writes it); VERIFY: a target\n# verify forward runs (the model's forward sets it)",
     '# patch NARB: KEEP[r], rows request r keeps in a verify of 8 rows a request (the worker writes it); VERIFY: a target verify runs',
     'opt'),
    ('python/sglang/srt/speculative/msokc_prompt_lookup.py',
     "    for s in tl.static_range(S):  # the drafter's own support: its walk's running probability, summed\n",
     '    for s in tl.static_range(S):\n',
     'opt'),
    ('python/sglang/srt/speculative/msokc_prompt_lookup.py',
     '  # the merge fills from it as from a hit, and raises the narrow cut to the filled slots\n',
     '  # the merge fills from it\n',
     'opt'),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     'for (int j = 0; j < N / 8; ++j) {\n        // as stock: Marlin rounds gate and up to BF16, then SiLU(gate) * up runs in FP32 and rounds once\n',
     'for (int j = 0; j < N / 8; ++j) {\n        // as stock: gate, up rounded to BF16; SiLU(gate) * up in FP32, rounded once\n',
     'opt'),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     'for (int j = 0; j < 16; ++j) {\n        // as stock: Marlin rounds gate and up to BF16, then SiLU(gate) * up runs in FP32 and rounds once\n',
     'for (int j = 0; j < 16; ++j) {\n        // as stock: gate, up rounded to BF16; SiLU(gate) * up in FP32, rounded once\n',
     'opt'),
    ('python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.cu',
     '    // down projection: y = bf16(acc * scale), as Marlin writes it; the staged tile is [128 tokens][128 output columns] per pass\n',
     '    // down projection: y = bf16(acc * scale), as Marlin writes it\n',
     'opt'),
    ('python/sglang/srt/layers/attention/flashattention_backend.py',
     "# Muse Spark's verify attention: 8 draft tokens a request over an FP8 E4M3 cache, page size 1, head dim 64, 2 KV and 16 query heads a rank.",
     "# Muse Spark's verify attention: 8 draft tokens a request, FP8 E4M3 cache, page size 1, head dim 64.",
     'opt'),
    ('python/sglang/srt/layers/communication/muse_spark_seq_split.py',
     "# Patch TAPS (MSOKC_TAPS=0: off, read once): prefill taps stay on own rows from TAPS_MIN rows (ROWS_LINEAR_MIN_TOKENS,\n# the fewest the drafter's projection reads on own rows); TAPS_OWN holds the last such taps and their group.",
     "# Patch TAPS (MSOKC_TAPS=0: off, read once): prefill taps stay on own rows from TAPS_MIN rows (the fewest the drafter's\n# projection reads on own rows); TAPS_OWN holds the last such taps and their group.",
     'opt'),
]


# Not comment-only: apply with --ast, and only if you accept the note beside it. The import sits in _sig_ok's try block, a probe:
# a torch without reduce_partials makes it raise, _caps False, and pull3 falls back to mix. With the line gone that torch
# would pass the probe and fail later in _reduce. Neutral only where torch has reduce_partials (the judge's must, for _reduce).
BLOCKS_AST = [
    ("python/sglang/srt/layers/communication/muse_spark_ce.py",
     "            from torch.distributed._symmetric_memory import reduce_partials\n            pad = int(",
     "            pad = int(", ""),
]


def main(argv):
    check = "--check" in argv
    args = [a for a in argv[1:] if a not in ("--check", "--ast")]
    blocks = BLOCKS + (BLOCKS_AST if "--ast" in argv else [])
    if len(args) != 1:
        print(__doc__)
        return 2
    tree = args[0]
    texts, saved, state, bad = {}, {}, [], []
    for i, (f, old, new, flag) in enumerate(blocks):
        p = os.path.join(tree, f)
        if f not in texts:
            if not os.path.isfile(p):
                bad.append("block %d: no file %s" % (i, f))
                continue
            texts[f] = open(p, encoding="utf-8").read()
            saved[f] = 0
        t = texts[f]
        n = t.count(old)
        if n == 1:
            texts[f] = t.replace(old, new)
            saved[f] += len(old.encode()) - len(new.encode())
            state.append("applied")
        elif n == 0 and new in t:
            state.append("already")
        elif n == 0 and flag == "opt":
            state.append("n/a")
            print("block %d (%s): n/a, text not in this tree" % (i, f.split("/")[-1]))
        else:
            bad.append("block %d in %s: old text found %d times, new text %s" % (i, f, n, "present" if new in t else "absent"))
    if bad:
        print("\n".join(bad))
        print("FAILED: nothing written")
        return 2
    total = 0
    for f in sorted(saved):
        print("%8d  %s" % (saved[f], f))
        total += saved[f]
    print("%8d  total; applied %d, already applied %d, n/a %d%s" % (total, state.count("applied"), state.count("already"), state.count("n/a"), " (check only)" if check else ""))
    if not check:
        for f, t in texts.items():
            if saved[f]:
                open(os.path.join(tree, f), "w", encoding="utf-8").write(t)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
