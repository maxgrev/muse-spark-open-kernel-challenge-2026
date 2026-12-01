// Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
//
// Target-verify attention for Muse Spark's full-attention layers on Hopper (SM90) over the FP8 E4M3 paged KV cache:
// 8 query tokens per request, 16 query heads and 2 KV heads per GPU, head dim 64, page size 1, causal. It replaces
// FA3's prepare, main and combine kernels for that one case; flashattention_backend.py falls back to FA3 for any other.
//
// Provenance. The wgmma wrappers, the matrix descriptor, the 128B-swizzled K/V stage, the V^T transpose (ldmatrix.trans,
// byte permutes, stmatrix) and the packing of P into the PV wgmma's A fragment are adapted from
// github.com/gauravjain14/muse-okc-submissions (commit 30a2bcf), muse_attention_decode/
// 05_batched_sliding_clusters_and_fp16_softmax/build.py (run8, wg_tile), Copyright 2026 Gaurav Jain, licensed under the
// Apache License, Version 2.0. The layout follows the same work: whole 128-byte rows with both KV heads per CTA, one
// 64-row wgmma tile per KV head (8 tokens x 8 query heads), a flat split of all requests' keys with a start charge per
// request, page-table entries by 4-byte cp.async ahead of the row copies, L2::evict_first on K/V, and a fresh PV
// accumulator per tile.
// Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): attention only (no fused QK-norm, KV store or
// gate); FA3's softmax steps in FP32; FP32 split partials and a separate combine kernel.
//
// Numerics, step by step against FA3 (sgl-attn f89bc230: hopper/softmax.h, mainloop_fwd_sm90_tma_gmma_ws.hpp):
//   S = Q K^T on E4M3 wgmma with FP32 sums (wgmma .f32.e4m3.e4m3), as FA3;
//   the row max of the raw scores in FP32; c = softmax_scale * log2(e);
//   P = ex2.approx.ftz(S c - (max c - 8)) in FP32, so P lies in (0, 256], as FA3 (Max_offset 8);
//   the row sums of P in FP32 before rounding, as FA3;
//   P to E4M3 by cvt.rn.satfinite (round to nearest), as FA3's convert_type_out;
//   O: P V on E4M3 wgmma into a fresh FP32 accumulator per 64-key tile, folded as O = O 2^(c (m_old - m_new)) + PV in
//      FP32 registers (FA3 chains O inside the tensor-core accumulator, whose sums keep fewer bits);
//   split partials (O, max, row sum) in FP32; the combine weighs them in FP32 and divides once; BF16 out, as FA3.
// No FP16 or BF16 arithmetic anywhere, and no approximation beyond FA3's own ex2.approx.
//
// Work split. Request b has n_b keys (cache_seqlens) and owns n_b + charge units; part c of G owns the units
// [floor(c NU / G), floor((c + 1) NU / G)) of all requests in order (NU = total). A part attends the keys of each
// request it meets (a segment) in 64-key tiles and writes one FP32 partial per segment, at slot c + b (unique: parts are
// ordered). The combine kernel finds the parts of each request with the same arithmetic.
//
// One part per CTA, two CTAs per SM, 256 threads: warpgroup h attends KV head h (rows = 8 tokens x 8 query heads); all
// 256 threads copy whole 128-byte K and V rows into a ring of VA_DST stages, VA_DST - 1 tiles ahead of the math, and
// the page-table entries of each tile VA_DST - 1 tiles ahead of its rows. Every read stays below cache_seqlens.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef VA_DST
#define VA_DST 5  // K/V ring stages
#endif
#ifndef VA_EVICT
#define VA_EVICT 1  // L2::evict_first on the K/V row copies
#endif
#ifndef VA_ABL
#define VA_ABL 0  // tests only: 1 skips the tile math (copies and barriers only; wrong output)
#endif
#ifndef VA_LATEISSUE
#define VA_LATEISSUE 0  // 1: issue the next tile's copies after this tile's QK wgmma and V^T, under the wgmma's latency
#endif
#ifndef VA_PVSPLIT
#define VA_PVSPLIT 0  // 1: P V's first 32-key step goes to the tensor cores before the second block's exps (E4M3 P only)
#endif
#ifndef VA_TPI2
#define VA_TPI2 0  // 1: one wait, fence and CTA barrier per two tiles (needs VA_DST >= 6: four tiles stay in flight)
#endif
#ifndef VA_PV16
#define VA_PV16 0  // 1: P V in FP16 (P rounded to FP16, V turned exactly from E4M3, FP32 sums), above FA3's E4M3 P; for a
                   // strict reading of "only queries may be E4M3". 0: P in E4M3 as FA3 rounds it (stock precision).
#endif

namespace va {
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;

constexpr int HD = 64, QH = 16, KVH = 2, LQ = 8;
constexpr int TT = 64;                  // keys per tile
constexpr int DST = VA_DST;
constexpr int PTS = DST <= 5 ? 8 : 16;  // page-table ring slots: the prologue holds 2 (DST - 1) tiles' entries at once
constexpr int ROWB = KVH * HD;          // bytes per cache row: both KV heads
constexpr int VOFF = TT * ROWB;         // the V rows follow the K rows in a stage
constexpr int STG = 2 * TT * ROWB;      // 16 KB per stage
constexpr int VTB = 2048;               // one 32-key block of V^T: 8 n-groups x 2 k-chunks x 128 B
// per warpgroup: V^T (E4M3, two 32-key blocks), or V in FP16 (64 keys x 128 bytes, 128B swizzle) for VA_PV16
constexpr int VWG = VA_PV16 ? TT * HD * 2 : 2 * VTB;
constexpr int NT = 256;                 // two warpgroups
constexpr int MAXB = 64;                // requests per call (the host checks)
constexpr int SMEM = 1024 + DST * STG + KVH * VWG + PTS * TT * 4 + MAXB * 16 + 16;
static_assert(PTS >= 2 * (DST - 1) && PTS >= DST && (PTS & (PTS - 1)) == 0, "page-table ring");
static_assert(!VA_TPI2 || DST >= 6, "two tiles per barrier: four tiles in flight need six stages");
constexpr int CMAXP = 512;              // parts per request the combine holds (the host checks G <= CMAXP)

#define NEG_INF __int_as_float(0xff800000)

struct Params {
  const unsigned char* q;   // [8B][16][64] E4M3
  const unsigned char* k;   // cache rows of 128 bytes (KV head 0, then 1), back to back (the host checks)
  const unsigned char* v;
  const int* pt;            // page table: token slots, pt_stride ints between requests
  const int* lens;          // cache_seqlens [B]
  float* wo;                // partial O [slot][2][64 rows][64]
  float2* wml;              // partial (max offset, row sum) [slot][2][64 rows]
  __nv_bfloat16* out;       // [8B][16][64]
  long long pt_stride;
  int B, G, charge, max_len;
  int window;               // sliding layers: each query sees itself and the `window` keys before it; -1: no window
  float scl;                // softmax_scale * log2(e)
};

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(u32 dst, const void* src, int bytes) {
#if VA_EVICT
  // The policy is made next to each copy, as gauravjain14's builds do: one made before the loop and kept live across it
  // came out of ptxas 13.0.88 as a copy that faults (illegal instruction).
  u64 pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src), "r"(bytes),
               "l"(pol) : "memory");
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void cp4(u32 dst, const void* src, int bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ u32 e4m3x2(float lo, float hi) {
  u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return (u32)r;
}
__device__ __forceinline__ u32 e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
__device__ __forceinline__ u32 f16x2(float lo, float hi) {   // VA_PV16: P to FP16, round to nearest
  u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x2_to_f16x2(u32 v) {   // VA_PV16: two E4M3 bytes to FP16, exact
  u32 r; asm("{\n.reg .b16 t;\nmov.b16 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(r) : "h"((u16)v)); return r;
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
// sm90 wgmma shared-memory matrix descriptor; mode 0 = no swizzle, 1 = 128B swizzle.
__device__ __forceinline__ u64 gdesc(u32 addr, u32 lbo, u32 sbo, u32 mode) {
  return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | ((u64)mode << 62);
}
// D[64x64] (+)= A[64x32 k] (registers, E4M3) * B[64 n x 32 k] (shared memory, K-major, E4M3), FP32 sums. ACC 0: D = A B.
template <int ACC> __device__ __forceinline__ void wg_n64(float (&d)[32], const u32 (&a)[4], u64 desc) {
  if (ACC)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                   "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  else
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
                   "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// VA_PV16: D[64x64] (+)= A[64x16 k] (registers, FP16) * B[16 k x 64 n] (shared memory, MN-major: V rows), FP32 sums.
template <int ACC> __device__ __forceinline__ void wg_n64h(float (&d)[32], const u32 (&a)[4], u64 desc) {
  if (ACC)
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                   "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  else
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
                   "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ uint4 lds16(u32 addr) {
  uint4 e;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(e.x), "=r"(e.y), "=r"(e.z), "=r"(e.w) : "r"(addr) : "memory");
  return e;
}
__device__ __forceinline__ void sts16(u32 addr, u32 a, u32 b, u32 c, u32 d) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void ldsm4t(u32 addr, u32& a, u32& b, u32& c, u32& d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm4(u32 addr, u32 a, u32 b, u32 c, u32 d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ int4 lds4(u32 addr) {
  int4 e;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(e.x), "=r"(e.y), "=r"(e.z), "=r"(e.w) : "r"(addr) : "memory");
  return e;
}

// The split, shared by both kernels: a request of n = min(max(len, 0), max_len) keys attends its last
// e = min(n, window + 8) keys (all n without a window) and owns e + charge units.
__device__ __forceinline__ int clamp_len(const Params& p, int b) { return min(max(__ldg(p.lens + b), 0), p.max_len); }
__device__ __forceinline__ int eff_len(const Params& p, int n) { return p.window >= 0 ? min(n, p.window + LQ) : n; }

// ---- main kernel: one part per CTA ----
struct Seg { int b, k0, len, n; };  // request, first key (absolute), keys in this part, request length

__global__ void __launch_bounds__(NT, 2) va_main(const Params p) {
  extern __shared__ unsigned char smraw[];
  const u32 raw_s = smem_u32(smraw);
  const u32 base = (raw_s + 1023u) & ~1023u;                    // 128B-swizzle atoms need 1 KB alignment
  unsigned char* sm = smraw + (base - raw_s);
  const u32 ring_s = base;                                      // [DST][STG]
  const u32 vt_s = base + DST * STG;                            // [2 warpgroups][VWG]
  const u32 ptr_s = vt_s + KVH * VWG;                           // [PTS][TT] page-table entries
  Seg* seg = (Seg*)(sm + DST * STG + KVH * VWG + PTS * TT * 4);   // [MAXB]
  int* misc = (int*)(seg + MAXB);                               // segment count, tile count

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = warp >> 2, wgw = warp & 3, g = lane >> 2, tig = lane & 3;
  const int c = blockIdx.x;

  // 1. This part's segments (warp 0): units of up to 64 requests by two 32-lane scans.
  if (warp == 0) {
    const int B = p.B, C = p.charge;
    const int n0 = lane < B ? clamp_len(p, lane) : 0, n1 = lane + 32 < B ? clamp_len(p, lane + 32) : 0;
    const int e0 = eff_len(p, n0), e1 = eff_len(p, n1);
    const int u0 = lane < B ? e0 + C : 0, u1 = lane + 32 < B ? e1 + C : 0;
    int x0 = u0, x1 = u1;   // inclusive scans: the end of each request's units
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y0 = __shfl_up_sync(0xffffffffu, x0, o), y1 = __shfl_up_sync(0xffffffffu, x1, o);
      if (lane >= o) { x0 += y0; x1 += y1; }
    }
    x1 += __shfl_sync(0xffffffffu, x0, 31);
    const u32 NU = (u32)__shfl_sync(0xffffffffu, x1, 31);
    const u32 c0 = (u32)c * NU / (u32)p.G, c1 = (u32)(c + 1) * NU / (u32)p.G;
    // a request's keys n - e .. n - 1 sit at units [x - e, x)
    const int lo0 = max((int)c0, x0 - e0), hi0 = min((int)c1, x0);
    const int lo1 = max((int)c0, x1 - e1), hi1 = min((int)c1, x1);
    const bool f0 = lane < B && hi0 > lo0, f1 = lane + 32 < B && hi1 > lo1;
    const u32 bal0 = __ballot_sync(0xffffffffu, f0), bal1 = __ballot_sync(0xffffffffu, f1);
    const u32 below = (1u << lane) - 1u;
    if (f0) seg[__popc(bal0 & below)] = Seg{lane, n0 - x0 + lo0, hi0 - lo0, n0};
    if (f1) seg[__popc(bal0) + __popc(bal1 & below)] = Seg{lane + 32, n1 - x1 + lo1, hi1 - lo1, n1};
    int nt = (f0 ? (hi0 - lo0 + TT - 1) / TT : 0) + (f1 ? (hi1 - lo1 + TT - 1) / TT : 0);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) nt += __shfl_xor_sync(0xffffffffu, nt, o);
    if (lane == 0) { misc[0] = __popc(bal0) + __popc(bal1); misc[1] = nt; }
  }
  __syncthreads();
  const int nseg = misc[0], NTL = misc[1];
  if (NTL == 0) return;   // uniform: this part owns no keys

  // Copy roles. Thread: token quad ctq, K or V (cisv), 16-byte chunk cch; it copies chunk cch of tokens ctok..ctok+3
  // of each tile. The 128B swizzle puts chunk x of token t at t * 128 + ((x ^ (t & 7)) << 4), and (ctok + j) & 7 is
  // 4 ctq + j.
  const int ctq = lane >> 4, cisv = (lane >> 3) & 1, cch = lane & 7;
  const int ctok = warp * 8 + ctq * 4;
  const u64 cbase = (u64)(cisv ? p.v : p.k) + (u64)(cch * 16);   // row r's chunk: cbase + 128 r (one IMAD.WIDE)
  // Destinations: this thread's chunk j of the stage at kvd + cdj[j]. kvd is a per-thread register (the stage base plus
  // this thread's offset), so ptxas never splits it into a uniform register: its [R + UR] copy form with an L2 cache
  // hint faulted (illegal instruction) on the H200 with ptxas 13.0.88.
  u32 cdj[4];
  const u32 cd0 = (u32)(cisv * VOFF + ctok * ROWB + ((cch ^ (4 * ctq)) << 4));
#pragma unroll
  for (int j = 0; j < 4; ++j) cdj[j] = (u32)(cisv * VOFF + (ctok + j) * ROWB + ((cch ^ (4 * ctq + j)) << 4)) - cd0;

  // Producer cursors over this part's tiles: K/V rows (kv*) and page-table entries (pe*), DST - 1 tiles apart.
  // seg index, key offset of the tile in the segment, keys in the segment, and the segment's first page-table entry.
  int kvs = 0, kvo = 0, kvn = seg[0].len;
  int pes = 0, peo = 0, pen = kvn;
  const int* per = p.pt + (long long)seg[0].b * p.pt_stride + seg[0].k0;
  auto pe_next = [&]() {   // uniform
    peo += TT;
    if (peo >= pen && pes < nseg) {
      peo = 0;
      if (++pes < nseg) { const Seg sg = seg[pes]; pen = sg.len; per = p.pt + (long long)sg.b * p.pt_stride + sg.k0; }
      else pen = 0;
    }
  };
  auto kv_next = [&]() {   // uniform
    kvo += TT;
    if (kvo >= kvn && kvs < nseg) {
      kvo = 0;
      kvn = ++kvs < nseg ? seg[kvs].len : 0;
    }
  };
  // entries of the pe-cursor's tile into ring slot sl (threads 0..63, one 4-byte entry each; zero past the segment)
  auto issue_pt = [&](int sl) {
    if (tid < TT) {
      const bool ok = peo + tid < pen;
      cp4(ptr_s + (u32)((sl * TT + tid) * 4), ok ? (const void*)(per + peo + tid) : (const void*)p.pt, ok ? 4 : 0);
    }
  };
  // K/V rows of the kv-cursor's tile (entries in slot pl) into the stage at kvd; keys past the segment are zero-filled
  u32 kvd = ring_s + cd0;
  const u32 kvd_end = ring_s + (u32)(DST * STG) + cd0;
  auto issue_kv = [&](int pl) {
    const int lim = kvn - kvo - ctok;   // tokens j < lim are keys of this part (kvn = 0 past the last segment)
    const int4 e = lds4(ptr_s + (u32)((pl * TT + ctok) * 4));
    const int ev[4] = {e.x, e.y, e.z, e.w};
#pragma unroll
    for (int j = 0; j < 4; ++j)
      cp16(kvd + cdj[j], (const void*)(cbase + (u64)(u32)ev[j] * 128ull), j < lim ? 16 : 0);
    kvd += STG;
    if (kvd == kvd_end) kvd = ring_s + cd0;
  };

  // 2. Prologue: entries of tiles 0..DST-2 (one round trip), then their rows, each group also carrying the entries of
  // the tile DST - 1 later. (VA_TPI2: DST - 2 tiles, each carrying the entries of the tile DST - 2 later.)
#if VA_TPI2
  constexpr int PRO = DST - 2;
#pragma unroll 1
  for (int i = 0; i < PRO; ++i) {
    issue_pt(i);
    pe_next();
  }
  cp_commit();
#else
#pragma unroll 1
  for (int i = 0; i < DST - 1; ++i) {
    issue_pt(i);
    pe_next();
  }
  cp_commit();
#endif

  // Q fragments of this warpgroup's rows: row 16 wgw + 8 rh + g = token 2 wgw + rh, query head 8 h + g.
  u32 qa[2][4];
  auto load_q = [&](int b) {
    const unsigned char* qb = p.q + ((long long)(b * LQ + 2 * wgw) * QH + 8 * h + g) * HD + 4 * tig;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int r = 0; r < 4; ++r)
        qa[ks][r] = __ldg((const u32*)(qb + (r & 1) * (QH * HD) + 32 * ks + 16 * (r >> 1)));
  };
  load_q(seg[0].b);

  cp_wait<0>();
  __syncthreads();   // entries of tiles 0..DST-2 visible
  const u32 ring_end = ring_s + (u32)(DST * STG);
#if VA_TPI2
#pragma unroll 1
  for (int i = 0; i < PRO; ++i) {
    issue_kv(i);
    issue_pt(i + PRO);
    cp_commit();
    kv_next();
    pe_next();
  }
#else
#pragma unroll 1
  for (int i = 0; i < DST - 1; ++i) {
    issue_kv(i);
    issue_pt(i + DST - 1);
    cp_commit();
    kv_next();
    pe_next();
  }
#endif

  // 3. Consumer state.
  float o[32], m[2], l[2];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  m[0] = m[1] = NEG_INF;
  l[0] = l[1] = 0.f;
  const float scl = p.scl;
  const u32 vt_wg = vt_s + (u32)(h * VWG);
  const u64 kd = gdesc((u32)(h * 64), 16, 1024, 1);                     // + stage address >> 4
#if VA_PV16
  const u64 vd = gdesc(vt_wg, 16, 1024, 1);                              // V rows in FP16, 128B swizzle, MN-major
#else
  const u64 vd = gdesc(vt_wg, 128, 256, 0);
#endif
#if !VA_PV16
  const int lk = lane >> 3, lr = lane & 7;
  const u32 ldsm_off = (u32)(VOFF + (8 * lk + lr) * ROWB + (((h * 4 + wgw) ^ lr) << 4));
  const u32 stsm_a = vt_wg + (u32)((2 * wgw + (lk & 1)) * 256 + (lk >> 1) * 128 + lr * 16);
#endif
  int cs = 0, ct = 0;   // consumer: segment, tile in segment
  Seg cur = seg[0];

  u32 st = ring_s;      // the stage of tile it
#pragma unroll 1
  for (int it = 0; it < NTL; ++it) {
#if VA_TPI2
    if ((it & 1) == 0) {   // tiles it and it + 1 (empty past the end) have landed; it - 2 and it - 1 are done
      cp_wait<PRO - 2>();
      fence_async();
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 2; ++k) {   // tiles it + PRO + k into the stages tiles it - 2 + k used
        issue_kv((it + PRO + k) & (PTS - 1));
        issue_pt((it + 2 * PRO + k) & (PTS - 1));
        cp_commit();
        kv_next();
        pe_next();
      }
    }
#else
    cp_wait<DST - 2>();   // this thread's copies of tile it have landed
    fence_async();        // ... and are visible to the async proxy (wgmma)
    __syncthreads();      // everyone's copies of tile it; everyone is done with tile it - 1
#endif
#if VA_TPI2
#elif !VA_LATEISSUE || VA_ABL
    issue_kv((it + DST - 1) & (PTS - 1));   // tile it + DST - 1 into the stage tile it - 1 used
    issue_pt((it + 2 * DST - 2) & (PTS - 1));
    cp_commit();
    kv_next();
    pe_next();
#endif
#if !VA_ABL
    float s[32];
    wg_fence();
    {
      const u64 dk = kd + (st >> 4);
      wg_n64<0>(s, qa[0], dk);
      wg_n64<1>(s, qa[1], dk + 2);   // + 32 bytes along k
    }
    wg_commit();
#if VA_PV16
    {   // V of this head to FP16, exactly: thread = key kk and 32 dims (half hf); rows of 128 bytes, 128B swizzle
      const int tw = tid & 127, kk = tw >> 1, hf = tw & 1, sw = kk & 7;
      const u32 src = st + (u32)(VOFF + kk * ROWB);
      const uint4 a = lds16(src + (u32)(((h * 4 + 2 * hf) ^ sw) << 4));
      const uint4 b = lds16(src + (u32)(((h * 4 + 2 * hf + 1) ^ sw) << 4));
      const u32 w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      const u32 dst = vt_wg + (u32)(kk * 128);
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4)
        sts16(dst + (u32)(((4 * hf + c4) ^ sw) << 4), e4m3x2_to_f16x2(w[2 * c4] & 0xffffu), e4m3x2_to_f16x2(w[2 * c4] >> 16),
              e4m3x2_to_f16x2(w[2 * c4 + 1] & 0xffffu), e4m3x2_to_f16x2(w[2 * c4 + 1] >> 16));
    }
#else
    {   // V^T of this head: warp wgw transposes the 16 dims 16 wgw .. 16 wgw + 15 of both 32-key blocks
      u32 x[2][4];
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) ldsm4t(st + ldsm_off + (u32)(nb * 32 * ROWB), x[nb][0], x[nb][1], x[nb][2], x[nb][3]);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb)
        stsm4(stsm_a + (u32)(nb * VTB), prmt(x[nb][0], x[nb][1], 0x6420), prmt(x[nb][0], x[nb][1], 0x7531),
              prmt(x[nb][2], x[nb][3], 0x6420), prmt(x[nb][2], x[nb][3], 0x7531));
    }
#endif
    fence_async();   // V^T writes -> async proxy, before the warpgroup barrier below
#if VA_LATEISSUE && !VA_TPI2
    issue_kv((it + DST - 1) & (PTS - 1));   // as above, while the QK wgmma runs
    issue_pt((it + 2 * DST - 2) & (PTS - 1));
    cp_commit();
    kv_next();
    pe_next();
#endif
    wg_wait<0>();
    reg_fence(s);

    // mask: keys past this part's share of the segment, the causal edge (token j at position n - 8 + j sees keys
    // up to its own) and, on sliding layers, the window's left edge (keys from n - 8 + j - window on)
    {
      const int t0 = ct * TT, ka = cur.k0 + t0;   // the absolute key of this tile's first column
      const int W = p.window;
      const bool right = t0 + TT > cur.len || ka + TT > cur.n - 7;   // the tightest right limit is token 0's
      const bool left = W >= 0 && ka < cur.n - 1 - W;                 // the tightest left limit is token 7's
      if (right || left) {
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const int j = 2 * wgw + rh;
          const int hi = min(cur.len - t0, cur.n - 7 + j - ka);
          const int lo = W >= 0 ? cur.n - 8 + j - W - ka : -TT;
#pragma unroll
          for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int tt = 8 * i + 2 * tig + e;
              if (tt >= hi || tt < lo) s[4 * i + 2 * rh + e] = NEG_INF;
            }
        }
      }
    }
    // softmax, FA3's steps in FP32
    float alpha[2], negm[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      float mx[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) mx[i] = fmaxf(s[4 * i + 2 * rh], s[4 * i + 2 * rh + 1]);
#pragma unroll
      for (int st2 = 1; st2 < 8; st2 *= 2)
#pragma unroll
        for (int i = 0; i < 8; i += 2 * st2) mx[i] = fmaxf(mx[i], mx[i + st2]);
      float m0 = mx[0];
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
      const float mn = fmaxf(m[rh], m0);
      const float mc = mn == NEG_INF ? 0.f : mn;                 // FA3's Check_inf
      alpha[rh] = ex2((m[rh] - mc) * scl);                       // exp2f((max_prev - max_cur) * scale_log2)
      negm[rh] = mn == NEG_INF ? 0.f : -fmaf(mn, scl, -8.f);     // -(max * scale_log2 - Max_offset)
      m[rh] = mn;
    }
    float pv[32];
#if VA_PVSPLIT && !VA_PV16
    // keys 0..31: exps, E4M3 codes, PV step 0; then keys 32..63 while that wgmma runs (the same values and order)
    u32 pa[2][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) pv[i] = ex2(fmaf(s[i], scl, negm[(i >> 1) & 1]));
    pa[0][0] = e4m3x4(pv[0], pv[1], pv[4], pv[5]);
    pa[0][1] = e4m3x4(pv[2], pv[3], pv[6], pv[7]);
    pa[0][2] = e4m3x4(pv[8], pv[9], pv[12], pv[13]);
    pa[0][3] = e4m3x4(pv[10], pv[11], pv[14], pv[15]);
    bar_sync(1 + h, 128);   // this warpgroup's V^T is written and fenced
    float t[32];
    wg_fence();
    wg_n64<0>(t, pa[0], vd);
    wg_commit();
#pragma unroll
    for (int i = 16; i < 32; ++i) {   // asm volatile: stays after step 0's issue
      const float x = fmaf(s[i], scl, negm[(i >> 1) & 1]);
      asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(pv[i]) : "f"(x));
    }
    pa[1][0] = e4m3x4(pv[16], pv[17], pv[20], pv[21]);
    pa[1][1] = e4m3x4(pv[18], pv[19], pv[22], pv[23]);
    pa[1][2] = e4m3x4(pv[24], pv[25], pv[28], pv[29]);
    pa[1][3] = e4m3x4(pv[26], pv[27], pv[30], pv[31]);
    wg_fence();
    wg_n64<1>(t, pa[1], vd + (VTB >> 4));
    wg_commit();
    {   // FP32 row sums before rounding, in the default build's order
      float ls[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
      for (int i = 0; i < 32; ++i) ls[(i >> 1) & 1][(i >> 2) & 1] += pv[i];
      l[0] = fmaf(l[0], alpha[0], ls[0][0] + ls[0][1]);
      l[1] = fmaf(l[1], alpha[1], ls[1][0] + ls[1][1]);
    }
#else
#pragma unroll
    for (int i = 0; i < 32; ++i) pv[i] = ex2(fmaf(s[i], scl, negm[(i >> 1) & 1]));
    {
      float ls[2][2] = {{0.f, 0.f}, {0.f, 0.f}};   // two chains per row half
#pragma unroll
      for (int i = 0; i < 32; ++i) ls[(i >> 1) & 1][(i >> 2) & 1] += pv[i];
      l[0] = fmaf(l[0], alpha[0], ls[0][0] + ls[0][1]);
      l[1] = fmaf(l[1], alpha[1], ls[1][0] + ls[1][1]);
    }
#endif
#if VA_PVSPLIT && !VA_PV16
#elif VA_PV16
    u32 pa[4][4];   // the S fragment of keys 16 kb .. 16 kb + 15 is the A fragment of k-step kb (natural key order)
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const float* q = pv + 8 * kb;
      pa[kb][0] = f16x2(q[0], q[1]);
      pa[kb][1] = f16x2(q[2], q[3]);
      pa[kb][2] = f16x2(q[4], q[5]);
      pa[kb][3] = f16x2(q[6], q[7]);
    }
    bar_sync(1 + h, 128);   // this warpgroup's FP16 V is written and fenced
    float t[32];
    wg_fence();
    wg_n64h<0>(t, pa[0], vd);
#pragma unroll
    for (int kb = 1; kb < 4; ++kb) wg_n64h<1>(t, pa[kb], vd + (u64)(kb * 16 * 128 >> 4));   // + 16 keys of 128 bytes
    wg_commit();
#else
    u32 pa[2][4];
#pragma unroll
    for (int nb = 0; nb < 2; ++nb) {
      const float* q = pv + 16 * nb;
      pa[nb][0] = e4m3x4(q[0], q[1], q[4], q[5]);
      pa[nb][1] = e4m3x4(q[2], q[3], q[6], q[7]);
      pa[nb][2] = e4m3x4(q[8], q[9], q[12], q[13]);
      pa[nb][3] = e4m3x4(q[10], q[11], q[14], q[15]);
    }
    bar_sync(1 + h, 128);   // this warpgroup's V^T is written and fenced
    float t[32];
    wg_fence();
    wg_n64<0>(t, pa[0], vd);
    wg_n64<1>(t, pa[1], vd + (VTB >> 4));
    wg_commit();
#endif
    wg_wait<0>();
    reg_fence(t);
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = fmaf(o[i], alpha[(i >> 1) & 1], t[i]);
#endif  // !VA_ABL

    // segment end: write the partial, reset, load the next request's Q
    if (++ct * TT >= cur.len) {
      float lq[2];
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        float x = l[rh];
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        lq[rh] = x;
      }
      const long long slot = (long long)(c + cur.b) * KVH + h;
      float* wo = p.wo + slot * (64 * HD);
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int r = 16 * wgw + 8 * rh + g;
#if VA_PV16
#pragma unroll
        for (int i = 0; i < 8; ++i)   // natural dims 8 i + 2 tig, + 1
          *(float2*)(wo + r * HD + 8 * i + 2 * tig) = make_float2(o[4 * i + 2 * rh], o[4 * i + 2 * rh + 1]);
#else
#pragma unroll
        for (int I = 0; I < 4; ++I)   // dims 16 I + 4 tig .. + 3 (the PV columns' order, see the V^T layout)
          *(float4*)(wo + r * HD + 16 * I + 4 * tig) =
              make_float4(o[8 * I + 2 * rh], o[8 * I + 4 + 2 * rh], o[8 * I + 2 * rh + 1], o[8 * I + 5 + 2 * rh]);
#endif
        if (tig == 0) p.wml[slot * 64 + r] = make_float2(m[rh] == NEG_INF ? NEG_INF : fmaf(m[rh], scl, -8.f), lq[rh]);
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) o[i] = 0.f;
      m[0] = m[1] = NEG_INF;
      l[0] = l[1] = 0.f;
      ct = 0;
      if (++cs < nseg) {
        cur = seg[cs];
        load_q(cur.b);
      }
    }
    st = st + STG == ring_end ? ring_s : st + STG;
  }
}

// ---- combine kernel: one CTA per (request, KV head, R rows), 128 threads ----
// R = 8, 4, 2 or 1 rows per CTA (more CTAs when a request has many parts); S = 8 / R part lanes per row. Every
// (max offset, row sum) of the request's parts is loaded at once into shared memory; weights 2^(m - M) in FP32; O is
// summed over parts with S lanes per row and four loads in flight per lane, then the lanes are added in a fixed order.
template <int R>
__global__ void __launch_bounds__(128) va_combine(const Params p) {
  constexpr int S = 8 / R;
  __shared__ float2 sml[CMAXP * R];      // [part][row]: (max offset, row sum), then (weight, row sum)
  __shared__ float sM[R], sL[R];
  __shared__ float4 sacc[R * S * 16];
  const int b = blockIdx.x, h = blockIdx.y, r0 = blockIdx.z * R;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int B = p.B, C = p.charge;
  // the same scan as va_main (each warp computes it)
  const int n0 = lane < B ? eff_len(p, clamp_len(p, lane)) : 0, n1 = lane + 32 < B ? eff_len(p, clamp_len(p, lane + 32)) : 0;
  int x0 = lane < B ? n0 + C : 0, x1 = lane + 32 < B ? n1 + C : 0;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y0 = __shfl_up_sync(0xffffffffu, x0, o), y1 = __shfl_up_sync(0xffffffffu, x1, o);
    if (lane >= o) { x0 += y0; x1 += y1; }
  }
  x1 += __shfl_sync(0xffffffffu, x0, 31);
  const u32 NU = (u32)__shfl_sync(0xffffffffu, x1, 31);
  const int xe = __shfl_sync(0xffffffffu, b < 32 ? x0 : x1, b & 31);   // end of request b's units
  const int nb = __shfl_sync(0xffffffffu, b < 32 ? n0 : n1, b & 31);   // keys request b attends
  const u32 G = (u32)p.G;
  // parts holding units [xe - nb, xe): part(x) = floor(((x + 1) G - 1) / NU); empty parts between them hold nothing
  const int cf = nb > 0 ? (int)(((u64)(xe - nb + 1) * G - 1) / NU) : 0;
  const int np = nb > 0 ? (int)(((u64)xe * G - 1) / NU) - cf + 1 : 0;
  for (int i = tid; i < np * R; i += 128) {
    const int jj = i / R, rr = i - jj * R, c = cf + jj;
    float2 v = make_float2(NEG_INF, 0.f);
    if ((u32)(c + 1) * NU / G > (u32)c * NU / G) v = p.wml[((long long)(c + b) * KVH + h) * 64 + r0 + rr];
    sml[i] = v;
  }
  __syncthreads();
  for (int rr = warp; rr < R; rr += 4) {
    float M = NEG_INF;
    for (int jj = lane; jj < np; jj += 32) M = fmaxf(M, sml[jj * R + rr].x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    float L = 0.f;
    for (int jj = lane; jj < np; jj += 32) {
      float2& v = sml[jj * R + rr];
      const float w = M == NEG_INF ? 0.f : ex2(v.x - M);   // 0 for an empty part (its max offset is -inf)
      v.x = w;
      L = fmaf(v.y, w, L);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) L += __shfl_xor_sync(0xffffffffu, L, o);
    if (lane == 0) { sM[rr] = M; sL[rr] = L; }
  }
  __syncthreads();
  const int ck = tid & 15, q = tid >> 4, rr = q / S, ps = q - rr * S, r = r0 + rr;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
  for (int jj = ps; jj < np; jj += S) {
    const float w = sml[jj * R + rr].x;
    if (w != 0.f) {
      const long long slot = (long long)(cf + jj + b) * KVH + h;
      const float4 v = *(const float4*)(p.wo + slot * (64 * HD) + r * HD + 4 * ck);
      acc.x = fmaf(v.x, w, acc.x); acc.y = fmaf(v.y, w, acc.y); acc.z = fmaf(v.z, w, acc.z); acc.w = fmaf(v.w, w, acc.w);
    }
  }
  if (S > 1) {
    sacc[(rr * S + ps) * 16 + ck] = acc;
    __syncthreads();
    if (ps == 0) {
#pragma unroll
      for (int k = 1; k < S; ++k) {
        const float4 v = sacc[(rr * S + k) * 16 + ck];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
      }
    }
  }
  if (ps != 0) return;
  float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
  const float L = sL[rr];
  if (sM[rr] != NEG_INF && L > 0.f) {
    y.x = __fdiv_rn(acc.x, L); y.y = __fdiv_rn(acc.y, L); y.z = __fdiv_rn(acc.z, L); y.w = __fdiv_rn(acc.w, L);
  }
  // row r = token r / 8, query head 8 h + r % 8
  __nv_bfloat162 lo = __floats2bfloat162_rn(y.x, y.y), hi = __floats2bfloat162_rn(y.z, y.w);
  uint2 ov;
  ov.x = *(u32*)&lo;
  ov.y = *(u32*)&hi;
  *(uint2*)(p.out + ((long long)(b * LQ + (r >> 3)) * QH + 8 * h + (r & 7)) * HD + 4 * ck) = ov;
}

}  // namespace va

// ---- host side: raw pointers from Python ----
static int g_grid = 0;

int va_init() {
  if (cudaFuncSetAttribute(va::va_main, cudaFuncAttributeMaxDynamicSharedMemorySize, va::SMEM) != cudaSuccess) return -1;
  int dev = 0, sms = 0, occ = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return -2;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return -3;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, va::va_main, va::NT, va::SMEM) != cudaSuccess) return -4;
  g_grid = sms * occ;
  return g_grid;
}

int va_smem() { return va::SMEM; }
int va_max_b() { return va::MAXB; }
int va_regs(int which) {
  cudaFuncAttributes a;
  if (cudaFuncGetAttributes(&a, which ? (const void*)va::va_combine<8> : (const void*)va::va_main) != cudaSuccess) return -1;
  return a.numRegs * 1000 + (int)(a.localSizeBytes);
}

// slots: G + B partial slots, each 2 x 64 rows x (64 + 2) floats
int64_t va_ws_bytes(int G, int maxb) { return (int64_t)(G + maxb) * va::KVH * 64 * (va::HD + 2) * 4; }

int va_run(int64_t q, int64_t k, int64_t v, int64_t pt, int64_t lens, int64_t ws, int64_t out, int64_t pt_stride,
           int B, int G, int charge, int max_len, int maxb, int window, double scl, int64_t stream_) {
  if (B < 1 || B > va::MAXB || B > maxb || G < 1 || G > va::CMAXP) return -1;
  va::Params p;
  p.q = (const unsigned char*)q;
  p.k = (const unsigned char*)k;
  p.v = (const unsigned char*)v;
  p.pt = (const int*)pt;
  p.lens = (const int*)lens;
  p.wo = (float*)ws;
  p.wml = (float2*)((float*)ws + (int64_t)(G + maxb) * va::KVH * 64 * va::HD);
  p.out = (__nv_bfloat16*)out;
  p.pt_stride = pt_stride;
  p.B = B;
  p.G = G;
  p.charge = charge;
  p.max_len = max_len;
  p.window = window;
  p.scl = (float)scl;
  cudaStream_t stream = (cudaStream_t)stream_;
  va::va_main<<<G, va::NT, va::SMEM, stream>>>(p);
  if (B >= 16) va::va_combine<8><<<dim3(B, va::KVH, 8), 128, 0, stream>>>(p);
  else if (B >= 8) va::va_combine<4><<<dim3(B, va::KVH, 16), 128, 0, stream>>>(p);
  else if (B >= 4) va::va_combine<2><<<dim3(B, va::KVH, 32), 128, 0, stream>>>(p);
  else va::va_combine<1><<<dim3(B, va::KVH, 64), 128, 0, stream>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
