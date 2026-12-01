// Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
//
// Routed experts of one Muse Spark layer at decode sizes (1 to 256 tokens per call) on Hopper, from the weights that
// muse_spark_grouped_moe.cu packs: NVFP4 codes and E4M3 block scales in 9,216-byte stages, one copy for every size.
//
// Provenance. This is the WGS expert kernel of the Open Kernel Challenge's decode-layer problem as team maxgrev
// shipped it (build "main", and with DM_B4 the 17-32 token build "b4"), cut to the code those two builds compile.
// That source is a copy, with changes, of kernels/muse_decode_layer.py from
// https://github.com/alygg77/okc-muse-spark-kernels (commit 6cae49a), Apache License 2.0; its notices are retained:
//   Submitted by alygg77 under the Apache License 2.0 with this notice retained.
//   Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache
//   License 2.0.
//   Changed by team maxgrev (moe-wgs): WGS expert kernel: natural phase A order, designated finisher in both phases
//   that keeps its partial in registers, joined stage barrier and one-read final pass. The last two follow
//   rohanarun/Auto-research-agent@51e240a (MIT License, Copyright (c) 2026 Rohan Arun).
//   Warp-parallel stage ranges, BF16 y and weight-ring pacing after keell0renz/muse-open-kernel-challenge
//   (Apache License 2.0). The column-split final pass with fixed-order sums of squares (DM_B4) is bet4_claude's.
// Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): the kernel reads Patch A's stages (F1 code
// bits; gate/up in Patch A's K order, one block scale per lane quad and piece; down in natural order, a scale per 16-K
// step), and rounds where stock SGLang's Marlin path rounds.
//
// Rounding, step by step as stock: each GEMM's dot product is rounded to BF16 and then multiplied in BF16 by the
// expert's global scale, itself rounded to BF16 at load (Marlin's output step); SiLU(gate) * up is formed in FP32 with
// a fast divide and exp and rounded once (SGLang's act_and_mul with --use_fast_math); the post-expert norm and the
// weighted top-8 sum run in FP32 in slot order and round once (SGLang's Triton finalize). Only the order of the FP32
// sums inside each GEMM differs from stock.
//
// One persistent CTA per SM (a cooperative launch), 16 compute warps (4 warpgroups) and 3 helper warps:
//   1. every CTA routes the call itself (identical result everywhere) and gathers its share of phase A's x rows;
//   2. phase A (gate and up, SwiGLU) and phase B (down) run as stream-K over (job, 256-row block, 256-K stage): a job
//      is up to 64 tokens of one expert, a stage is four of Patch A's 9,216-byte stages (the same 256 rows and 256 K);
//      the weights warp streams stages into a 3-slot ring by TMA, the x warp the matching x slice, and each warpgroup
//      multiplies 64 rows with wgmma, the weights decoded in registers as the A operand;
//   3. a block split between CTAs is finished by the CTA holding its first stage, which adds the others' partials;
//      phase B's x for a stage is phase A's output for those 256 features, released per stage;
//   4. after a grid barrier, the final pass forms the post-expert norm and the weighted sum of each token.

#if DM_TINY
#error "DM_TINY reads gate/up in natural K order; patch_D5 packs the lane-quad order (decode-port-step2.md step 5)"
#endif
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

#ifndef DM_TINY
#define DM_TINY 0  // 1: the build for 8 tokens or fewer (16-row units over all K, mma.sync, a helper warp)
#endif
#ifndef DM_B4
#define DM_B4 0  // 1: the 17-32 token WGS build (column-split final pass, staged finisher partials)
#endif
#ifndef DM_SPIN_LIMIT
#define DM_SPIN_LIMIT 0  // tests only: trap after this many polls of one wait instead of hanging (0: no limit)
#endif

namespace dmoe {

constexpr int HD = 4096;                      // hidden size, which is also the intermediate size: K of both GEMMs
constexpr int PA_STAGE = 9216;                 // Patch A's stage: 256 rows x 64 K, 8,192 bytes of codes, 1,024 of scales
constexpr float POST_EPS = 1e-8f;              // post-expert RMSNorm eps (Muse Spark)
constexpr int SK_T = 8;                        // an expert with at most 8 routes is one job
constexpr int FT_T = 64;                       // else jobs of up to 64 routes
// The scratch layout's bounds, the same in every build: one build's flags must never sit under another's data.
constexpr int L_JMAX = 72, L_EMAX = 2048, L_XROWS = L_EMAX + 8 * L_JMAX, L_SLOTS = 160, L_FIXW = 4096;
#if DM_TINY
constexpr int NW = 8, NT = NW * 32;            // compute warps and threads
constexpr int NTL = NT + 32;                   // + the helper warp, which is physical warp 0
constexpr int MMAX = 8;                        // tokens per call
constexpr int EMAX = MMAX * 8, JMAX = 32;      // every expert with routes is one job
constexpr int RB_A = 512, RB_B = 256;          // 16-row units of an expert: gate/up, down
constexpr int NCH = 64 / NW;                   // 64-K pieces per warp
constexpr int UNIT_BYTES = 36864;              // one unit: 64 x 512 bytes of codes, then 64 x 64 bytes of scales
constexpr int UNIT_CODES = 32768;
constexpr int NS = 3;                          // weight ring slots
constexpr int NRB = 4;                         // partial-sum buffers between the compute warps and the helper
constexpr int WSBLK = 2;                       // the CTA's last WSBLK phase-B units keep their epilogue on compute warps
constexpr int FAST1 = 2;                       // units whose copies start before routing
#else
constexpr int NW = 16, NT = NW * 32;           // compute warps and threads
constexpr int NTL = NT + 96;                   // + the weights warp, the x warp and the release warp
constexpr int MMAX = 256;                      // tokens per call
constexpr int EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int UNIT_BYTES = 36864;              // one stage: 256 rows x 256 K (4 x 9,216 bytes of Patch A's layout)
constexpr int WGS_NS = 3;                      // weight ring slots (freed as soon as the codes are in registers)
constexpr int WGS_NX = 3;                      // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;               // n-tiles of 8 tokens in a job
constexpr int WGS_XS = WGS_NT * 4096;          // one x slot: up to 64 rows x 256 K
constexpr int BW_F = 0, BW_E = WGS_NS, BX_E = 2 * WGS_NS;  // barriers: stage full (weights + x), weights free, x free
constexpr int BFP = BX_E + WGS_NX;             // DM_B4: the staged finisher partials of phase A and B
constexpr int NBARS = BFP + 2;
constexpr int WGS_SLOTS = L_SLOTS;             // fixup slots (one per CTA)
constexpr int WGS_FIXW = WGS_NT * 512;         // one warpgroup's partial tile, floats
constexpr int WGS_XROWS = EMAX + 8 * JMAX;     // padded rows of all jobs, upper bound
static_assert(WGS_FIXW == L_FIXW && WGS_XROWS <= L_XROWS, "the scratch layout");
#endif
static_assert(JMAX <= L_JMAX && EMAX <= L_EMAX, "the scratch layout bounds every build");

#if !DM_TINY
struct Params {
  const unsigned char* w1;   // gate/up stages [expert][32 blocks][64][9216] (muse_spark_grouped_moe.py)
  const unsigned char* w2;   // down stages [expert][16 blocks][64][9216]
  const float* gs1;          // per expert: gate/up global scale, rounded to BF16 as Marlin keeps it
  const float* gs2;          // per expert: down global scale, rounded to BF16
  const float* gain;         // the post-expert norm's effective weight [HD]
  const __nv_bfloat16* x;    // tokens [M][HD]: after the pre-expert norm, or before it when normw is set
  const float* normw;        // the pre-expert norm's effective weight [HD] (applied in the gather), or null
  const int* topk_ids;       // global expert ids [M][8]
  const float* topk_w;       // routing weights [M][8]
  int M, lo, nloc;           // tokens; this GPU's experts are lo .. lo + nloc - 1
  int* ctr;                  // [3] launch generation, [4 + parity] grid barrier counters
  int* xready;               // per job: phase A x rows gathered
  int* doneAs;               // per job and phase-B stage: phase A's features for that stage written (8 = all)
  int* fcnt;                 // per phase, slot and warpgroup: stages added into the fixup tile
  float* fix;                // per phase, slot and warpgroup: stream-K partial tiles
  __nv_bfloat16* xA;         // per job, per stage x in wgmma B layout [stage][n8][k8][8][8]
  __nv_bfloat16* xB;         // the same for phase B (SwiGLU output)
  __nv_bfloat16* ybuf;       // expert outputs [EMAX][HD], BF16 as Marlin writes them
  float* sspart;             // DM_B4: per (route, 16-column tile) sum of (y * gain)^2
  __nv_bfloat16* out;        // [M][HD]
};

struct Smem {
  uint64_t bars[NBARS];
  int wcp[JMAX + 1];   // cost prefix of each job's stages, phase A
  int wcpB[JMAX + 1];  // and phase B
  int jrow[JMAX + 1];  // first padded row of each job in xA / xB (rows padded to 8 per job)
  int wst[2];          // phase A / B: no unit has more than two shares (a plain store does for the other share)
  uint32_t wtot, wtotB;
  int wgr[4];          // this CTA's stage ranges, phase A and B
  unsigned rdone[4];   // per warpgroup: phase-A units finished (epilogue stored)
  int wfp[2];          // DM_B4, per phase: 0 undecided, 1 partials staged, 2 not
  int frank;           // this CTA's arrival rank at the grid barrier
  int gen;             // the grid barrier's generation at launch start (+1 per launch)
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX];  // job: local expert, first entry, entries
  float jgs[JMAX][2];  // job: global scales of phase A and B
  int njF, njS;        // jobs with more than SK_T routes, then the others
  float nred[8][NW];   // the gather's pre-expert norm: each warp's sum of squares of a batch's rows
  signed char eid[EMAX];
  short ent[EMAX];     // entry (expert-sorted) -> route
  short pos[EMAX];     // route -> entry, -1 for other GPUs' experts
};
#define DM_TID() ((int)threadIdx.x)
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
struct Params {
  CUtensorMap mAc, mAs, mBc, mBs;  // Patch A's stages as 2-D TMA maps: codes and scales of w1 (gate/up) and w2 (down)
  const float* gs1;          // per expert: gate/up global scale, rounded to BF16 as Marlin keeps it
  const float* gs2;          // per expert: down global scale, rounded to BF16
  const float* gain;         // the post-expert norm's effective weight [HD]
  const __nv_bfloat16* x;    // tokens after the pre-expert norm [M][HD]
  const int* topk_ids;       // global expert ids [M][8]
  const float* topk_w;       // routing weights [M][8]
  int M, lo, nloc;           // tokens; this GPU's experts are lo .. lo + nloc - 1
  int* ctr;                  // [3] launch generation, [4 + parity] grid barrier counters
  int* doneA;                // per job: phase-A units stored
  __nv_bfloat16* inter;      // SwiGLU output [EMAX][HD]
  __nv_bfloat16* ybuf;       // expert outputs [EMAX][HD], BF16 as Marlin writes them
  float* sspart;             // per (route, 16-column tile) sum of (y * gain)^2
  __nv_bfloat16* out;        // [M][HD]
};

struct Smem {
  float red[NRB][NW][32][4];           // per unit: each warp's partial dot products, for the epilogue
  uint64_t full[NS];                   // weight slot filled (TMA)
  uint64_t wsrf[NRB], wsre[NRB];       // partial buffer filled / consumed by the helper
  int wsr[4];                          // this CTA's phase A and phase B unit ranges
  int preissued;                       // units copied before routing
  int gen;                             // the grid barrier's generation at launch start (+1 per launch)
  float red2[NW];                      // final pass: each route's sum of squares
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX];    // job: local expert, first entry, entries
  int njF, njS;                        // jobs with more than SK_T routes (none at 8 tokens), then the others
  signed char eid[EMAX];
  short ent[EMAX];                     // entry (expert-sorted) -> route
  short pos[EMAX];                     // route -> entry, -1 for other GPUs' experts
};
// the helper is physical warp 0: compute threads are numbered 0 .. NT - 1 from physical thread 32
#define DM_TID() ((int)((threadIdx.x + NT) % NTL))
#define WARP_IDX(t) ((t) >> 5)
#endif

#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")

extern __shared__ __align__(1024) unsigned char smem_raw[];

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
// keep these stores in L2: they are read again by this launch
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
// a * (low half of b), a * (high half of b), in BF16
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
// prmt with all four selector bits: a nibble of 8 + k gives the sign of byte k copied over the byte
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// Marlin's output step: the dot product rounded to BF16, then times the BF16 global scale in BF16. The decoded codes
// carry 2^-126 and the decoded block scales 2^118, so acc * 256 is the plain dot product.
__device__ __forceinline__ float stock_y(float acc, float gs) { return bf16r(bf16r(acc * 256.f) * gs); }
// SGLang's act_and_mul_kernel built with --use_fast_math: x / (1 + expf(-x)) with an approximate divide and __expf
__device__ __forceinline__ float stock_silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }

// Patch A's F1 code word: the 8 FP4 codes of a lane's m16n8k16 A fragment for one 16-K step, placed so that each
// BF16 register is a mask (r0) or a shift and a mask away: sign at bit 15, the two exponent bits and the mantissa bit
// at bits 8..6 of each half, a BF16 of 2^-126 times the code's value.
__device__ __forceinline__ void decode_f1(uint32_t W, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  r0 = W & 0x81C081C0u;
  r1 = (W << 3) & 0x81C081C0u;
  r2 = ((W >> 3) & 0x01C001C0u) | ((W << 2) & 0x80008000u);
  r3 = ((W << 6) & 0x01C001C0u) | ((W << 1) & 0x80008000u);
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// counts the polls of one wait; with DM_SPIN_LIMIT 0 it compiles to nothing
struct Spin {
  uint32_t n = 0;
  __device__ __forceinline__ void tick() {
    if (DM_SPIN_LIMIT > 0 && ++n > (uint32_t)DM_SPIN_LIMIT) __trap();
  }
};
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  if constexpr (DM_SPIN_LIMIT > 0) {
    Spin sp;
    for (;;) {
      uint32_t ok;
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                   : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
      if (ok) break;
      sp.tick();
    }
  } else {
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
        ::"r"(smem_u32(bar)), "r"(parity) : "memory");
  }
}

// ---------------------------------------------------------------- routing (every CTA, identical result)
__device__ void route(const Params& p, Smem& S) {
  const int tid = DM_TID(), lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  {
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    const int off = incl - tot;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
  }
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}

#if !DM_TINY
// ---------------------------------------------------------------- wgmma
// shared-memory matrix descriptor, no swizzle: start, leading and stride byte offsets in 16-byte units
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

// D[64 x 8 NTT] (+)= A (registers, 64 x 16 BF16) * B (shared memory, 16 x 8 NTT BF16), FP32 accumulators
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3"
                 "}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3"
                 "}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7"
                 "}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]),
                   "=f"(d[1][2]), "=f"(d[1][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7"
                 "}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
                   "+f"(d[1][2]), "+f"(d[1][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11"
                 "}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]),
                   "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11"
                 "}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
                   "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
                 "}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]),
                   "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
                 "}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
                   "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19"
                 "}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]),
                   "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]),
                   "=f"(d[4][2]), "=f"(d[4][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19"
                 "}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
                   "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]),
                   "+f"(d[4][2]), "+f"(d[4][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23"
                 "}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]),
                   "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]),
                   "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23"
                 "}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
                   "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]),
                   "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27"
                 "}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]),
                   "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]),
                   "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
                   "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27"
                 "}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
                   "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]),
                   "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
                   "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
                 "}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]),
                   "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]),
                   "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
                   "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]),
                   "=f"(d[7][2]), "=f"(d[7][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
                 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
                 "}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]),
                   "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]),
                   "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
                   "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]),
                   "+f"(d[7][2]), "+f"(d[7][3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};

// ---------------------------------------------------------------- stream-K stage ranges
// per-stage cost of a job by its n-tiles (tuned on judge routes, bs 96..256), phase A and phase B
#if DM_B4
constexpr int WGS_CA[8] = {97, 135, 140, 158, 173, 185, 200, 207};
#else
constexpr int WGS_CA[8] = {112, 135, 140, 158, 173, 185, 200, 207};
#endif
constexpr int WGS_CB[8] = {100, 104, 115, 123, 132, 144, 156, 174};
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
// this CTA's stage ranges, by all 32 lanes of the x warp (lane = 2 pb + k)
__device__ __noinline__ void wgs_ranges_wp(const Params& p, Smem& S) {
  const int lane = threadIdx.x & 31;
  const int nj = S.njF + S.njS;
  const int G = gridDim.x, c = blockIdx.x;
  uint32_t carryA = 0, carryB = 0, mxa = 0, mxb = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    uint32_t ia = 0, ib = 0;
    if (j < nj) {
      const uint32_t ca = (uint32_t)wgs_cost(0, S.jC[j]), cb = (uint32_t)wgs_cost(1, S.jC[j]);
      ia = (ca * 16u) << 5;
      ib = (cb * 16u) << 4;
      mxa = max(mxa, ca); mxb = max(mxb, cb);
    }
    uint32_t sa = ia, sb = ib;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t va = __shfl_up_sync(0xffffffffu, sa, d), vb = __shfl_up_sync(0xffffffffu, sb, d);
      if (lane >= d) { sa += va; sb += vb; }
    }
    if (j < nj) { S.wcp[j] = (int)(carryA + sa - ia); S.wcpB[j] = (int)(carryB + sb - ib); }
    carryA += __shfl_sync(0xffffffffu, sa, 31);
    carryB += __shfl_sync(0xffffffffu, sb, 31);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    mxa = max(mxa, __shfl_xor_sync(0xffffffffu, mxa, d));
    mxb = max(mxb, __shfl_xor_sync(0xffffffffu, mxb, d));
  }
  if (lane == 0) {
    S.wcp[nj] = (int)carryA; S.wcpB[nj] = (int)carryB; S.wtot = carryA; S.wtotB = carryB;
    S.wst[0] = carryA >= (17u * mxa) * (uint32_t)G;   // every range holds >= 17 of the dearest stages
    S.wst[1] = carryB >= (17u * mxb) * (uint32_t)G;
  }
  __syncwarp();
  const int l4 = lane & 3, pbl = l4 >> 1, kk = l4 & 1;
  const uint32_t tot = pbl ? carryB : carryA;
  int res;
  if (nj == 0 || (kk == 1 && c == G - 1)) res = nj << (9 - pbl);  // no route on this GPU (nj 0): empty ranges; wgs_stage_at would read job 0
  else res = wgs_stage_at(S, nj, pbl, tot * (uint32_t)(c + kk) / (uint32_t)G);
  if (lane < 4) S.wgr[lane] = res;
  __syncwarp();
}
// the CTA whose range holds stage s
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}

// ---------------------------------------------------------------- scratch regions
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) { return p.fix + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW; }
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) { return p.fcnt + pb * WGS_SLOTS * 4; }

#if DM_B4
// The weights lane stages the other shares' partials of a finisher's unit into the free upper 16 KB of the x slots
// (a b4 job has at most 4 n-tiles), so the finisher reads them from shared memory.
static_assert(WGS_XS >= 32768, "staged partials need the upper half of the x slots");
__device__ __forceinline__ unsigned char* wgs_fp_stage(unsigned char* ring, int wg) {
  return ring + WGS_NS * UNIT_BYTES + (wg >> 1) * WGS_XS + 16384 + (wg & 1) * 8192;
}
__device__ __noinline__ void wgs_fp_issue(float* fix, const int* cnt, Smem& S, unsigned char* ring, int pb, int nst, int ntt) {
  int c[4];
#pragma unroll
  for (int wg = 0; wg < 4; ++wg)
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(c[wg]) : "l"(cnt + blockIdx.x * 4 + wg) : "memory");
  const bool ok = c[0] >= 16 - nst && c[1] >= 16 - nst && c[2] >= 16 - nst && c[3] >= 16 - nst && ntt <= 4;
  if (ok) {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");         // the relaxed reads above become an acquire
    asm volatile("fence.proxy.async.global;\n" ::: "memory");  // then the async proxy reads what they published
    uint64_t* bar = S.bars + BFP + pb;
    const uint32_t bytes = (uint32_t)ntt * 2048u;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(4u * bytes) : "memory");
#pragma unroll
    for (int wg = 0; wg < 4; ++wg)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(wgs_fp_stage(ring, wg))), "l"(fix + (size_t)(blockIdx.x * 4 + wg) * WGS_FIXW), "r"(bytes),
                     "r"(smem_u32(bar)) : "memory");
  }
  asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\n" ::"r"(smem_u32(&S.wfp[pb])), "r"(ok ? 1 : 2) : "memory");
}
#endif

// ---------------------------------------------------------------- helper warps
// weights warp: every stage of this CTA's ranges, 36 KB by TMA (lane 0), kept at most two stages ahead of the
// compute warps
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.w2 : p.w1;
#pragma unroll 1
    for (int gs = g0; gs < g1; ++gs, ++n) {
      const int u = gs >> 4;
      const int st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) mbar_wait(S.bars + BW_E + ws, wph ^ 1);
      if (n >= 2 && p.M <= (DM_B4 ? 64 : 256)) { const int pn = n - 2; mbar_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u); }
#if DM_B4
      if (st == 0 && g1 - gs < 16) wgs_fp_issue(wgs_fix(p, pb), wgs_cnt(p, pb), S, ring, pb, g1 - gs, (S.jC[j] + 7) >> 3);
#endif
      uint64_t* bar = S.bars + BW_F + ws;
      // block ub of expert jE[j]: Patch A's stages 4 st .. 4 st + 3 sit side by side
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
// release warp: phase-A units with stage 0 in this CTA's range are this CTA's to finish; once all four warpgroups
// have stored a unit's SwiGLU output, it adds the unit to its phase-B stage's count (two units per stage)
__device__ void wgs_rwarp(const Params& p, Smem& S) {
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  const int g0 = S.wgr[0], g1 = S.wgr[1];
  if (g1 <= g0) return;
  const int ua = (g0 + 15) >> 4, ub = (g1 - 1) >> 4;
  unsigned rk = 0;
#pragma unroll 1
  for (int u = ua; u <= ub; ++u) {
    Spin sp;
    for (;;) {
      unsigned m = 0xFFFFFFFFu;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        unsigned v;
        asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.rdone[w])) : "memory");
        m = min(m, v);
      }
      if (m > rk) break;
      __nanosleep(64);
      sp.tick();
    }
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + (u >> 5) * 16 + ((u & 31) >> 1)), "r"(4) : "memory");
    ++rk;
  }
}
// x warp: the stage ranges (all lanes), then one bulk copy per stage (lane 0) of the job's x slice, contiguous in xA
// (phase A, written by every CTA's gather at the start) or xB (phase B, written by the phase-A epilogues)
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");  // routing is done
  wgs_ranges_wp(p, S);
  __syncwarp();
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int gs = g0; gs < g1; ++gs, ++n) {
      const int u = gs >> 4;
      const int st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) mbar_wait(S.bars + BX_E + xs, xph ^ 1);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb) { Spin sp; while (ld_acquire(p.xready + j) < npad) { __nanosleep(32); sp.tick(); } }  // every row gathered
      }
      if (pb) { Spin sp; while (ld_acquire(p.doneAs + j * 16 + st) < 8) { __nanosleep(32); sp.tick(); } }  // both phase-A units stored
      uint64_t* bar = S.bars + BW_F + xs;  // joined stage barrier (after rohanarun, MIT)
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}

// ---------------------------------------------------------------- phase A's x gather
// All compute threads of every CTA, once, at the start: this CTA's share of the jobs' padded rows copied into xA's
// per-stage wgmma B layout, then counted into xready (padding rows are counted, not written). Thread t copies the
// 16 bytes of k8 group t & 31 of stage t >> 5, K in natural order. With normw set it also applies the pre-expert
// RMSNorm as PyTorch's fused rms_norm does: w * (rstd * x) in FP32, rstd = rsqrt(mean(x^2) + 1e-5), rounded once.
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // all of a batch's row loads first, then the stores (they may alias, so a store would hold back the next load)
  static_assert(NT * 8 == HD, "one 16-byte chunk per thread per row");
  constexpr int GB = 8;
  static_assert(GB <= 8, "S.nred holds 8 rows");
  float nw[8];
  if (p.normw) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p.normw) + tid * 2), b = __ldg(reinterpret_cast<const float4*>(p.normw) + tid * 2 + 1);
    nw[0] = a.x; nw[1] = a.y; nw[2] = a.z; nw[3] = a.w; nw[4] = b.x; nw[5] = b.y; nw[6] = b.z; nw[7] = b.w;
  }
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint32_t* d[GB];  // the row's first word in this thread's 8-row group of its stage
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint32_t*>(p.xA + (size_t)S.jrow[j] * HD) + (((tid >> 5) * ntt + (r >> 3)) * 1024 + (r & 7) * 4);
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
        }
      }
    }
    if (p.normw) {  // every row's sum of squares over the CTA: 8 values a thread, then the warps in order
      const int lane = tid & 31, warp = tid >> 5;
      float ss[GB];
#pragma unroll
      for (int k = 0; k < GB; ++k) {
        ss[k] = 0.f;
        if (d[k]) {
          const uint32_t w[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float lo = __uint_as_float(w[i] << 16), hi = __uint_as_float(w[i] & 0xFFFF0000u);
            ss[k] += lo * lo + hi * hi;
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
      }
      if (lane == 0) {
#pragma unroll
        for (int k = 0; k < GB; ++k) S.nred[k][warp] = ss[k];
      }
      CTA_SYNC();
#pragma unroll
      for (int k = 0; k < GB; ++k)
        if (d[k]) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) tot += S.nred[k][w];
          const float inv = rsqrtf(tot * (1.f / HD) + 1e-5f);
          uint32_t w[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float lo = __uint_as_float(w[i] << 16), hi = __uint_as_float(w[i] & 0xFFFF0000u);
            const __nv_bfloat162 o = __floats2bfloat162_rn(lo * inv * nw[2 * i], hi * inv * nw[2 * i + 1]);
            w[i] = *reinterpret_cast<const uint32_t*>(&o);
          }
          v[k] = make_uint4(w[0], w[1], w[2], w[3]);
        }
      CTA_SYNC();  // S.nred is reused by the next batch
    }
    // the gate/up K order: logical pair i of 8-K chunk kc (of a 64-K piece) goes to chunk 4 (kc % 2) + i, pair kc / 2;
    // a chunk is one core matrix, 32 words apart
    const int kq = tid & 31, kpiece = kq >> 3, kc = kq & 7;
    const int kbase = (kpiece * 8 + 4 * (kc & 1)) * 32 + (kc >> 1);
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) {
        d[k][kbase] = v[k].x;
        d[k][kbase + 32] = v[k].y;
        d[k][kbase + 64] = v[k].z;
        d[k][kbase + 96] = v[k].w;
      }
  }
  CTA_SYNC();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}

// ---------------------------------------------------------------- epilogues
// One 8-token n-tile of a warp's 16 rows. Phase A: rows g and g + 8 are the gate and the up row of feature
// r16 * 8 + g; SwiGLU goes straight into xB in phase B's per-stage wgmma B layout. Phase B: rows g and g + 8 are
// output columns r16 * 16 + g and + 8; y goes to ybuf (and, DM_B4, the tile's sums of squares to sspart).
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float ks = S.jgs[j][0];
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float v = stock_silu(stock_y(d4[h], ks)) * stock_y(d4[2 + h], ks);
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(v));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float ks = S.jgs[j][1];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_bf16(p.ybuf + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(stock_y(d4[h], ks)));
        st_keep_bf16(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(stock_y(d4[2 + h], ks)));
      }
    }
#if DM_B4
    {  // this tile's 16-column sum of (y * gain)^2 per token, over the 8 column lanes in a fixed tree
      const float w0 = __ldg(p.gain + n0), w1 = __ldg(p.gain + n0 + 8);
      float q0 = 0.f, q1 = 0.f;
      if (tok0 < cnt) { const float a = stock_y(d4[0], ks) * w0, b = stock_y(d4[2], ks) * w1; q0 = a * a + b * b; }
      if (tok0 + 1 < cnt) { const float a = stock_y(d4[1], ks) * w0, b = stock_y(d4[3], ks) * w1; q1 = a * a + b * b; }
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        q0 += __shfl_xor_sync(0xffffffffu, q0, o);
        q1 += __shfl_xor_sync(0xffffffffu, q1, o);
      }
      if (g == 0) {
        if (tok0 < cnt) p.sspart[(size_t)(jst + tok0) * 256 + r16] = q0;
        if (tok0 + 1 < cnt) p.sspart[(size_t)(jst + tok0 + 1) * 256 + r16] = q1;
      }
    }
#endif
  }
}
// Work left from the previous segment, done after the next segment's first wgmma groups: kind 1, a phase-A unit's
// stores are done (for the release warp); kind 2, a non-finisher share's partial was added (count it)
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wt = tid & 127;
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); the release warp acquires it
    if (wt == 0) asm volatile("red.release.cta.shared::cta.add.u32 [%0], 1;\n" ::"r"(smem_u32(&S.rdone[wg])) : "memory");
  } else {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(wgs_cnt(p, PB) + pd.slot * 4 + wg), "r"(pd.nst) : "memory");
  }
  pd.kind = 0;
}

// ---------------------------------------------------------------- one unit's segment [s0, s1) of 256-K stages
// Each warpgroup multiplies its 64 rows of the 256-row block: warp wp of warpgroup wg owns rows 64 wg + 16 wp, which
// is unit 4 wg + wp of each of Patch A's four stages in the slot (one 64-K piece each). Per piece a lane reads its
// 16-byte code word (4 steps of 16 K) and its 8-byte scale word (rows g and g + 8, one byte per step).
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + (uint32_t)(p.M >> 30);  // an opaque 16: the scale decode's multiply stays an IMAD
  const uint32_t qc = (uint32_t)(lane & 3), qsel = qc | ((8 + qc) << 4) | ((4 + qc) << 8) | ((12 + qc) << 12);
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  constexpr int GS = 2;  // 16-K steps per wgmma commit group
  uint32_t af[2][GS][4];
  int prev = -1;
  // slot-0 descriptor and the warp's unit offset, once per segment: a stage adds its slot's offset
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + (wg * 4 + wp) * 512 + lane * 16;
  const unsigned char* ps0 = ring + 8192 + (wg * 4 + wp) * 64 + g * 8;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    const unsigned char* ps = ps0 + ws * UNIT_BYTES;
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc);
    uint2 sc = *reinterpret_cast<const uint2*>(ps);  // this piece's scale bytes: .x row g, .y row g + 8, by 16-K block
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      // phase A (gate/up K order): lane quad c holds logical block c in all four steps, so one scale pair a piece
      const uint32_t sgq = PB ? 0u : prmt(sc.x, sc.y, qsel) * k16c + 0x77007700u;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (lg + 1) * PA_STAGE);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // codes and scales are in registers: the slot is free
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          decode_f1(q, r0, r1, r2, r3);
          // both rows' block scales as BF16: [x_js, 0, y_js, 0] (the zero bytes are the sign of a scale byte, which
          // the load-time guard keeps under 0x80), times 16 plus 0x7700 per half puts the E4M3 exponent and mantissa
          // in place, times 2^118. Low half row g, high half row g + 8.
          const uint32_t sgp = PB ? prmt(sc.x, sc.y, (uint32_t)(js | ((8 + js) << 4) | ((4 + js) << 8) | ((12 + js) << 12))) * k16c + 0x77007700u
                                  : sgq;
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        if (h == 4 / GS - 1 && lg < 3) sc = *reinterpret_cast<const uint2*>(ps + (lg + 1) * PA_STAGE);  // after its last use
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind group 3 of the first stage
        if (FIRST && ci == 3 && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (slot >= 0) {
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
    if (s0 != 0) {
      if (S.wst[PB]) {  // the only other share: the slot is zero, a plain store does
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) __stcg(reinterpret_cast<float4*>(fb + nt * 512), make_float4(d[nt][0], d[nt][1], d[nt][2], d[nt][3]));
      } else {
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt)
          asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                       "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
      }
      pd = WgsPend{2, u, slot, s1 - s0};
      return;
    }
    // The share with stage 0 ends its CTA's range and finishes the unit: it keeps its partial in registers, adds the
    // other shares' partials and ends as a whole unit does.
    int* fc = wgs_cnt(p, PB) + slot * 4 + wg;
    float4 v[NTT];
#if DM_B4
    int fpm;  // did the weights lane stage the other shares' partials?
    {
      Spin sp;
      do { asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\n" : "=r"(fpm) : "r"(smem_u32(&S.wfp[PB])) : "memory"); sp.tick(); } while (fpm == 0);
    }
    if (fpm == 1) {
      asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
      mbar_wait(S.bars + BFP + PB, 0u);
      const unsigned char* stg = wgs_fp_stage(smem_raw + ((sizeof(Smem) + 127) / 128) * 128, wg) + wt * 16;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) v[nt] = *reinterpret_cast<const float4*>(stg + nt * 2048);
    } else
#endif
    {
      if (wt == 0) { Spin sp; while (ld_acquire(fc) < 16 - (s1 - s0)) { __nanosleep(32); sp.tick(); } }
      asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) v[nt] = __ldcg(reinterpret_cast<const float4*>(fb + nt * 512));
    }
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
      *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
      d[nt][0] += v[nt].x; d[nt][1] += v[nt].y; d[nt][2] += v[nt].z; d[nt][3] += v[nt].w;
    }
    if (wt == 0) *fc = 0;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};  // the release waits until the stores are done: deferred
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = g0; gs < g1;) {
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (g1 - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#if !DM_B4
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}

// ---------------------------------------------------------------- the kernel
__global__ void __launch_bounds__(NTL, 1) moe_decode(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  const int tid = threadIdx.x;
  // programmatic dependent launch: everything below reads the previous kernel's outputs or writes scratch
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, ring);
    else if (tid >= NT + 64) wgs_rwarp(p, S);
    else wgs_xproducer(p, S, ring);
    return;
  }
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  if (tid == 0) {
    for (int k = 0; k < BFP; ++k) mbar_init(S.bars + k, k < BW_E ? 2 : NW);  // stage full: weights + x (after rohanarun, MIT)
    mbar_init(S.bars + BFP, 1); mbar_init(S.bars + BFP + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    for (int k = 0; k < 4; ++k) S.rdone[k] = 0u;
    S.wfp[0] = S.wfp[1] = 0;
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
    S.gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
  }
  route(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x warp computes the stage ranges
  if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;  // the next launch's barrier counter
  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  CTA_SYNC();
  float wcs0 = 0.f, wcs1 = 0.f;  // one job per compute thread (JMAX < NT)
  if (tid < S.njF + S.njS) { const int e = S.jE[tid]; wcs0 = p.gs1[e]; wcs1 = p.gs2[e]; }
  // phase A's x into xA before the helper warps start, so its loads do not queue behind every CTA's first stages
  wgs_gather(p, S);
  if (tid < S.njF + S.njS) { S.jgs[tid][0] = wcs0; S.jgs[tid][1] = wcs1; }  // visible after the join below
  WS_JOIN();
  {
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next)
  CTA_SYNC();
  int* const fbc = p.ctr + 4 + (S.gen & 1);
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(fbc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    S.frank = old;
  }
  CTA_SYNC();
  // The final pass, as SGLang's post-expert finalize: out = sum over the token's local slots, in slot order, of
  // ((y * gain) * rsqrt(mean((y * gain)^2) + eps)) * weight, in FP32, rounded once. It runs from a cold instruction
  // cache at every launch, so CTAs that arrive early first run their first item dry (y loads off, L2 prefetches on).
  {
    float* red = reinterpret_cast<float*>(ring);
    const int lane = tid & 31, warp = WARP_IDX(tid), G = gridDim.x, rank = S.frank;
#if DM_B4
    constexpr int SEG = 1024, NSEG = HD / SEG;  // item = (token, 1,024 columns), thread = 2 columns
    const int nitem = p.M * NSEG;
#else
    const int nitem = p.M;  // item = token, thread = 8 columns
#endif
#pragma unroll 1
    for (int run = (rank < G - 1 && rank < nitem) ? 0 : 1; run < 2; ++run) {
      const uint32_t live = run;
      int ntk = 1;
      if (live) {
        if (tid == 0) { Spin sp; while (ld_acquire(fbc) < G) { __nanosleep(64); sp.tick(); } }
        CTA_SYNC();
        // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
        for (int i = blockIdx.x * NT + tid; i < JMAX * 16; i += G * NT) {
          if (i < JMAX) p.xready[i] = 0;
          p.doneAs[i] = 0;
        }
        ntk = rank < nitem ? (nitem - 1 - rank) / G + 1 : 0;
      }
#pragma unroll 1
      for (int k = 0; k < ntk; ++k) {
#if DM_B4
        static_assert(NT == 512 && NW == 16, "16 warps = 8 routes x 2 halves, 512 threads x 2 columns");
        const int it = rank + k * G;
        const int tk = it / NSEG, col = (it % NSEG) * SEG + tid * 2;
        const float2 gw = *reinterpret_cast<const float2*>(p.gain + col);
        float2 yv[8];  // the 8 routes' y loads go out before the sum-of-squares loads and the reduction
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          const int q = S.pos[tk * 8 + sl];
          const uint32_t ld = (live && q >= 0) ? 1u : 0u, pf = (!live && q >= 0) ? 1u : 0u;
          const __nv_bfloat16* src = p.ybuf + (size_t)(q >= 0 ? q : 0) * HD + col;
          uint32_t r;
          asm volatile("{\n .reg .pred q, f;\n setp.ne.u32 q, %1, 0;\n setp.ne.u32 f, %2, 0;\n"
                       " mov.b32 %0, 0;\n @q ld.global.cg.u32 %0, [%3];\n @f prefetch.global.L2 [%3];\n}\n"
                       : "=r"(r) : "r"(ld), "r"(pf), "l"(src) : "memory");
          yv[sl] = make_float2(__uint_as_float(r << 16) * gw.x, __uint_as_float(r & 0xFFFF0000u) * gw.y);
        }
        {
          const int sl = warp >> 1, hh = warp & 1;
          const int q = S.pos[tk * 8 + sl];
          const uint32_t ld = (live && q >= 0) ? 1u : 0u;
          const float* src = p.sspart + (size_t)(q >= 0 ? q : 0) * 256 + hh * 128 + lane * 4;
          float4 a;
          asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %4, 0;\n"
                       " mov.b32 %0, 0;\n mov.b32 %1, 0;\n mov.b32 %2, 0;\n mov.b32 %3, 0;\n"
                       " @q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%5];\n}\n"
                       : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "r"(ld), "l"(src) : "memory");
          float v = (a.x + a.y) + (a.z + a.w);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
          if (lane == 0) red[warp] = v;
        }
        CTA_SYNC();
        float2 acc = make_float2(0.f, 0.f);
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          if (S.pos[tk * 8 + sl] >= 0) {
            const float rs = rsqrtf((red[2 * sl] + red[2 * sl + 1]) * (1.f / HD) + POST_EPS), sw = p.topk_w[tk * 8 + sl];
            acc.x += (yv[sl].x * rs) * sw;
            acc.y += (yv[sl].y * rs) * sw;
          }
        }
        if (live) *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = __floats2bfloat162_rn(acc.x, acc.y);
#else
        static_assert(HD == NT * 8, "8 columns per thread");
        const int tk = rank + k * G;
        int qv[8];
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
        // the 8 routes' 8 columns as raw BF16 pairs, kept for the second pass (after rohanarun, MIT); y * gain is
        // formed where it is used, the same FP32 product both times
        uint32_t yr[8][4];
        // live: each local route's 16 bytes (L2), all loads out before any use; dry: zeros, and an L2 prefetch
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          const uint32_t ld = (live && qv[sl] >= 0) ? 1u : 0u, pf = (!live && qv[sl] >= 0) ? 1u : 0u;
          const uint4* srch = reinterpret_cast<const uint4*>(p.ybuf + (size_t)(qv[sl] >= 0 ? qv[sl] : 0) * HD) + tid;
          asm volatile("{\n .reg .pred q, f;\n setp.ne.u32 q, %4, 0;\n setp.ne.u32 f, %5, 0;\n"
                       " mov.b32 %0, 0;\n mov.b32 %1, 0;\n mov.b32 %2, 0;\n mov.b32 %3, 0;\n"
                       " @q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%6];\n"
                       " @f prefetch.global.L2 [%6];\n}\n"
                       : "=r"(yr[sl][0]), "=r"(yr[sl][1]), "=r"(yr[sl][2]), "=r"(yr[sl][3]) : "r"(ld), "r"(pf), "l"(srch) : "memory");
        }
        float gw[8];
        {
          const float4 g0 = *reinterpret_cast<const float4*>(p.gain + tid * 8), g1 = *reinterpret_cast<const float4*>(p.gain + tid * 8 + 4);
          gw[0] = g0.x; gw[1] = g0.y; gw[2] = g0.z; gw[3] = g0.w; gw[4] = g1.x; gw[5] = g1.y; gw[6] = g1.z; gw[7] = g1.w;
        }
        auto yw = [&](int sl, int i) {
          const uint32_t r = yr[sl][i >> 1];
          return __uint_as_float((i & 1) ? (r & 0xFFFF0000u) : (r << 16)) * gw[i];
        };
        float ps[8];
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          float s = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) s += yw(sl, i) * yw(sl, i);
          ps[sl] = s;
        }
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
          }
        if (lane == 0) {
#pragma unroll
          for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
        }
        CTA_SYNC();
        if (tid < 8) {
          float tsum = 0.f;
          for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
          red[NW * 8 + tid] = rsqrtf(tsum * (1.f / HD) + POST_EPS);
        }
        CTA_SYNC();
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0) {
            const float rs = red[NW * 8 + sl], sw = p.topk_w[tk * 8 + sl];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += (yw(sl, i) * rs) * sw;
          }
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
          ow[i] = *reinterpret_cast<uint32_t*>(&v);
        }
        if (live) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
#endif
        if (k + 1 < ntk) CTA_SYNC();
      }
    }
  }
}

#endif  // !DM_TINY
#if DM_TINY
// ================================================================ the build for 8 tokens or fewer (DM_TINY)
// ag43's tiny2 build on Patch A's stages. Every expert with routes is one job of at most 8 tokens. A unit is 16 rows
// of one expert over all 4,096 K: unit rb of phase A is Patch A's unit rb & 15 of slab rb >> 4 (gate rows of features
// 8 rb .. 8 rb + 7 and their up rows), of phase B output rows 16 rb .. 16 rb + 15. Two 2-D TMA boxes gather its 64
// code pieces (512 bytes, 9,216 apart) and 64 scale pieces (64 bytes) into a 36,864-byte slot. The 8 compute warps
// split K (warp w takes 512 K, Patch A's stages 8 w .. 8 w + 7) and multiply with mma.sync, the job's x in registers;
// the helper warp (physical warp 0) adds their partials and runs the epilogues; phase B of a job starts when all of
// its phase-A units are stored. Units are split evenly over the CTAs, phase A then phase B.

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
// unit v of phase PB (v counts this call's units: job v / RB, unit v % RB) into a ring slot: codes, then scales
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int j = S.njF + v / rbs, rb = v - (v / rbs) * rbs;
  const int y = ((S.jE[j] * (PB ? 16 : 32)) + (rb >> 4)) * 64;  // the slab's first stage
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  tma2d(smem_u32(slot), PB ? &p.mBc : &p.mAc, (rb & 15) * 64, y, smem_u32(bar));
  tma2d(smem_u32(slot + UNIT_CODES), PB ? &p.mBs : &p.mAs, 1024 + (rb & 15) * 8, y, smem_u32(bar));
}
// this warp's x: for its 512 K, the B fragments of every 16-K step of the job's (up to 8) token rows, K in natural
// order: lane (g, t) holds row g, K = 16 step + 2 t, + 1 and + 8, + 9
template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp, uint32_t (&x)[NCH][8]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  if (g < cnt) {
    const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + g) * HD : p.x + (size_t)(S.ent[st + g] >> 3) * HD;
    const unsigned* src = reinterpret_cast<const unsigned*>(row + warp * 512) + t;
#pragma unroll
    for (int c = 0; c < NCH; ++c)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[c][2 * k] = PB ? __ldcg(src + c * 32 + k * 8) : __ldg(src + c * 32 + k * 8);
        x[c][2 * k + 1] = PB ? __ldcg(src + c * 32 + k * 8 + 4) : __ldg(src + c * 32 + k * 8 + 4);
      }
  } else {
#pragma unroll
    for (int c = 0; c < NCH; ++c)
#pragma unroll
      for (int k = 0; k < 8; ++k) x[c][k] = 0u;
  }
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.full + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.full + sl);
}
// One unit's epilogue, for lane (g, t) of the warp that runs it: sm = the unit's dot products (row g, tokens 2 t, + 1;
// row g + 8, the same tokens). Phase A: SwiGLU of feature 8 rb + g into inter; phase B: y of columns 16 rb + g and
// + 8 into ybuf, and the unit's sum of (y * gain)^2 per token into sspart.
template <bool PB>
__device__ __forceinline__ void unit_epilogue(const Params& p, const Smem& S, int j, int rb, int lane, float4 sm) {
  const int gg = lane >> 2, tt = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
  if (!PB) {
    const float ks = __ldg(p.gs1 + ce);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      if (tk < cnt) {
        const float v = stock_silu(stock_y(h ? sm.y : sm.x, ks)) * stock_y(h ? sm.w : sm.z, ks);
        st_keep_bf16(p.inter + ((size_t)(st + tk) * HD + rb * 8 + gg), __float2bfloat16(v));
      }
    }
  } else {
    const float ks = __ldg(p.gs2 + ce);
    const int n0 = rb * 16 + gg;
    const float w0 = __ldg(p.gain + n0), w1 = __ldg(p.gain + n0 + 8);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float y0 = stock_y(h ? sm.y : sm.x, ks), y1 = stock_y(h ? sm.w : sm.z, ks);
      float sq = 0.f;
      if (tk < cnt) {
        st_keep_bf16(p.ybuf + ((size_t)(st + tk) * HD + n0), __float2bfloat16(y0));
        st_keep_bf16(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), __float2bfloat16(y1));
        const float a = y0 * w0, b = y1 * w1;
        sq = a * a + b * b;
      }
      // over the 8 column lanes in a fixed tree
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) p.sspart[(size_t)(st + tk) * 256 + rb] = sq;
    }
  }
}
// the compute warps: units [v0, v1) of phase PB through the ring; partial sums to the helper
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, int& seq) {
  const int tid = DM_TID(), lane = tid & 31, warp = WARP_IDX(tid), g = lane >> 2;
  const uint32_t k16c = 16u + (uint32_t)(p.M >> 30);  // an opaque 16: the scale decode's multiply stays an IMAD
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  uint32_t x0[NCH][8];
  int curj = -1;
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;
    if (j != curj) {
      curj = j;
      if (PB) {
        if (lane == 0) { Spin sp; while (ld_acquire(p.doneA + j) < RB_A) { __nanosleep(64); sp.tick(); } }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;
    const int sl = q % NS;
    mbar_wait(S.full + sl, (uint32_t)((q / NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    float acc[4][4] = {};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
      const uint2 sc = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * NCH + c) * 64 + g * 8);
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        decode_f1(ww[st], r0, r1, r2, r3);
        // both rows' block scales for this 16-K step, as in the WGS build: low half row g, high half row g + 8
        const uint32_t sb = prmt(sc.x, sc.y, (uint32_t)(st | ((8 + st) << 4) | ((4 + st) << 8) | ((12 + st) << 12)));
        const uint32_t sgp = sb * k16c + 0x77007700u;
        mma_bf16(acc[st], bmul2l(r0, sgp), bmul2h(r1, sgp), bmul2l(r2, sgp), bmul2h(r3, sgp), x0[c][2 * st], x0[c][2 * st + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[0][k] += acc[1][k] + acc[2][k] + acc[3][k];
    // the compute warps keep a CTA barrier per unit (slot consumed, partials visible); thread 0 then refills the slot
    // and hands the partials to the helper
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + NS < N) ws_issue(p, S, q + NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(PB && i >= nU - WSBLK)) mbar_arrive1(S.wsrf + bb);
    }
  }
  if (PB && warp < WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    unit_epilogue<true>(p, S, j, rb, lane, sm);
  }
  seq = seq0 + nU;
}
// the helper warp: the first copies, then every unit's epilogue but the CTA's last WSBLK phase-B units
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = DM_TID() & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int Nh = N - min(WSBLK, b1 - b0);
  for (int q = 0; q < Nh; ++q) {
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);
    if (!PB) {
      unit_epilogue<false>(p, S, j, rb, lane, sm);
      if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
    } else {
      unit_epilogue<true>(p, S, j, rb, lane, sm);
    }
  }
  __threadfence();
  WS_JOIN();
}

__global__ void __launch_bounds__(NTL, 1) moe_decode(const __grid_constant__ Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  const int tid = DM_TID();
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) { ws_helper(p, S, ring); return; }
  // Every touched expert is one job, in expert order, so this CTA's first units are known before routing: the last
  // compute warp sets up the barriers and starts their copies at once.
  if (tid >= NT - 32) {
    const int ln = tid & 31;
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < NS; ++k) mbar_init(S.full + k, 1);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, 1); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    m = __reduce_or_sync(0xffffffffu, m);
    if (ln == 0) {
      const int nS = __popc(m) * RB_A;
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(FAST1, v1 - v0);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> 9) + 1);  // the (v / 512)-th touched expert
        const int rb = v & (RB_A - 1);
        const int y = (e * 32 + (rb >> 4)) * 64;
        unsigned char* slot = ring + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.full + i)), "r"(UNIT_BYTES) : "memory");
        tma2d(smem_u32(slot), &p.mAc, (rb & 15) * 64, y, smem_u32(S.full + i));
        tma2d(smem_u32(slot + UNIT_CODES), &p.mAs, 1024 + (rb & 15) * 8, y, smem_u32(S.full + i));
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
  if (tid == 0) S.gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
  route(p, S);
  if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;  // the next launch's barrier counter
  if (tid == 0) {  // this CTA's unit ranges (an even split: every job is one expert's units)
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  WS_JOIN();
  {
    int seq = 0;
    skinny_ring_ws<false>(p, S, S.wsr[0], S.wsr[1], ring, seq);
    skinny_ring_ws<true>(p, S, S.wsr[2], S.wsr[3], ring, seq);
  }
  WS_JOIN();  // the helper's last epilogue stores are visible
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next)
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    Spin sp;
    while (ld_acquire(bc) < (int)gridDim.x) { __nanosleep(64); sp.tick(); }
  }
  CTA_SYNC();
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  for (int i = blockIdx.x * NT + tid; i < JMAX; i += gridDim.x * NT) p.doneA[i] = 0;
  // The final pass, as SGLang's post-expert finalize: out = sum over the token's local slots, in slot order, of
  // ((y * gain) * rsqrt(mean((y * gain)^2) + eps)) * weight, in FP32, rounded once. Item = (token, 1,024 columns),
  // thread = 4 columns; warp s adds route s's 256 tile sums in a fixed order.
  constexpr int SEG = NT * 4, NSEG = HD / SEG;
  const int lane = tid & 31, warp = WARP_IDX(tid);
  for (int it = blockIdx.x; it < p.M * NSEG; it += gridDim.x) {
    const int tk = it / NSEG, col = (it % NSEG) * SEG + tid * 4;
    {
      const int q = S.pos[tk * 8 + warp];
      float v = 0.f;
      if (q >= 0) {
        const float4* src = reinterpret_cast<const float4*>(p.sspart + (size_t)q * 256) + lane * 2;
        const float4 a = __ldcg(src), b = __ldcg(src + 1);
        v = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) S.red2[warp] = v;
    }
    const float4 gw = *reinterpret_cast<const float4*>(p.gain + col);
    CTA_SYNC();
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const int q = S.pos[tk * 8 + sl];
      if (q >= 0) {
        const float rs = rsqrtf(S.red2[sl] * (1.f / HD) + POST_EPS), sw = p.topk_w[tk * 8 + sl];
        const uint2 r = __ldcg(reinterpret_cast<const uint2*>(p.ybuf + (size_t)q * HD + col));
        acc.x += ((__uint_as_float(r.x << 16) * gw.x) * rs) * sw;
        acc.y += ((__uint_as_float(r.x & 0xFFFF0000u) * gw.y) * rs) * sw;
        acc.z += ((__uint_as_float(r.y << 16) * gw.z) * rs) * sw;
        acc.w += ((__uint_as_float(r.y & 0xFFFF0000u) * gw.w) * rs) * sw;
      }
    }
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<const uint32_t*>(&o0);
    o.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
    CTA_SYNC();  // S.red2 is reused by the next item
  }
}
#endif  // DM_TINY
}  // namespace dmoe

// ---------------------------------------------------------------- host side (raw pointers, as muse_spark_grouped_moe.cu)
namespace {

constexpr size_t align256(size_t v) { return (v + 255) & ~(size_t)255; }
// One zeroed scratch buffer per device serves every build and layer; each launch leaves it zeroed again. The layout
// is the same in every build (dmoe::L_*): one build's flags never lie under another build's data.
struct Layout {
  size_t ctr, xready, doneAs, doneA, fcnt, fix, sspart, ybuf, xA, xB, total;
};
constexpr Layout layout() {
  Layout L{};
  size_t o = 0;
  L.ctr = o; o = align256(o + 16 * sizeof(int));
  L.xready = o; o = align256(o + dmoe::L_JMAX * sizeof(int));
  L.doneAs = o; o = align256(o + dmoe::L_JMAX * 16 * sizeof(int));
  L.doneA = o; o = align256(o + dmoe::L_JMAX * sizeof(int));
  L.fcnt = o; o = align256(o + 2 * dmoe::L_SLOTS * 4 * sizeof(int));
  L.fix = o; o = align256(o + (size_t)2 * dmoe::L_SLOTS * 4 * dmoe::L_FIXW * sizeof(float));
  L.sspart = o; o = align256(o + (size_t)32 * 8 * 256 * sizeof(float));  // up to 32 tokens (b4 and tiny builds)
  L.ybuf = o; o = align256(o + (size_t)dmoe::L_EMAX * dmoe::HD * sizeof(__nv_bfloat16));
  L.xA = o; o = align256(o + (size_t)dmoe::L_XROWS * dmoe::HD * sizeof(__nv_bfloat16));  // tiny: its SwiGLU output
  L.xB = o; o = align256(o + (size_t)dmoe::L_XROWS * dmoe::HD * sizeof(__nv_bfloat16));
  L.total = o;
  return L;
}
size_t smem_bytes() {
#if DM_TINY
  return ((sizeof(dmoe::Smem) + 127) / 128) * 128 + (size_t)dmoe::NS * dmoe::UNIT_BYTES;
#else
  return ((sizeof(dmoe::Smem) + 127) / 128) * 128 + (size_t)dmoe::WGS_NS * dmoe::UNIT_BYTES + (size_t)dmoe::WGS_NX * dmoe::WGS_XS;
#endif
}
int g_grid = 0;

#if DM_TINY
typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// Patch A's stages as a 2-D tensor of 8-byte words: 1,152 a stage (9,216 bytes), one row per stage; a box of `inner`
// words by 64 stages is one unit's 64 pieces of codes (64 words) or scales (8 words)
int stage_map(CUtensorMap* tm, const void* base, int64_t stages, uint32_t inner) {
  static EncodeFn enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc)
      return -100;
  }
  cuuint64_t dims[2] = {(cuuint64_t)(dmoe::PA_STAGE / 8), (cuuint64_t)stages}, stride[1] = {(cuuint64_t)dmoe::PA_STAGE};
  cuuint32_t box[2] = {inner, 64}, es[2] = {1, 1};
  return (int)enc(tm, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, const_cast<void*>(base), dims, stride, box, es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
// the four maps of one layer's weights, made once (host work only, so it may run while a graph is captured)
struct LayerMaps { const void* w1; const void* w2; CUtensorMap m[4]; };
constexpr int MAX_LAYERS = 256;
LayerMaps g_maps[MAX_LAYERS];
int g_nmaps = 0;
const LayerMaps* layer_maps(const void* w1, const void* w2, int nloc) {
  for (int i = 0; i < g_nmaps; ++i)
    if (g_maps[i].w1 == w1 && g_maps[i].w2 == w2) return &g_maps[i];
  if (g_nmaps == MAX_LAYERS) return nullptr;
  LayerMaps& L = g_maps[g_nmaps];
  L.w1 = w1; L.w2 = w2;
  if (stage_map(&L.m[0], w1, (int64_t)nloc * 32 * 64, 64) || stage_map(&L.m[1], w1, (int64_t)nloc * 32 * 64, 8) ||
      stage_map(&L.m[2], w2, (int64_t)nloc * 16 * 64, 64) || stage_map(&L.m[3], w2, (int64_t)nloc * 16 * 64, 8))
    return nullptr;
  return &g_maps[g_nmaps++];
}
#endif

}  // namespace

int64_t dmoe_scratch_bytes() { return (int64_t)layout().total; }

int64_t dmoe_smem_bytes() { return (int64_t)smem_bytes(); }

// The grid: one CTA per SM, all resident at once (the kernel has a grid barrier). Returns it, or a negative code.
int dmoe_init() {
  if (g_grid > 0) return g_grid;
  int dev = 0, sms = 0, per_sm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return -2;
  if (cudaFuncSetAttribute(dmoe::moe_decode, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes()) != cudaSuccess)
    return -3;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, dmoe::moe_decode, dmoe::NTL, smem_bytes()) != cudaSuccess ||
      per_sm < 1)
    return -4;
  g_grid = sms < dmoe::L_SLOTS ? sms : dmoe::L_SLOTS;
  return g_grid;
}

// out [T][4096] = this GPU's routed experts of one layer for x [T][4096], as stock's Marlin path and its fused
// post-expert norm and weighted sum compute them. x is after the pre-expert norm, or before it when normw (its
// effective weight, FP32) is given. ids [T][8] are global expert ids (16-byte aligned), tw [T][8] the routing
// weights; experts lo .. lo + nloc - 1 live here. Returns 0 or an error code.
int dmoe_run(int T, int64_t x, int64_t normw, int64_t ids, int64_t tw, int lo, int nloc, int64_t w1, int64_t w2, int64_t gs1,
             int64_t gs2, int64_t gain, int64_t scratch, int64_t out, int64_t stream_) {
#if DM_TINY
  if (T < 1 || T > 8) return -10;
#else
  if (T < 1 || T > (DM_B4 ? 32 : dmoe::MMAX)) return -10;
#endif
  if (nloc < 1 || nloc > 32) return -11;
  if ((ids & 15) != 0 || (x & 15) != 0 || (w1 & 15) != 0 || (w2 & 15) != 0 || (scratch & 255) != 0) return -12;
  const int grid = dmoe_init();
  if (grid <= 0) return grid - 100;
  constexpr Layout L = layout();
  unsigned char* sb = reinterpret_cast<unsigned char*>(scratch);
  dmoe::Params p;
#if DM_TINY
  const LayerMaps* lm = layer_maps(reinterpret_cast<const void*>(w1), reinterpret_cast<const void*>(w2), nloc);
  if (!lm) return -13;
  p.mAc = lm->m[0]; p.mAs = lm->m[1]; p.mBc = lm->m[2]; p.mBs = lm->m[3];
  p.doneA = reinterpret_cast<int*>(sb + L.doneA);
  p.inter = reinterpret_cast<__nv_bfloat16*>(sb + L.xA);
  if (normw) return -14;  // the tiny build takes x after the norm
#else
  p.w1 = reinterpret_cast<const unsigned char*>(w1);
  p.w2 = reinterpret_cast<const unsigned char*>(w2);
  p.xready = reinterpret_cast<int*>(sb + L.xready);
  p.doneAs = reinterpret_cast<int*>(sb + L.doneAs);
  p.fcnt = reinterpret_cast<int*>(sb + L.fcnt);
  p.fix = reinterpret_cast<float*>(sb + L.fix);
  p.xA = reinterpret_cast<__nv_bfloat16*>(sb + L.xA);
  p.xB = reinterpret_cast<__nv_bfloat16*>(sb + L.xB);
  p.normw = reinterpret_cast<const float*>(normw);
#endif
  p.gs1 = reinterpret_cast<const float*>(gs1);
  p.gs2 = reinterpret_cast<const float*>(gs2);
  p.gain = reinterpret_cast<const float*>(gain);
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.topk_ids = reinterpret_cast<const int*>(ids);
  p.topk_w = reinterpret_cast<const float*>(tw);
  p.M = T;
  p.lo = lo;
  p.nloc = nloc;
  p.ctr = reinterpret_cast<int*>(sb + L.ctr);
  p.sspart = reinterpret_cast<float*>(sb + L.sspart);
  p.ybuf = reinterpret_cast<__nv_bfloat16*>(sb + L.ybuf);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(dmoe::NTL);
  cfg.dynamicSmemBytes = smem_bytes();
  cfg.stream = reinterpret_cast<cudaStream_t>(stream_);
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeCooperative;  // all CTAs resident at once, so the grid barrier cannot wait on a busy SM
  at[0].val.cooperative = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, dmoe::moe_decode, p);
  return e == cudaSuccess ? 0 : (int)e;
}
