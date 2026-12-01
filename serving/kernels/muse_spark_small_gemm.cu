// MIT License
//
// Copyright (c) 2026 Nathen Fernandes
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Derived from Nathen Fernandes's v18 dense-projection kernels (MIT), by way of team maxgrev's router kernel
// (muse_spark_router.cu, from its muse_bf16_proj submission v078). Modified by team maxgrev (Muse Spark Open Kernel
// Challenge, Nov 2026): one BF16 weight in place of the router's hi / lo pair, a BF16 output, any K and N that are
// multiples of 64.
//
// y [m, n] = x [m, k] @ w [n, k]^T in BF16 with FP32 sums, for few rows of x (decode and verify steps). A cluster
// of S CTAs splits K; each CTA streams its share of a 64-row weight tile and of x by TMA into a ring of ST stages and
// multiplies with wgmma (the weight rows are wgmma's M, the tokens its N = BN); the partial sums meet in distributed
// shared memory and the owner of each output adds them in rank order, so every run gives the same bits. PIPE bit 0
// keeps one wgmma group in flight, bit 1 adds a producer warpgroup.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define SG __device__ __forceinline__
SG uint32_t sg_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SG void sg_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
SG void sg_expect(uint32_t b, int n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
SG void sg_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }"
               ::"r"(b), "r"(ph) : "memory");
}
SG uint32_t sg_map(uint32_t a, int r) {
  uint32_t b;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(a), "r"(r));
  return b;
}
SG void sg_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
               ::"r"(d), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(b) : "memory");
}
SG void sg_add(float4& a, float4 b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
// K-major tile in 128-byte swizzle: 8-row groups 1024 bytes apart
SG uint64_t sg_desc(uint32_t a) { return (uint64_t)((a & 0x3ffff) >> 4) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62); }
SG void sg_tma(uint32_t dst, const void* tm, int k, int r, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];"
               ::"r"(dst), "l"(tm), "r"(k), "r"(r), "r"(bar) : "memory");
}

SG void sg_mma(float (&d)[4], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, 1, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b));
}
SG void sg_mma(float (&d)[8], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 1, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "l"(a), "l"(b));
}
SG void sg_mma(float (&d)[16], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
               "}, %16, %17, 1, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(a), "l"(b));
}
SG void sg_mma(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
               "}, %32, %33, 1, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(a), "l"(b));
}

SG void sg_mma(float (&d)[64], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
               "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
               "}, %64, %65, 1, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(a), "l"(b));
}
SG void sg_mma(float (&d)[128], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
               "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
               "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, "
               "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, "
               "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, "
               "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
               "}, %128, %129, 1, 1, 1, 0, 0;"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
                 "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                 "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
                 "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
                 "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
                 "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
                 "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
                 "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
                 "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
               : "l"(a), "l"(b));
}

// grid (n / 64 * S, ceil(m / BN)); nkb: 64-K blocks per CTA (k / 64 / S)
template <int BN, int S, int ST, int PIPE>
__global__ __launch_bounds__((PIPE & 2) ? 256 : 128) void sg_kernel(const __grid_constant__ CUtensorMap tw,
                                                                   const __grid_constant__ CUtensorMap tx,
                                                                   __nv_bfloat16* out, int m, int ldo, int nkb) {
  constexpr int WB = 64 * 128, XB = BN * 128, SB = WB + XB;
  constexpr int NV = 64 * BN / 4, OWN = NV / S;  // float4s in a tile; each rank sums OWN of them
  static_assert(NV % S == 0, "the cluster must split the tile evenly");
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, lane = tid & 31, rank = blockIdx.x % S;
  const int row = blockIdx.x / S * 64, tok = blockIdx.y * BN, kb = rank * nkb;
  const uint32_t base = sg_smem(sm), bars = base + ST * SB, empty = bars + ST * 8;
  const uint32_t rb = (empty + ((PIPE & 2) ? ST * 8 : 0) + 15) & ~15u, recv = rb + 16;
  auto load = [&](int i) {
    const int st = i % ST;
    const uint32_t b = bars + st * 8, d = base + st * SB;
    sg_expect(b, SB);
    sg_tma(d, &tw, (kb + i) * 64, row, b);
    sg_tma(d + WB, &tx, (kb + i) * 64, tok, b);
  };
  const bool producer = tid == ((PIPE & 2) ? 128 : 0);
  if (producer) {
#pragma unroll
    for (int i = 0; i < ST; i++) {
      sg_init(bars + i * 8, 1);
      if constexpr (PIPE & 2) sg_init(empty + i * 8, 4);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    // the weights depend on no earlier kernel: their first stages may start before the previous kernel ends
    for (int i = 0; i < ST && i < nkb; i++) {
      sg_expect(bars + i * 8, SB);
      sg_tma(base + i * SB, &tw, (kb + i) * 64, row, bars + i * 8);
    }
  }
  // launched with programmatic stream serialization, wait here for the previous kernel (it writes x); otherwise a
  // no-op
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (producer) {
    for (int i = 0; i < ST && i < nkb; i++) sg_tma(base + i * SB + WB, &tx, (kb + i) * 64, tok, bars + i * 8);
    if constexpr (S > 1) {
      sg_init(rb, 1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      sg_expect(rb, (S - 1) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the next kernel may start its own prologue
  if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if constexpr (PIPE & 2) {
    if (tid >= 128) {
      if (tid == 128) {
        for (int i = ST; i < nkb; i++) {
          sg_wait(empty + (i % ST) * 8, ((i / ST) - 1) & 1);
          load(i);
        }
      }
      if constexpr (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      return;
    }
  }
  float acc[BN / 2];
#pragma unroll
  for (int j = 0; j < BN / 2; j++) acc[j] = 0.f;
  int prev = 0;
#pragma unroll 1
  for (int i = 0; i < nkb; i++) {
    const int st = i % ST;
    sg_wait(bars + st * 8, (i / ST) & 1);
    const uint32_t w = base + st * SB, x = w + WB;
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int q = 0; q < 4; q++) sg_mma(acc, sg_desc(w + q * 32), sg_desc(x + q * 32));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    if constexpr (PIPE & 1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    if constexpr (PIPE & 2) {  // the producer warpgroup refills a stage once all four warps are done with it
      if constexpr (PIPE & 1) {
        if (i > 0 && prev + ST < nkb && lane == 0)
          asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty + (prev % ST) * 8) : "memory");
      } else {
        if (i + ST < nkb && lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty + st * 8) : "memory");
      }
    } else if constexpr (PIPE & 1) {
      if (i > 0 && prev + ST < nkb && tid == 0) load(prev + ST);
    } else {
      if (i + ST < nkb && tid == 0) load(i + ST);
    }
    prev = i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  // float4 v of the tile: thread v % 128, accumulator group v / 128; weight rows a (+8), tokens b, b + 1
  auto emit = [&](int v, float4 z) {
    const int t = v % 128, j = v / 128, ln = t & 31, wr = t >> 5;
    const int ar = wr * 16 + (ln >> 2), bc = j * 8 + (ln & 3) * 2;
    const float vv[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int tr = tok + bc + (c & 1);
      if (tr < m) out[(int64_t)tr * ldo + row + ar + (c / 2) * 8] = __float2bfloat16_rn(vv[c]);
    }
  };
  if constexpr (S == 1) {
#pragma unroll
    for (int j = 0; j < BN / 8; j++) emit(j * 128 + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 8; j++) {
      const int v = j * 128 + tid, dst = v / OWN, local = v % OWN;
      const float4 val = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      const uint32_t addr = recv + (rank * OWN + local) * 16;
      if (dst == rank) *(float4*)(sm + (addr - base)) = val;
      else sg_push(sg_map(addr, dst), val, sg_map(rb, dst));
    }
    if constexpr (PIPE & 2) asm volatile("bar.sync 1, 128;" ::: "memory");
    else __syncthreads();
    sg_wait(rb, 0);
    for (int t = tid; t < OWN; t += 128) {
      float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
      for (int r = 0; r < S; r++) sg_add(sum, *(float4*)(sm + recv - base + (r * OWN + t) * 16));
      emit(rank * OWN + t, sum);
    }
  }
}

// ---- the attention output's norm-gate folded into the o GEMM (decode and verify sizes)
// y [m, n] = ng(x) @ w[n, k]^T where ng is Muse's o-gate step as stock's norm_gate kernel forms it at these sizes
// (8-byte vectors: a warp per 128-wide head row, 4 values a lane): rstd = rsqrtf(sum(x^2) / 128 + eps), the sum an
// FMA chain over the lane's values then a 32-lane butterfly; then x * rstd * sigmoid(g), rounded once to BF16. The
// CTA forms its K range's rows straight into the swizzled x tiles while its first weight stages load.
SG float sg_sigmoid_gate(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }

template <int BN, int S, int ST>
__global__ __launch_bounds__(128) void sgn_kernel(const __grid_constant__ CUtensorMap tw, const __nv_bfloat16* __restrict__ x,
                                                  int ldx, const __nv_bfloat16* __restrict__ g, int ldg, float eps,
                                                  __nv_bfloat16* out, int m, int ldo, int nkb) {
  constexpr int WB = 64 * 128, XB = BN * 128;
  constexpr int NV = 64 * BN / 4, OWN = NV / S;
  static_assert(NV % S == 0, "the cluster must split the tile evenly");
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rank = blockIdx.x % S;
  const int row = blockIdx.x / S * 64, tok = blockIdx.y * BN, kb = rank * nkb;
  const uint32_t base = sg_smem(sm);
  const uint32_t xt = base + ST * WB;                 // nkb x tiles of BN rows, 1024-aligned
  const uint32_t bars = xt + nkb * XB;
  const uint32_t rb = (bars + ST * 8 + 15) & ~15u, recv = rb + 16;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < ST; i++) sg_init(bars + i * 8, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    for (int i = 0; i < ST && i < nkb; i++) {
      sg_expect(bars + i * 8, WB);
      sg_tma(base + i * WB, &tw, (kb + i) * 64, row, bars + i * 8);
    }
    if constexpr (S > 1) {
      sg_init(rb, 1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      sg_expect(rb, (S - 1) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  // the norm-gate rows of this CTA's K range (heads kb * 64 / 128 on), a warp a (token, head) row
  const int nh = nkb / 2, k0 = kb * 64;
  for (int r = warp; r < BN * nh; r += 4) {
    const int t = r / nh, hh = r - t * nh, tg = tok + t;
    float v[4] = {0.f, 0.f, 0.f, 0.f}, gv[4] = {0.f, 0.f, 0.f, 0.f};
    if (tg < m) {
      const uint2 xr = *reinterpret_cast<const uint2*>(x + (int64_t)tg * ldx + k0 + hh * 128 + lane * 4);
      const uint2 gr = *reinterpret_cast<const uint2*>(g + (int64_t)tg * ldg + k0 + hh * 128 + lane * 4);
      const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
      const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
      const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.x));
      const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.y));
      v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
      gv[0] = c.x; gv[1] = c.y; gv[2] = d.x; gv[3] = d.y;
    }
    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; e++) ss = fmaf(v[e], v[e], ss);
#pragma unroll
    for (int mk = 16; mk >= 1; mk >>= 1) ss = ss + __shfl_xor_sync(0xffffffffu, ss, mk, 32);
    const float rstd = rsqrtf(ss / 128.0f + eps);
    float y[4];
#pragma unroll
    for (int e = 0; e < 4; e++) y[e] = v[e] * rstd * sg_sigmoid_gate(gv[e]);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(y[0], y[1]), y1 = __floats2bfloat162_rn(y[2], y[3]);
    // K hh * 128 + 4 lane of this range: tile 2 hh + lane / 16, 16-byte chunk (lane % 16) / 2 swizzled by the row
    const int tile = 2 * hh + (lane >> 4), ch = (lane & 15) >> 1;
    const uint32_t a = xt + tile * XB + t * 128 + ((ch ^ (t & 7)) << 4) + ((lane & 1) << 3);
    uint2 pk;
    pk.x = *reinterpret_cast<const uint32_t*>(&y0);
    pk.y = *reinterpret_cast<const uint32_t*>(&y1);
    *reinterpret_cast<uint2*>(sm + (a - base)) = pk;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the x tiles are read by wgmma (the async proxy)
  __syncthreads();
  if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[BN / 2];
#pragma unroll
  for (int j = 0; j < BN / 2; j++) acc[j] = 0.f;
  int prev = 0;
#pragma unroll 1
  for (int i = 0; i < nkb; i++) {
    const int st = i % ST;
    sg_wait(bars + st * 8, (i / ST) & 1);
    const uint32_t w = base + st * WB, xx = xt + i * XB;
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int q = 0; q < 4; q++) sg_mma(acc, sg_desc(w + q * 32), sg_desc(xx + q * 32));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j])::"memory");
    if (i > 0 && prev + ST < nkb && tid == 0) {
      const int nx = prev + ST, ns = nx % ST;
      sg_expect(bars + ns * 8, WB);
      sg_tma(base + ns * WB, &tw, (kb + nx) * 64, row, bars + ns * 8);
    }
    prev = i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  auto emit = [&](int vv, float4 z) {
    const int tt = vv % 128, j = vv / 128, ln = tt & 31, wr = tt >> 5;
    const int ar = wr * 16 + (ln >> 2), bc = j * 8 + (ln & 3) * 2;
    const float q4[4] = {z.x, z.y, z.z, z.w};
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int tr = tok + bc + (c & 1);
      if (tr < m) out[(int64_t)tr * ldo + row + ar + (c / 2) * 8] = __float2bfloat16_rn(q4[c]);
    }
  };
  if constexpr (S == 1) {
#pragma unroll
    for (int j = 0; j < BN / 8; j++) emit(j * 128 + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 8; j++) {
      const int vv = j * 128 + tid, dst = vv / OWN, local = vv % OWN;
      const float4 val = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      const uint32_t addr = recv + (rank * OWN + local) * 16;
      if (dst == rank) *(float4*)(sm + (addr - base)) = val;
      else sg_push(sg_map(addr, dst), val, sg_map(rb, dst));
    }
    __syncthreads();
    sg_wait(rb, 0);
    for (int t2 = tid; t2 < OWN; t2 += 128) {
      float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
      for (int r = 0; r < S; r++) sg_add(sum, *(float4*)(sm + recv - base + (r * OWN + t2) * 16));
      emit(rank * OWN + t2, sum);
    }
  }
}

typedef CUresult (*SG_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// a [outer, inner] BF16 matrix with rows ld elements apart, boxes of 64 x box
static int sg_map_host(CUtensorMap* tm, int64_t p, int inner, int outer, int ld, int box) {
  static SG_Encode enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc)
      return -100;
  }
  cuuint64_t dims[2] = {(uint64_t)inner, (uint64_t)outer}, stride[1] = {(uint64_t)ld * 2};
  cuuint32_t sz[2] = {64, (uint32_t)box}, es[2] = {1, 1};
  return (int)enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, stride, sz, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template <int BN, int S, int ST, int PIPE>
static int sg_launch_t(int64_t w, int n, int k, int ldw, int64_t x, int ldx, int64_t out, int ldo, int m, int64_t stream,
                       int query, int pdl) {
  constexpr int bytes = ST * (64 + BN) * 128 + ST * 8 * ((PIPE & 2) ? 2 : 1) + 48 + (S > 1 ? 64 * BN * 4 : 0);
  if (n % 64 || k % (64 * S) || m < 1) return -98;
  auto fn = sg_kernel<BN, S, ST, PIPE>;
  static bool configured = false;
  if (!configured) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return -(int)e;
    e = cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return -(int)e;
    configured = true;
  }
  if (query == 2) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, fn);
    return fa.numRegs * 1000 + fa.localSizeBytes;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64 * S, (m + BN - 1) / BN, 1);
  cfg.blockDim = dim3((PIPE & 2) ? 256 : 128);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (S > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na++].val.clusterDim = {S, 1, 1};
  }
  if (pdl) {  // may start while the previous kernel in the stream finishes (programmatic dependent launch)
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na++].val.programmaticStreamSerializationAllowed = 1;
  }
  cfg.attrs = na ? attr : nullptr;
  cfg.numAttrs = na;
  if (query == 1) {
    int c = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&c, fn, &cfg);
    return e == cudaSuccess ? c : -(int)e;
  }
  CUtensorMap tw, tx;
  int e = sg_map_host(&tw, w, k, n, ldw, 64);
  if (e) return e;
  e = sg_map_host(&tx, x, k, m, ldx, BN);
  if (e) return e;
  cudaError_t err = cudaLaunchKernelEx(&cfg, fn, tw, tx, (__nv_bfloat16*)out, m, ldo, k / 64 / S);
  return err == cudaSuccess ? 0 : (int)err;
}

// configs: (BN, S, ST, PIPE)
int sg_launch(int id, int64_t w, int n, int k, int ldw, int64_t x, int ldx, int64_t out, int ldo, int m, int64_t stream,
              int query, int pdl) {
  switch (id) {
    case 0: return sg_launch_t<32, 16, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 1: return sg_launch_t<32, 8, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 2: return sg_launch_t<32, 4, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 3: return sg_launch_t<32, 2, 6, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 4: return sg_launch_t<32, 1, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 5: return sg_launch_t<64, 8, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 6: return sg_launch_t<64, 4, 8, 3>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 7: return sg_launch_t<64, 2, 8, 3>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 8: return sg_launch_t<64, 1, 6, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 9: return sg_launch_t<16, 16, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 10: return sg_launch_t<16, 8, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 11: return sg_launch_t<8, 16, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 12: return sg_launch_t<8, 8, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 13: return sg_launch_t<16, 4, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 14: return sg_launch_t<16, 2, 6, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 15: return sg_launch_t<16, 1, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 16: return sg_launch_t<64, 2, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 17: return sg_launch_t<64, 1, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 18: return sg_launch_t<128, 2, 3, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 19: return sg_launch_t<128, 4, 3, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 20: return sg_launch_t<128, 1, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 21: return sg_launch_t<64, 4, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 22: return sg_launch_t<128, 8, 3, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 23: return sg_launch_t<256, 1, 3, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 24: return sg_launch_t<32, 2, 4, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    case 25: return sg_launch_t<256, 2, 2, 1>(w, n, k, ldw, x, ldx, out, ldo, m, stream, query, pdl);
    default: return -99;
  }
}

template <int BN, int S, int ST>
static int sgn_launch_t(int64_t w, int n, int k, int ldw, int64_t x, int ldx, int64_t g, int ldg, float eps, int64_t out,
                        int ldo, int m, int64_t stream) {
  if (n % 64 || k % (128 * S) || m < 1) return -98;
  const int nkb = k / 64 / S;
  const int bytes = ST * 64 * 128 + nkb * BN * 128 + ST * 8 + 48 + (S > 1 ? 64 * BN * 4 : 0);
  auto fn = sgn_kernel<BN, S, ST>;
  static int configured = 0;
  if (configured < bytes) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return -(int)e;
    e = cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return -(int)e;
    configured = bytes;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64 * S, (m + BN - 1) / BN, 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim = {S, 1, 1};
  if (S > 1) {
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  }
  CUtensorMap tw;
  int e = sg_map_host(&tw, w, k, n, ldw, 64);
  if (e) return e;
  cudaError_t err = cudaLaunchKernelEx(&cfg, fn, tw, (const __nv_bfloat16*)x, ldx, (const __nv_bfloat16*)g, ldg, eps,
                                       (__nv_bfloat16*)out, m, ldo, nkb);
  return err == cudaSuccess ? 0 : (int)err;
}

// norm-gate configs: (BN, S, ST)
int sgn_launch(int id, int64_t w, int n, int k, int ldw, int64_t x, int ldx, int64_t g, int ldg, float eps, int64_t out,
               int ldo, int m, int64_t stream) {
  switch (id) {
    case 0: return sgn_launch_t<8, 2, 6>(w, n, k, ldw, x, ldx, g, ldg, eps, out, ldo, m, stream);
    case 1: return sgn_launch_t<16, 2, 6>(w, n, k, ldw, x, ldx, g, ldg, eps, out, ldo, m, stream);
    case 2: return sgn_launch_t<32, 2, 6>(w, n, k, ldw, x, ldx, g, ldg, eps, out, ldo, m, stream);
    case 3: return sgn_launch_t<16, 1, 4>(w, n, k, ldw, x, ldx, g, ldg, eps, out, ldo, m, stream);
    case 4: return sgn_launch_t<32, 1, 4>(w, n, k, ldw, x, ldx, g, ldg, eps, out, ldo, m, stream);
    case 5: return sgn_launch_t<8, 1, 4>(w, n, k, ldw, x, ldx, g, ldg, eps, out, ldo, m, stream);
    default: return -99;
  }
}
