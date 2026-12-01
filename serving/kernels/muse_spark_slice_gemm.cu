// Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
//
// One GPU's column slice of Muse Spark's pooler (8,192 -> 4,096) or unpooler (4,096 -> 8,192) at verify sizes, on
// Hopper: out[M, N] = x[M, K] @ w[N, K]^T with BF16 inputs, FP32 sums and BF16 out, for N = 512 or 1,024 (the slice a
// rank owns at TP8) and M of 1 to 64 tokens. Stock runs these through cuBLAS at about 0.8 TB/s (8.4 MB of weights in
// 6-9 us); this kernel splits K so every SM streams weights.
//
// Grid (N / 64, K / 512): a CTA multiplies 64 weight rows by up to 64 tokens over 512 K. It sends every copy of that
// range at once (cp.async, 64 KB of weights in flight on the SM), then one warpgroup issues wgmma piece by piece as
// the copies land, both operands in shared memory (no swizzle: 8 x 8 core matrices, 128 bytes apart along K and 1,024
// bytes apart along rows). The K / 512 CTAs of a tile form one cluster: each leaves its FP32 partial in shared memory,
// and each adds a share of the tile's outputs over all of them through distributed shared memory, in rank order, and
// rounds once to BF16. So the result is the same on every run; it differs from cuBLAS only in the order of the FP32
// sums. No scratch and no state outlives a call.
#include <cstdint>
#include <cuda_bf16.h>

namespace slice_gemm {

constexpr int TILE_N = 64;    // weight rows per CTA (one warpgroup's wgmma M)
constexpr int PIECE_K = 64;   // K per pipeline stage
constexpr int W_BYTES = TILE_N * PIECE_K * 2;  // 8 KB a stage

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
// no-swizzle K-major descriptor: start, leading offset (next core matrix along K), stride offset (next 8-row group)
__device__ __forceinline__ uint64_t desc(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32);
}
// byte offset of the 16-byte chunk (row r, K chunk kc of 8) in a [rows][64 K] tile laid out as core matrices
__device__ __forceinline__ uint32_t tile_off(int r, int kc) { return (uint32_t)((r >> 3) * 1024 + kc * 128 + (r & 7) * 16); }
// D[64 x 8 NT] (+)= A (shared, 64 x 16 BF16, K-major) * B (shared, 8 NT x 16 BF16, K-major); acc = 0 overwrites
template <int NT> struct SgMma;
template <> struct SgMma<1> {
  static __device__ __forceinline__ void run(float (&d)[1][4], uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
                 : "l"(da), "l"(db), "r"(acc));
  }
};
template <> struct SgMma<2> {
  static __device__ __forceinline__ void run(float (&d)[2][4], uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
                 : "l"(da), "l"(db), "r"(acc));
  }
};
template <> struct SgMma<3> {
  static __device__ __forceinline__ void run(float (&d)[3][4], uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %14, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, %12, %13, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3])
                 : "l"(da), "l"(db), "r"(acc));
  }
};
template <> struct SgMma<4> {
  static __device__ __forceinline__ void run(float (&d)[4][4], uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
                 : "l"(da), "l"(db), "r"(acc));
  }
};
template <> struct SgMma<5> {
  static __device__ __forceinline__ void run(float (&d)[5][4], uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %22, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, %20, %21, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3])
                 : "l"(da), "l"(db), "r"(acc));
  }
};
template <> struct SgMma<6> {
  static __device__ __forceinline__ void run(float (&d)[6][4], uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, %24, %25, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3])
                 : "l"(da), "l"(db), "r"(acc));
  }
};
template <> struct SgMma<7> {
  static __device__ __forceinline__ void run(float (&d)[7][4], uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %30, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, %28, %29, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3])
                 : "l"(da), "l"(db), "r"(acc));
  }
};
template <> struct SgMma<8> {
  static __device__ __forceinline__ void run(float (&d)[8][4], uint64_t da, uint64_t db, int acc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
                 : "l"(da), "l"(db), "r"(acc));
  }
};


__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
// a float4 at the same shared-memory offset in the CTA of the given cluster rank
__device__ __forceinline__ float4 ld_dsmem_f4(uint32_t saddr, int rank) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(remote) : "r"(saddr), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(remote) : "memory");
  return v;
}


constexpr int PIECES = 8;           // a CTA's K range: 512, all of it in shared memory at once
constexpr int K_RANGE = PIECES * PIECE_K;

template <int NT>   // tokens, padded: 8 NT (1..8)
__global__ void __launch_bounds__(128, 1) kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                  __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int MC = 8 * NT;
  constexpr int X_BYTES = MC * PIECE_K * 2;
  constexpr int STAGE = W_BYTES + X_BYTES;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x;
  const int nt = blockIdx.x, sp = blockIdx.y, S = gridDim.y;   // the S CTAs of a tile are one cluster, rank sp
  const int n0 = nt * TILE_N, k0 = sp * K_RANGE;
  const uint32_t base = smem_u32(sm);
  const __nv_bfloat16* wp = w + (size_t)n0 * K + k0;
  const __nv_bfloat16* xp = x + k0;

  // every copy of the CTA's K range goes out at once: 64 KB of weights in flight on this SM
#pragma unroll
  for (int p = 0; p < PIECES; ++p) {
    const uint32_t st = base + (uint32_t)(p * STAGE);
    const int kk = p * PIECE_K;
#pragma unroll
    for (int i = 0; i < (TILE_N * 8) / 128; ++i) {
      const int c = tid + 128 * i, r = c >> 3, kc = c & 7;
      cp16(st + tile_off(r, kc), wp + (size_t)r * K + kk + kc * 8, 16);
    }
#pragma unroll
    for (int i = 0; i < (MC * 8 + 127) / 128; ++i) {
      const int c = tid + 128 * i;
      if (c < MC * 8) {
        const int r = c >> 3, kc = c & 7;
        const bool live = r < M;
        cp16(st + W_BYTES + tile_off(r, kc), live ? (const void*)(xp + (size_t)r * K + kk + kc * 8) : (const void*)x,
             live ? 16 : 0);
      }
    }
    cp_commit();
  }

  float d[NT][4];
#pragma unroll
  for (int p = 0; p < PIECES; ++p) {
    switch (p) {   // wait for piece p: at most PIECES - 1 - p groups still pending
      case 0: cp_wait<PIECES - 1>(); break;
      case 1: cp_wait<PIECES - 2>(); break;
      case 2: cp_wait<PIECES - 3>(); break;
      case 3: cp_wait<PIECES - 4>(); break;
      case 4: cp_wait<PIECES - 5>(); break;
      case 5: cp_wait<PIECES - 6>(); break;
      case 6: cp_wait<PIECES - 7>(); break;
      default: cp_wait<0>(); break;
    }
    fence_async();
    __syncthreads();
    const uint32_t st = base + (uint32_t)(p * STAGE);
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < PIECE_K / 16; ++ks)
      SgMma<NT>::run(d, desc(st + ks * 256), desc(st + W_BYTES + ks * 256), (p > 0 || ks > 0) ? 1 : 0);
    wg_commit();
  }
  wg_wait<0>();

  // FP32 partial into this CTA's shared memory ([MC tokens][64 rows], rows fastest; the operand slots are free now),
  // then the S CTAs of the tile (one cluster) each add one share of the outputs over every CTA's partial, in rank order
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  float* pb = reinterpret_cast<float*>(sm);
  __syncthreads();   // every warp's wgmma reads of the operand slots are done before they are overwritten
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    const int t = 8 * j + 2 * c, r = 16 * warp + g;
    pb[t * 64 + r] = d[j][0];
    pb[(t + 1) * 64 + r] = d[j][1];
    pb[t * 64 + r + 8] = d[j][2];
    pb[(t + 1) * 64 + r + 8] = d[j][3];
  }
  cluster_sync();    // every CTA's partial is in its shared memory
  const uint32_t mine = smem_u32(pb);
  // outputs of the tile: MC tokens x 16 groups of 4 rows; rank sp adds groups sp, sp + S, ...
  for (int o = sp * 128 + tid; o < MC * 16; o += S * 128) {
    const int t = o >> 4, r4 = (o & 15) * 4;
    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t < M) {
#pragma unroll 4
      for (int q = 0; q < S; ++q) {
        const float4 v = ld_dsmem_f4(mine + (uint32_t)((t * 64 + r4) * 4), q);
        s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
      }
      __nv_bfloat162 lo = __floats2bfloat162_rn(s4.x, s4.y), hi = __floats2bfloat162_rn(s4.z, s4.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(out + (size_t)t * N + n0 + r4) = pk;
    }
  }
  cluster_sync();    // no CTA leaves while another still reads its shared memory
}

}  // namespace slice_gemm

// ---- host ----------------------------------------------------------------------------------------------------------
#include <cuda_runtime.h>

namespace slice_gemm {
template <int NT> constexpr int smem_bytes() { return PIECES * (W_BYTES + 8 * NT * PIECE_K * 2); }

template <int NT> int set_attrs() {
  if (cudaFuncSetAttribute(kernel<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<NT>()) != cudaSuccess)
    return -3;
  if (cudaFuncSetAttribute(kernel<NT>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) return -3;
  return 0;
}

template <int NT>
int launch(int tiles, int S, cudaStream_t st, const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int M,
           int N, int K) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(tiles, S, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.dynamicSmemBytes = smem_bytes<NT>();
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = S;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel<NT>, x, w, out, M, N, K) == cudaSuccess ? 0 : -4;
}
}  // namespace slice_gemm

// No scratch: the split sums go through distributed shared memory. Kept for the wrapper's interface.
int64_t sg_scratch_bytes() { return 256; }

// Sets every build's shared-memory size and allows clusters of 16; call once before graph capture. 0 on success.
int sg_init() {
  using namespace slice_gemm;
  int rc = set_attrs<1>() | set_attrs<2>() | set_attrs<3>() | set_attrs<4>() | set_attrs<5>() | set_attrs<6>() |
           set_attrs<7>() | set_attrs<8>();
  return rc ? -3 : 0;
}

// out[M, N] = x[M, K] @ w[N, K]^T, all BF16 and row-major. 0 when launched, below 0 when the shape is not served (the
// caller falls back) or the launch failed. Serves 1 <= M <= 64, N a multiple of 64, K = 512 S with S = 2..16 and
// (N / 64) x S <= 128 CTAs.
int sg_run(int64_t x, int64_t w, int64_t out, int64_t scratch, int64_t M_, int64_t N_, int64_t K_, int64_t stream_) {
  using namespace slice_gemm;
  (void)scratch;
  const int M = (int)M_, N = (int)N_, K = (int)K_;
  if (M < 1 || M > 64 || N < 64 || N % 64 || K % K_RANGE) return -1;
  const int tiles = N / 64, S = K / K_RANGE;
  if (S < 2 || S > 16 || tiles * S > 128) return -1;
  const int NT = (M + 7) / 8;
  const auto xp = reinterpret_cast<const __nv_bfloat16*>(x);
  const auto wp = reinterpret_cast<const __nv_bfloat16*>(w);
  const auto op = reinterpret_cast<__nv_bfloat16*>(out);
  const auto st = reinterpret_cast<cudaStream_t>(stream_);
  switch (NT) {
    case 1: return launch<1>(tiles, S, st, xp, wp, op, M, N, K);
    case 2: return launch<2>(tiles, S, st, xp, wp, op, M, N, K);
    case 3: return launch<3>(tiles, S, st, xp, wp, op, M, N, K);
    case 4: return launch<4>(tiles, S, st, xp, wp, op, M, N, K);
    case 5: return launch<5>(tiles, S, st, xp, wp, op, M, N, K);
    case 6: return launch<6>(tiles, S, st, xp, wp, op, M, N, K);
    case 7: return launch<7>(tiles, S, st, xp, wp, op, M, N, K);
    default: return launch<8>(tiles, S, st, xp, wp, op, M, N, K);
  }
}
