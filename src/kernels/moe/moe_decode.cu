#include <mutex>
// NVFP4 GPU-resident MoE decode/verify kernels for Qwen4-35B-A3B.
// Adapted from ingine:native/src/kernels/moe/moe.cu (Apache-2.0) for Qwen4-35B-A3B:
//   H = 2048, I = 512, E = 256, TOPK = 8, MAXM = 8.
//   Separate gate_factor / up_factor per expert via lane row-parity (g & 1).
//   Standard SwiGLU (silu(gate) * up) and fused y_shared + 4-stream GR residual write.

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/score_id_order.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

constexpr int H = dims::kHidden;            // 2048
constexpr int I = dims::kExpertInter;       // 512
constexpr int E = dims::kExperts;           // 256
constexpr int TOPK = dims::kTopK;           // 8
constexpr int MAXM = 8;  // decode kernel width; T=9..64 uses bit-exact grouped MoE
constexpr int TILE = 16;                    // weight rows per block
constexpr int UP_WARPS = 4;                 // 4 warps x 4 strided pipelined 128-col chunks = H
constexpr int UP_ITERS = (H / 128) / UP_WARPS;
constexpr int DOWN_GROUPS = I / 128;        // 4 column groups of W2
constexpr int DOWN_PAR = (I == 256) ? 8 : 4; // 8 experts in flight for TP2 (16 warps/CTA)

static_assert(H == 2048 && (I == 512 || I == 256) && E == 256 && TOPK == 8 && MAXM == 8);

constexpr l2::Evict WEIGHT_L2 = l2::Evict::first;

__device__ __forceinline__ uint4 ld_stream(const void* p, std::uint64_t pol) {
    uint4 v;
    if constexpr (l2::hinted<WEIGHT_L2>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    return v;
}

__device__ __forceinline__ std::uint16_t ld_scale2(const void* p, std::uint64_t pol) {
    std::uint16_t v;
    if constexpr (l2::hinted<WEIGHT_L2>) {
        asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    } else {
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    }
    return v;
}

__device__ __forceinline__ uint4 ld_dep(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ int ld_dep(const int* p) {
    int v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float ld_dep(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ std::uint64_t ld_dep_u64(const std::uint64_t* p) {
    std::uint64_t v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

struct ChunkNvfp4 {
    uint4 q;           // 32 E2M1 codes (even element in low nibble)
    std::uint16_t s;   // 2 E4M3 block scales (16 elements each)
};

__device__ __forceinline__ ChunkNvfp4 load_chunk(const std::uint8_t* codes,
                                                 const std::uint8_t* scales, int c,
                                                 std::uint64_t pol) {
    ChunkNvfp4 ch;
    ch.q = ld_stream(codes + 16 * c, pol);
    ch.s = ld_scale2(scales + 2 * c, pol);
    return ch;
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                         std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct Frag {
    ChunkNvfp4 r0, r1;
};

template <int K>
__device__ __forceinline__ void load_w(Frag& f, const std::uint8_t* codes,
                                       const std::uint8_t* scales, int c, std::uint64_t pol) {
    constexpr int CB = K / 2, SB = K / 16;
    f.r0 = load_chunk(codes, scales, c, pol);
    f.r1 = load_chunk(codes + 8 * CB, scales + 8 * SB, c, pol);
}

// pdl_wait / pdl_trigger / pdl_coherent / pdl_load_settled come from kernels/common/pdl.cuh.

// Direct bit-exact E2M1 -> BF16x2 + native HFMA2.BF16_V2 scale multiply (on SM86+, E2M1 has <=2
// mantissa bits and E4M3 <=3 mantissa bits, so their product fits with zero rounding in BF16)
// with streamed L1-resident x loads to save 32 regs per double-buffered Frag.
__device__ __forceinline__ void mma_frag(const Frag& f, const __nv_bfloat16* xrow, int c,
                                         float (&d)[4]) {
    const std::uint32_t s0_raw = f16x2_from_e4m3x2(f.r0.s);
    const float2 s0f = __half22float2(*reinterpret_cast<const __half2*>(&s0_raw));
    const __nv_bfloat162 s0_lo = __float2bfloat162_rn(s0f.x);
    const __nv_bfloat162 s0_hi = __float2bfloat162_rn(s0f.y);

    const std::uint32_t s1_raw = f16x2_from_e4m3x2(f.r1.s);
    const float2 s1f = __half22float2(*reinterpret_cast<const __half2*>(&s1_raw));
    const __nv_bfloat162 s1_lo = __float2bfloat162_rn(s1f.x);
    const __nv_bfloat162 s1_hi = __float2bfloat162_rn(s1f.y);

    const std::uint32_t w0[4] = {f.r0.q.x, f.r0.q.y, f.r0.q.z, f.r0.q.w};
    const std::uint32_t w1[4] = {f.r1.q.x, f.r1.q.y, f.r1.q.z, f.r1.q.w};
    const std::uint8_t* xp = xrow ? reinterpret_cast<const std::uint8_t*>(xrow + 32 * c) : nullptr;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint4 xq = {0u, 0u, 0u, 0u};
        if (xp) xq = ld_dep(xp + 16 * w);
        const __nv_bfloat162 sc0 = w < 2 ? s0_lo : s0_hi;
        const __nv_bfloat162 sc1 = w < 2 ? s1_lo : s1_hi;
        std::uint32_t a0, a1, b0, b1;
        bf16x2_from_e2m1x2_lo16(w0[w], a0, a1);
        bf16x2_from_e2m1x2_lo16(w1[w], b0, b1);
        const __nv_bfloat162 ca0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sc0);
        const __nv_bfloat162 ca1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sc0);
        const __nv_bfloat162 cb0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b0), sc1);
        const __nv_bfloat162 cb1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b1), sc1);
        mma_bf16(d,
                 *reinterpret_cast<const std::uint32_t*>(&ca0),
                 *reinterpret_cast<const std::uint32_t*>(&cb0),
                 *reinterpret_cast<const std::uint32_t*>(&ca1),
                 *reinterpret_cast<const std::uint32_t*>(&cb1),
                 xq.x, xq.y);
        bf16x2_from_e2m1x2_lo16(w0[w] >> 16, a0, a1);
        bf16x2_from_e2m1x2_lo16(w1[w] >> 16, b0, b1);
        const __nv_bfloat162 ca2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sc0);
        const __nv_bfloat162 ca3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sc0);
        const __nv_bfloat162 cb2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b0), sc1);
        const __nv_bfloat162 cb3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b1), sc1);
        mma_bf16(d,
                 *reinterpret_cast<const std::uint32_t*>(&ca2),
                 *reinterpret_cast<const std::uint32_t*>(&cb2),
                 *reinterpret_cast<const std::uint32_t*>(&ca3),
                 *reinterpret_cast<const std::uint32_t*>(&cb3),
                 xq.z, xq.w);
    }
}

struct FragX {
    ChunkNvfp4 r0, r1;
    std::uint32_t x[16];
};

template <int K>
__device__ __forceinline__ void load_w_x(FragX& f, const std::uint8_t* codes,
                                         const std::uint8_t* scales, int c, std::uint64_t pol) {
    constexpr int CB = K / 2, SB = K / 16;
    f.r0 = load_chunk(codes, scales, c, pol);
    f.r1 = load_chunk(codes + 8 * CB, scales + 8 * SB, c, pol);
}

__device__ __forceinline__ void load_x(FragX& f, const __nv_bfloat16* xrow, int c) {
    if (xrow) {
        const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q = ld_dep(xp + 16 * v);
            f.x[4 * v] = q.x, f.x[4 * v + 1] = q.y, f.x[4 * v + 2] = q.z, f.x[4 * v + 3] = q.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) f.x[v] = 0;
    }
}

__device__ __forceinline__ void mma_frag_x(const FragX& f, float (&d)[4]) {
    const std::uint32_t s0_raw = f16x2_from_e4m3x2(f.r0.s);
    const float2 s0f = __half22float2(*reinterpret_cast<const __half2*>(&s0_raw));
    const __nv_bfloat162 s0_lo = __float2bfloat162_rn(s0f.x);
    const __nv_bfloat162 s0_hi = __float2bfloat162_rn(s0f.y);

    const std::uint32_t s1_raw = f16x2_from_e4m3x2(f.r1.s);
    const float2 s1f = __half22float2(*reinterpret_cast<const __half2*>(&s1_raw));
    const __nv_bfloat162 s1_lo = __float2bfloat162_rn(s1f.x);
    const __nv_bfloat162 s1_hi = __float2bfloat162_rn(s1f.y);

    const std::uint32_t w0[4] = {f.r0.q.x, f.r0.q.y, f.r0.q.z, f.r0.q.w};
    const std::uint32_t w1[4] = {f.r1.q.x, f.r1.q.y, f.r1.q.z, f.r1.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const __nv_bfloat162 sc0 = w < 2 ? s0_lo : s0_hi;
        const __nv_bfloat162 sc1 = w < 2 ? s1_lo : s1_hi;
        std::uint32_t a0, a1, b0, b1;
        bf16x2_from_e2m1x2_lo16(w0[w], a0, a1);
        bf16x2_from_e2m1x2_lo16(w1[w], b0, b1);
        const __nv_bfloat162 ca0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sc0);
        const __nv_bfloat162 ca1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sc0);
        const __nv_bfloat162 cb0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b0), sc1);
        const __nv_bfloat162 cb1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b1), sc1);
        mma_bf16(d,
                 *reinterpret_cast<const std::uint32_t*>(&ca0),
                 *reinterpret_cast<const std::uint32_t*>(&cb0),
                 *reinterpret_cast<const std::uint32_t*>(&ca1),
                 *reinterpret_cast<const std::uint32_t*>(&cb1),
                 f.x[4 * w + 0], f.x[4 * w + 1]);
        bf16x2_from_e2m1x2_lo16(w0[w] >> 16, a0, a1);
        bf16x2_from_e2m1x2_lo16(w1[w] >> 16, b0, b1);
        const __nv_bfloat162 ca2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sc0);
        const __nv_bfloat162 ca3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sc0);
        const __nv_bfloat162 cb2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b0), sc1);
        const __nv_bfloat162 cb3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b1), sc1);
        mma_bf16(d,
                 *reinterpret_cast<const std::uint32_t*>(&ca2),
                 *reinterpret_cast<const std::uint32_t*>(&cb2),
                 *reinterpret_cast<const std::uint32_t*>(&ca3),
                 *reinterpret_cast<const std::uint32_t*>(&cb3),
                 f.x[4 * w + 2], f.x[4 * w + 3]);
    }
}

__device__ __forceinline__ std::uint64_t slot_mask(int e, int lo, int hi) {
    const std::uint32_t m0 = __ballot_sync(0xffffffffu, lo == e);
    const std::uint32_t m1 = __ballot_sync(0xffffffffu, hi == e);
    return std::uint64_t(m0) | (std::uint64_t(m1) << 32);
}

// --------------------------------------------------------------------------------------- router
// One warp per token: FP32 softmax over 256 logits, top-8 (ties -> lower id), renormalize.

// Top-8 of one token's router logits (ties -> lower id) and their renormalized softmax weights:
// lane k < 8 returns selection k. Shared by the decode and the expert-grouped router.
__device__ __forceinline__ void route_token_top8(const float* row, int lane, int& sel_e,
                                                 float& sel_w) {
    int my_sel_e   = 0;
    float my_sel_v = 0.0f;
    float vmax     = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    std::uint32_t scores[8];
    std::uint32_t my_best_s = 0u;
    int my_best_i           = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint32_t sc = ordered_score_bits(row[lane + i * 32]);
        scores[i]              = sc;
        if (i == 0 || sc > my_best_s) {
            my_best_s = sc;
            my_best_i = i;
        }
    }
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const std::uint32_t win_s = __reduce_max_sync(0xffffffffu, my_best_s);
        const std::uint32_t tie_m = __ballot_sync(0xffffffffu, my_best_s == win_s);
        int win_e;
        if (__popc(tie_m) == 1) {
            const int win_lane = __ffs(tie_m) - 1;
            const int win_i    = __shfl_sync(0xffffffffu, my_best_i, win_lane);
            win_e              = win_lane + win_i * 32;
        } else {
            const int my_cand_e = (my_best_s == win_s) ? (lane + my_best_i * 32) : 0x7fffffff;
            win_e               = __reduce_min_sync(0xffffffffu, my_cand_e);
        }
        const std::uint32_t win_bits = (win_s & 0x80000000u) != 0 ? (win_s ^ 0x80000000u) : ~win_s;
        const float win_v            = __uint_as_float(win_bits);
        if (k == 0) vmax = win_v;
        if (lane == k) {
            my_sel_e = win_e;
            my_sel_v = win_v;
        }
        if ((win_e & 31) == lane) {
            scores[win_e >> 5]   = 0u;
            std::uint32_t next_s = 0u;
            int next_i           = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (scores[i] > next_s) {
                    next_s = scores[i];
                    next_i = i;
                }
            }
            my_best_s = next_s;
            my_best_i = next_i;
        }
    }
#else
    std::uint64_t keys[8];
    std::uint64_t my_best = 0ull;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint64_t key = score_id_order_key(row[lane + i * 32], lane + i * 32);
        keys[i]                 = key;
        if (key > my_best) my_best = key;
    }
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        std::uint64_t win = my_best;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const std::uint64_t other = __shfl_xor_sync(0xffffffffu, win, o);
            if (other > win) win = other;
        }
        if (k == 0) vmax = score_from_order_key(win);
        if (lane == k) {
            my_sel_e = id_from_order_key(win);
            my_sel_v = score_from_order_key(win);
        }
        if (my_best == win) {
            std::uint64_t next = 0ull;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (keys[i] == win) {
                    keys[i] = 0ull;
                } else if (keys[i] > next) {
                    next = keys[i];
                }
            }
            my_best = next;
        }
    }
#endif

    sel_e = my_sel_e;
    sel_w = 0.0f;
    if (lane < TOPK) {
        const float w_raw = expf(my_sel_v - vmax);
        float wsum        = w_raw;
        wsum += __shfl_xor_sync(0xffu, wsum, 4);
        wsum += __shfl_xor_sync(0xffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffu, wsum, 1);
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
        sel_w             = w_raw * inv_w;
    }
}

__global__ __launch_bounds__(32) void moe_route_decode_kernel(const float* __restrict__ logits,
                                                              std::int32_t ld, std::int32_t M,
                                                              std::int32_t* __restrict__ idx,
                                                              float* __restrict__ wts) {
    // moe_up_decode waits on pdl_wait() before touching idx, so triggering early lets its CTAs
    // schedule onto SMs while router_gemv completes and top-8/softmax runs.
    // Softmax is strictly monotone and top-8 weights are renormalized, so selecting top-8 on raw
    // logits first cancels the full-256 denominator and cuts 256 expf calls down to 8 in parallel.
    pdl_trigger();
    const int t    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    pdl_wait();
    if (t >= M) return;
    const float* row = pdl_coherent(logits) + static_cast<std::int64_t>(t) * ld;
    int sel_e   = 0;
    float sel_w = 0.0f;
    route_token_top8(row, lane, sel_e, sel_w);
    if (lane < TOPK) {
        idx[t * TOPK + lane] = sel_e;
        wts[t * TOPK + lane] = sel_w;
    }
}

// Single-CTA (256 threads = 8 warps) router: computes top-8 + softmax weights for all M tokens in
// parallel, then performs O(1) parallel SMEM atomicOr + warp-ballot prefix compaction into sorted
// (uexp, umask, nuniq) ONCE for both moe_up and moe_down (zero 40-iteration serial loop!).
__global__ __launch_bounds__(E) void moe_route_compact_decode_kernel(
    const float* __restrict__ logits, std::int32_t ld, std::int32_t M,
    std::int32_t* __restrict__ idx, float* __restrict__ wts,
    std::int32_t* __restrict__ uexp, std::uint64_t* __restrict__ umask,
    std::int32_t* __restrict__ nuniq) {
    __shared__ unsigned long long s_mask[E];
    __shared__ int s_wcnt[E / 32];
    pdl_trigger();
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    s_mask[tid]    = 0ull;
    __syncthreads();
    pdl_wait();
    if (warp < M) {
        const float* row = pdl_coherent(logits) + static_cast<std::int64_t>(warp) * ld;
        int sel_e        = 0;
        float sel_w      = 0.0f;
        route_token_top8(row, lane, sel_e, sel_w);
        if (lane < TOPK) {
            const int slot          = warp * TOPK + lane;
            pdl_coherent(idx)[slot] = sel_e;
            pdl_coherent(wts)[slot] = sel_w;
            atomicOr(&s_mask[sel_e], 1ull << slot);
        }
    }
    __syncthreads();
    const unsigned long long m = s_mask[tid];
    const bool active          = (m != 0ull);
    const std::uint32_t wm     = __ballot_sync(0xffffffffu, active);
    if (lane == 0) s_wcnt[warp] = __popc(wm);
    __syncthreads();
    int wbase = 0;
    int total = 0;
#pragma unroll
    for (int w = 0; w < E / 32; ++w) {
        const int c = s_wcnt[w];
        if (w < warp) wbase += c;
        total += c;
    }
    if (active) {
        const int pos = wbase + __popc(wm & ((1u << lane) - 1u));
        pdl_coherent(uexp)[pos]  = tid;
        pdl_coherent(umask)[pos] = static_cast<std::uint64_t>(m);
    }
    if (tid == 0) *pdl_coherent(nuniq) = total;
}

// Fused BF16 Tensor Core router [257, 2048] + top-8 softmax routing for M in 1..8.
// Grid: (17 row tiles of 16, 4 K-slices of 512) = 68 CTAs x 4 warps (128 threads).
constexpr int kRouterRows    = dims::kRouterStride;       // 257
constexpr int kRouterTiles   = (kRouterRows + 15) / 16;   // 17
constexpr int kRouterKSlices = 4;
constexpr int kRouterWarps   = 4;

__global__ __launch_bounds__(kRouterWarps * 32, 4) void moe_router_and_route_decode_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int M,
    float* __restrict__ partials, std::uint32_t* __restrict__ done_counter,
    float* __restrict__ router_logits, std::int32_t* __restrict__ idx, float* __restrict__ wts) {
    __shared__ float red[kRouterWarps][32][4];
    __shared__ int s_last;

    const int tile   = static_cast<int>(blockIdx.x);
    const int slice  = static_cast<int>(blockIdx.y);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int g      = lane >> 2;  // 0..7
    const int t      = lane & 3;   // 0..3

    const int row0   = tile * 16 + g;
    const int row1   = row0 + 8;
    const int k_base = slice * 512 + warp * 128;

    pdl_wait();
    pdl_trigger();
    const __nv_bfloat16* xp = pdl_coherent(x);

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* w0p = (row0 < kRouterRows) ? (w + static_cast<std::size_t>(row0) * H + k_base) : nullptr;
    const __nv_bfloat16* w1p = (row1 < kRouterRows) ? (w + static_cast<std::size_t>(row1) * H + k_base) : nullptr;
    const __nv_bfloat16* xgp = (g < M) ? (xp + static_cast<std::size_t>(g) * H + k_base) : nullptr;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int off = it * 32 + t * 8;
        uint4 w0 = w0p ? *reinterpret_cast<const uint4*>(w0p + off) : make_uint4(0, 0, 0, 0);
        uint4 w1 = w1p ? *reinterpret_cast<const uint4*>(w1p + off) : make_uint4(0, 0, 0, 0);
        uint4 xv = xgp ? *reinterpret_cast<const uint4*>(xgp + off) : make_uint4(0, 0, 0, 0);
        mma_bf16(d, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_bf16(d, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }

#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();

    if (warp == 0) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ww = 0; ww < kRouterWarps; ++ww) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
        }
        const int n0 = 2 * t;
        const int n1 = 2 * t + 1;
        float* pslice = partials + static_cast<std::size_t>(slice) * MAXM * kRouterRows;
        if (row0 < kRouterRows) {
            if (n0 < M) pslice[n0 * kRouterRows + row0] = s[0];
            if (n1 < M) pslice[n1 * kRouterRows + row0] = s[1];
        }
        if (row1 < kRouterRows) {
            if (n0 < M) pslice[n0 * kRouterRows + row1] = s[2];
            if (n1 < M) pslice[n1 * kRouterRows + row1] = s[3];
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const std::uint32_t prev = atomicAdd(done_counter, 1u);
        s_last = (prev + 1u == static_cast<std::uint32_t>(kRouterTiles * kRouterKSlices)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    const int total = M * kRouterRows;
    for (int i = static_cast<int>(threadIdx.x); i < total; i += kRouterWarps * 32) {
        const float v = partials[0 * MAXM * kRouterRows + i] +
                        partials[1 * MAXM * kRouterRows + i] +
                        partials[2 * MAXM * kRouterRows + i] +
                        partials[3 * MAXM * kRouterRows + i];
        router_logits[i] = v;
    }
    __syncthreads();
    for (int tok = warp; tok < M; tok += kRouterWarps) {
        int sel_e   = 0;
        float sel_w = 0.0f;
        route_token_top8(router_logits + static_cast<std::size_t>(tok) * kRouterRows, lane, sel_e,
                         sel_w);
        if (lane < TOPK) {
            idx[tok * TOPK + lane] = sel_e;
            wts[tok * TOPK + lane] = sel_w;
        }
    }
    if (threadIdx.x == 0) *done_counter = 0u;
}

// --------------------------------------------------------------------------------------- moe_up

__global__ void __launch_bounds__(UP_WARPS * 32, UP_WARPS == 4 ? 4 : (UP_WARPS == 8 ? 4 : 2))
moe_up_decode_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ idx,
                     const std::uint8_t* __restrict__ w, const std::uint8_t* __restrict__ ws,
                     const float* __restrict__ gate_factor, const float* __restrict__ up_factor,
                     int M, __nv_bfloat16* __restrict__ out) {
    constexpr int K = H, R = 2 * I;
    constexpr int CB = K / 2, SB = K / 16;
    __shared__ float red[UP_WARPS][32][4];
    __shared__ std::uint64_t s_mask;
    __shared__ int s_expert;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x, slot = blockIdx.y;
    const int nslots = M * TOPK;
    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? ld_dep(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? ld_dep(idx + lane + 32) : -1;
    const int e = ld_dep(idx + slot);
    const std::uint64_t mask = slot_mask(e, lo, hi);
    if (__ffsll(static_cast<long long>(mask)) - 1 != slot) return;
    if (threadIdx.x == 0) {
        s_mask = mask;
        s_expert = e;
    }

    const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
    const bool on = g < M && ((mask >> (8 * g)) & 0xffu);
    const __nv_bfloat16* xrow = on ? x + static_cast<std::size_t>(g) * K : nullptr;
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    const std::uint8_t* wrow = w + row * CB;
    const std::uint8_t* wsrow = ws + row * SB;

    Frag nxt;
    load_w<K>(nxt, wrow, wsrow, 4 * warp + t, wpol);
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int it = 0; it < UP_ITERS; ++it) {
        const Frag cur = nxt;
        const int cc = 4 * (warp + it * UP_WARPS) + t;
        if (it + 1 < UP_ITERS) {
            const int cn = 4 * (warp + (it + 1) * UP_WARPS) + t;
            load_w<K>(nxt, wrow, wsrow, cn, wpol);
        }
        mma_frag(cur, xrow, cc, d);
    }

#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        const int exp_id = s_expert;
        const std::uint64_t smask = s_mask;
        const float factor = (g & 1) ? up_factor[exp_id] : gate_factor[exp_id];
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ww = 0; ww < UP_WARPS; ++ww)
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] *= factor;
        const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
        const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
        const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
        const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
        if ((g & 1) == 0) {
            const int p0 = tile * (TILE / 2) + (g >> 1);
            const int p1 = p0 + 4;
            const int n0 = 2 * t;
            const int n1 = 2 * t + 1;
            std::uint32_t km0 = n0 < M ? std::uint32_t(smask >> (8 * n0)) & 0xffu : 0u;
            if (km0) {
                const __nv_bfloat16 a0 = __float2bfloat16_rn((s[0] / (1.f + expf(-s[0]))) * u0);
                const __nv_bfloat16 a2 = __float2bfloat16_rn((s[2] / (1.f + expf(-s[2]))) * u2);
                while (km0) {
                    const int k = __ffs(km0) - 1;
                    km0 &= km0 - 1;
                    const std::size_t base = (static_cast<std::size_t>(n0) * TOPK + k) * I;
                    out[base + p0] = a0;
                    out[base + p1] = a2;
                }
            }
            std::uint32_t km1 = n1 < M ? std::uint32_t(smask >> (8 * n1)) & 0xffu : 0u;
            if (km1) {
                const __nv_bfloat16 a1 = __float2bfloat16_rn((s[1] / (1.f + expf(-s[1]))) * u1);
                const __nv_bfloat16 a3 = __float2bfloat16_rn((s[3] / (1.f + expf(-s[3]))) * u3);
                while (km1) {
                    const int k = __ffs(km1) - 1;
                    km1 &= km1 - 1;
                    const std::size_t base = (static_cast<std::size_t>(n1) * TOPK + k) * I;
                    out[base + p0] = a1;
                    out[base + p1] = a3;
                }
            }
        }
    }
}

// Pre-compacted moe_up: instant 1-load exit for unused slots (blockIdx.y >= *nuniq) and zero
// 64-int scan + ballot per CTA.
__global__ void __launch_bounds__(UP_WARPS * 32, UP_WARPS == 4 ? 6 : (UP_WARPS == 8 ? 4 : 2))
moe_up_compact_decode_kernel(const __nv_bfloat16* __restrict__ x,
                             const int* __restrict__ uexp,
                             const std::uint64_t* __restrict__ umask,
                             const int* __restrict__ nuniq,
                             const std::uint8_t* __restrict__ w,
                             const std::uint8_t* __restrict__ ws,
                             const float* __restrict__ gate_factor,
                             const float* __restrict__ up_factor,
                             int M, __nv_bfloat16* __restrict__ out) {
    constexpr int K = H, R = 2 * I;
    constexpr int CB = K / 2, SB = K / 16;
    __shared__ float red[UP_WARPS][32][4];

    const int tile = static_cast<int>(blockIdx.x);
    const int u    = static_cast<int>(blockIdx.y);
    pdl_wait();
    pdl_trigger();
    const int U = ld_dep(nuniq);
    if (u >= U) return;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int e    = ld_dep(uexp + u);
    const std::uint64_t mask = ld_dep_u64(umask + u);

    const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
    const bool on         = g < M && ((mask >> (8 * g)) & 0xffu);
    const __nv_bfloat16* xrow = on ? x + static_cast<std::size_t>(g) * K : nullptr;
    const std::uint64_t wpol  = l2::policy<WEIGHT_L2>();
    const std::uint8_t* wrow  = w + row * CB;
    const std::uint8_t* wsrow = ws + row * SB;

    Frag nxt;
    load_w<K>(nxt, wrow, wsrow, 4 * warp + t, wpol);
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int it = 0; it < UP_ITERS; ++it) {
        const Frag cur = nxt;
        const int cc   = 4 * (warp + it * UP_WARPS) + t;
        if (it + 1 < UP_ITERS) {
            const int cn = 4 * (warp + (it + 1) * UP_WARPS) + t;
            load_w<K>(nxt, wrow, wsrow, cn, wpol);
        }
        mma_frag(cur, xrow, cc, d);
    }

#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        const float factor = (g & 1) ? up_factor[e] : gate_factor[e];
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ww = 0; ww < UP_WARPS; ++ww)
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] *= factor;
        const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
        const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
        const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
        const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
        if ((g & 1) == 0) {
            const int p0 = tile * (TILE / 2) + (g >> 1);
            const int p1 = p0 + 4;
            const int n0 = 2 * t;
            const int n1 = 2 * t + 1;
            std::uint32_t km0 = n0 < M ? std::uint32_t(mask >> (8 * n0)) & 0xffu : 0u;
            if (km0) {
                const __nv_bfloat16 a0 = __float2bfloat16_rn((s[0] / (1.f + expf(-s[0]))) * u0);
                const __nv_bfloat16 a2 = __float2bfloat16_rn((s[2] / (1.f + expf(-s[2]))) * u2);
                while (km0) {
                    const int k = __ffs(km0) - 1;
                    km0 &= km0 - 1;
                    const std::size_t base = (static_cast<std::size_t>(n0) * TOPK + k) * I;
                    out[base + p0] = a0;
                    out[base + p1] = a2;
                }
            }
            std::uint32_t km1 = n1 < M ? std::uint32_t(mask >> (8 * n1)) & 0xffu : 0u;
            if (km1) {
                const __nv_bfloat16 a1 = __float2bfloat16_rn((s[1] / (1.f + expf(-s[1]))) * u1);
                const __nv_bfloat16 a3 = __float2bfloat16_rn((s[3] / (1.f + expf(-s[3]))) * u3);
                while (km1) {
                    const int k = __ffs(km1) - 1;
                    km1 &= km1 - 1;
                    const std::size_t base = (static_cast<std::size_t>(n1) * TOPK + k) * I;
                    out[base + p0] = a1;
                    out[base + p1] = a3;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------- moe_down

__device__ __forceinline__ float pdl_load_settled_f32(const float* p) {
    float v;
    asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

template <int MaxM, int DownPar = DOWN_PAR, bool PartialBf16 = false>
__global__ void __launch_bounds__(DOWN_GROUPS * DownPar * 32, (I == 256) ? 2 : 1)
moe_down_combine_decode_kernel(const __nv_bfloat16* __restrict__ act, const int* __restrict__ idx,
                               const float* __restrict__ wts, const std::uint8_t* __restrict__ w,
                               const std::uint8_t* __restrict__ ws,
                               const float* __restrict__ wfactor, int M,
                               const float* __restrict__ y_shared, const float* __restrict__ inj,
                               void* __restrict__ X_raw) {
    constexpr int K = I, R = H;
    constexpr int CB = K / 2, SB = K / 16;
    constexpr int kDownWarps = DOWN_GROUPS * DownPar;
    constexpr int kPartStages = 2;
    constexpr int kYbufStride = TILE + 2;  // 18 floats -> 8*18=144=16 mod 32 -> zero bank conflicts on epilogue reads
    // [4][32] layout makes every warp's part write and 4-way warp-parallel reduction 100% bank-conflict-free.
    __shared__ float part[kPartStages][kDownWarps][4][32];
    __shared__ float ybuf[MaxM][TOPK][kYbufStride];
    __shared__ int uexp[TOPK * MaxM];
    __shared__ unsigned long long umask[TOPK * MaxM];
    __shared__ float swts[TOPK * MaxM];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = M * TOPK;

    if (warp == 0) {
        // idx and wts are read ahead of pdl_wait() so W2 weights prefetch over moe_up; gpu-scope
        // loads bypass stale L1 lines from the previous layer (see pdl.cuh).
        const int lo = lane < nslots ? pdl_load_settled(idx + lane) : -1;
        const int hi = (MaxM > 4 && lane + 32 < nslots) ? pdl_load_settled(idx + lane + 32) : -1;
        if (lane < nslots) swts[lane] = pdl_load_settled_f32(wts + lane);
        if (MaxM > 4 && lane + 32 < nslots) swts[lane + 32] = pdl_load_settled_f32(wts + lane + 32);
        std::uint64_t remaining = nslots == 64 ? ~0ull : ((1ull << nslots) - 1);
        int u = 0;
        for (; remaining; ++u) {
            const int s = __ffsll(static_cast<long long>(remaining)) - 1;
            const int e = __shfl_sync(0xffffffffu, s < 32 ? lo : hi, s & 31);
            const std::uint64_t mask = slot_mask(e, lo, hi);
            remaining &= ~mask;
            if (lane == 0) uexp[u] = e, umask[u] = mask;
        }
        if (lane == 0) nuniq = u;
    }
    __syncthreads();

    const int U = nuniq;
    const int p = warp / DOWN_GROUPS;
    const int j_warp = warp & (DOWN_GROUPS - 1);
    const int c = 4 * j_warp + t;
    auto xrow = [&](int u) -> const __nv_bfloat16* {
        const std::uint32_t kmask = g < M ? std::uint32_t(umask[u] >> (8 * g)) & 0xffu : 0u;
        return kmask ? act + (static_cast<std::size_t>(g) * TOPK + (__ffs(kmask) - 1)) * K : nullptr;
    };
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    auto load = [&](int u, FragX& f) {
        const int e = uexp[u];
        const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
        load_w_x<K>(f, w + row * CB, ws + row * SB, c, wpol);
    };

    FragX nxt;
    if (p < U) load(p, nxt);
    pdl_wait();
    // Next layer's gr_norm_down only reads immutable weights before its own pdl_wait(); triggering
    // here overlaps its 2.5 MB weight prefetch with our entire W2 reduction loop.
    pdl_trigger();
    if (p < U) load_x(nxt, xrow(p), c);

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DownPar) {
        const int st = kPartStages > 1 ? stage : 0;
        const FragX cur = nxt;
        const int u = base + p;
        if (u + DownPar < U) load(u + DownPar, nxt), load_x(nxt, xrow(u + DownPar), c);
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < U) mma_frag_x(cur, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[st][warp][v][lane] = d[v];
        __syncthreads();
        // All kDownWarps participate equally: warp (p * 4 + j_warp) reduces component j_warp
        // (n = 2*t + (j_warp & 1), ch = g + ((j_warp >> 1) << 3)) for expert u = base + p.
        if (u < U) {
#pragma unroll
            for (int v = j_warp; v < 4; v += DOWN_GROUPS) {
                float sum = 0.f;
#pragma unroll
                for (int grp = 0; grp < DOWN_GROUPS; ++grp) {
                    sum += part[st][p * DOWN_GROUPS + grp][v][lane];
                }
                sum *= wfactor[uexp[u]];
                const int n = 2 * t + (v & 1);
                const int ch = g + ((v >> 1) << 3);
                if (n < MaxM) {
                    std::uint32_t km = std::uint32_t(umask[u] >> (8 * n)) & 0xffu;
                    while (km) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1;
                        ybuf[n][k][ch] = sum;
                    }
                }
            }
        }
        stage ^= 1;
    }
    __syncthreads();

    if (threadIdx.x < TILE * M) {
        const int r = threadIdx.x & (TILE - 1);
        const int n = threadIdx.x / TILE;
        const int ch = tile * TILE + r;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            acc = fmaf(swts[n * TOPK + k], ybuf[n][k][r], acc);
        }
        if (y_shared != nullptr) {
            acc += ld_dep(y_shared + static_cast<std::size_t>(n) * H + ch);
        }
        if constexpr (PartialBf16) {
            auto* Xb = static_cast<__nv_bfloat16*>(X_raw);
            pdl_coherent(Xb)[static_cast<std::size_t>(n) * H + ch] = __float2bfloat16_rn(acc);
        } else {
            auto* X = static_cast<float*>(X_raw);
            if (inj == nullptr) {
                pdl_coherent(X)[static_cast<std::size_t>(n) * H + ch] = acc;
            } else {
                const float* injp = inj + static_cast<std::size_t>(n) * 4;
                const float i0 = ld_dep(injp + 0);
                const float i1 = ld_dep(injp + 1);
                const float i2 = ld_dep(injp + 2);
                const float i3 = ld_dep(injp + 3);
                float* xbase = pdl_coherent(X) + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
                xbase[0 * H] = fmaf(i0, acc, xbase[0 * H]);
                xbase[1 * H] = fmaf(i1, acc, xbase[1 * H]);
                xbase[2 * H] = fmaf(i2, acc, xbase[2 * H]);
                xbase[3 * H] = fmaf(i3, acc, xbase[3 * H]);
            }
        }
    }
}

// Deterministic Split-U TP2 BF16-partial moe_down kernel:
//   - grid = (H / TILE = 128, SplitU) -> 256..512 CTAs across 82 SMs (eliminates 128-CTA 1.56-wave
//     SM imbalance and raises concurrent DRAM requests per SM 4x).
//   - Reads pre-compacted (uexp, umask, nuniq) from moe_route_compact_decode_kernel (zero per-CTA
//     slot_mask compaction loop).
//   - Accumulates directly into race-free acc_s[DownPar][MaxM][TILE + 2] (no 9 KB ybuf!).
//   - Last CTA per tile sums SplitU partials in deterministic fixed order su = 0..SplitU-1, adds
//     y_shared, writes BF16 X_partial, and resets down_done[tile] = 0.
template <int MaxM, int DownPar, int SplitU>
__global__ void __launch_bounds__(DOWN_GROUPS * DownPar * 32, 4)
moe_down_combine_decode_split_kernel(const __nv_bfloat16* __restrict__ act,
                                     const int* __restrict__ uexp_g,
                                     const std::uint64_t* __restrict__ umask_g,
                                     const int* __restrict__ nuniq_g,
                                     const float* __restrict__ wts_g,
                                     const std::uint8_t* __restrict__ w,
                                     const std::uint8_t* __restrict__ ws,
                                     const float* __restrict__ wfactor,
                                     int M,
                                     const float* __restrict__ y_shared,
                                     float* __restrict__ down_partials,
                                     std::uint32_t* __restrict__ down_done,
                                     __nv_bfloat16* __restrict__ X_partial) {
    constexpr int K = I, R = H;
    constexpr int CB = K / 2, SB = K / 16;
    constexpr int kDownWarps  = DOWN_GROUPS * DownPar;
    constexpr int kThreads    = kDownWarps * 32;
    constexpr int kPartStages = 2;
    constexpr int kAccStride  = TILE + 2;
    __shared__ float part[kPartStages][kDownWarps][4][32];
    __shared__ float acc_s[DownPar][MaxM][kAccStride];
    __shared__ int uexp[TOPK * MaxM];
    __shared__ std::uint64_t umask[TOPK * MaxM];
    __shared__ float swts[TOPK * MaxM];
    __shared__ int s_U;
    __shared__ int s_last;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    const int su   = static_cast<int>(blockIdx.y);
    const int nslots = M * TOPK;

    if (tid == 0) s_U = pdl_load_settled(nuniq_g);
    if (tid < nslots) swts[tid] = pdl_load_settled_f32(wts_g + tid);
    for (int i = tid; i < DownPar * MaxM * kAccStride; i += kThreads) {
        (&acc_s[0][0][0])[i] = 0.0f;
    }
    __syncthreads();
    const int U = s_U;
    if (tid < U) {
        uexp[tid]  = pdl_load_settled(uexp_g + tid);
        umask[tid] = ld_dep_u64(umask_g + tid);
    }
    __syncthreads();

    const int u0 = (su * U) / SplitU;
    const int u1 = ((su + 1) * U) / SplitU;

    const int p      = warp / DOWN_GROUPS;
    const int j_warp = warp & (DOWN_GROUPS - 1);
    const int c      = 4 * j_warp + t;
    auto xrow = [&](int u) -> const __nv_bfloat16* {
        const std::uint32_t km = g < M ? std::uint32_t(umask[u] >> (8 * g)) & 0xffu : 0u;
        return km ? act + (static_cast<std::size_t>(g) * TOPK + (__ffs(km) - 1)) * K : nullptr;
    };
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    auto load = [&](int u, FragX& f) {
        const std::size_t row = static_cast<std::size_t>(uexp[u]) * R + tile * TILE + g;
        load_w_x<K>(f, w + row * CB, ws + row * SB, c, wpol);
    };

    FragX nxt;
    if (u0 + p < u1) load(u0 + p, nxt);
    pdl_wait();
    pdl_trigger();
    if (u0 + p < u1) load_x(nxt, xrow(u0 + p), c);

    int stage = 0;
#pragma unroll 1
    for (int base = u0; base < u1; base += DownPar) {
        const int st    = stage;
        const FragX cur = nxt;
        const int u     = base + p;
        if (u + DownPar < u1) load(u + DownPar, nxt), load_x(nxt, xrow(u + DownPar), c);
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < u1) mma_frag_x(cur, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[st][warp][v][lane] = d[v];
        __syncthreads();
        if (u < u1) {
            const float wf           = wfactor[uexp[u]];
            const std::uint64_t mask = umask[u];
#pragma unroll
            for (int v = j_warp; v < 4; v += DOWN_GROUPS) {
                float sum = 0.f;
#pragma unroll
                for (int grp = 0; grp < DOWN_GROUPS; ++grp) {
                    sum += part[st][p * DOWN_GROUPS + grp][v][lane];
                }
                sum *= wf;
                const int n  = 2 * t + (v & 1);
                const int ch = g + ((v >> 1) << 3);
                if (n < MaxM) {
                    std::uint32_t km = std::uint32_t(mask >> (8 * n)) & 0xffu;
                    if (km) {
                        float wsum = 0.f;
                        while (km) {
                            const int k = __ffs(km) - 1;
                            km &= km - 1;
                            wsum += swts[n * TOPK + k];
                        }
                        acc_s[p][n][ch] = fmaf(wsum, sum, acc_s[p][n][ch]);
                    }
                }
            }
        }
        stage ^= 1;
    }
    __syncthreads();

    if constexpr (SplitU == 1) {
        if (tid < TILE * M) {
            const int r  = tid & (TILE - 1);
            const int n  = tid / TILE;
            const int ch = tile * TILE + r;
            float acc    = 0.f;
#pragma unroll
            for (int pp = 0; pp < DownPar; ++pp) acc += acc_s[pp][n][r];
            if (y_shared != nullptr) {
                acc += ld_dep(y_shared + static_cast<std::size_t>(n) * H + ch);
            }
            pdl_coherent(X_partial)[static_cast<std::size_t>(n) * H + ch] = __float2bfloat16_rn(acc);
        }
    } else {
        float* my_part = down_partials + (static_cast<std::size_t>(tile) * SplitU + su) * (MAXM * TILE);
        if (tid < TILE * M) {
            const int r = tid & (TILE - 1);
            const int n = tid / TILE;
            float acc   = 0.f;
#pragma unroll
            for (int pp = 0; pp < DownPar; ++pp) acc += acc_s[pp][n][r];
            my_part[n * TILE + r] = acc;
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const std::uint32_t prev = atomicAdd(down_done + tile, 1u);
            s_last                   = (prev + 1u == static_cast<std::uint32_t>(SplitU)) ? 1 : 0;
        }
        __syncthreads();
        if (!s_last) return;

        if (tid < TILE * M) {
            const int r  = tid & (TILE - 1);
            const int n  = tid / TILE;
            const int ch = tile * TILE + r;
            float acc    = 0.f;
            const float* tile_parts = down_partials + static_cast<std::size_t>(tile) * SplitU * (MAXM * TILE);
#pragma unroll
            for (int s_i = 0; s_i < SplitU; ++s_i) {
                acc += tile_parts[s_i * (MAXM * TILE) + n * TILE + r];
            }
            if (y_shared != nullptr) {
                acc += ld_dep(y_shared + static_cast<std::size_t>(n) * H + ch);
            }
            pdl_coherent(X_partial)[static_cast<std::size_t>(n) * H + ch] = __float2bfloat16_rn(acc);
        }
        if (tid == 0) down_done[tile] = 0u;
    }
}

// ------------------------------------------------------------------------------ expert-grouped
// Batched verify steps of 9..64 rows. The decode kernels above run such a step as 8-row chunks,
// each reading the weights of every expert its rows use, so an expert shared by rows of several
// chunks is read once per chunk. Here one router CTA turns the T x 8 routing slots into work
// items of up to 8 slots of one expert (sorted by expert, then slot), and moe_up / moe_down read
// each used expert's weights once per item. Every slot gets exactly the decode kernels'
// arithmetic: the same weight tiles, K order and cross-warp sums, with its activation row in one
// MMA column (columns never mix), so each row's result is bitwise the decode kernels' result.

constexpr int GMAX_T         = kMoeGroupedMaxTokens;  // 64
constexpr int GMAX_SLOTS     = GMAX_T * TOPK;         // 512
constexpr int GROUTE_THREADS = GMAX_SLOTS;            // one thread per routing slot
constexpr int GROUTE_WARPS   = GROUTE_THREADS / 32;
static_assert(GMAX_SLOTS == 512 && E == 256);

// Work item: expert | first pair << 8 | pair count (1..8) << 20.
__device__ __forceinline__ int item_expert(int it) { return it & 0xff; }
__device__ __forceinline__ int item_begin(int it) { return (it >> 8) & 0xfff; }
__device__ __forceinline__ int item_count(int it) { return it >> 20; }

__global__ __launch_bounds__(GROUTE_THREADS) void moe_route_grouped_kernel(
    const float* __restrict__ logits, std::int32_t ld, std::int32_t T, std::int32_t* __restrict__ idx,
    float* __restrict__ wts, std::int32_t* __restrict__ pairs, std::int32_t* __restrict__ items,
    std::int32_t* __restrict__ n_items) {
    __shared__ int s_e[GMAX_SLOTS];
    __shared__ int s_hist[GROUTE_WARPS][E];  // slots of expert e in warp w -> in warps < w
    __shared__ int s_first[E];               // first pair of expert e
    __shared__ int s_scan[2][E / 32];
    pdl_trigger();
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < GROUTE_WARPS * E; i += GROUTE_THREADS) (&s_hist[0][0])[i] = 0;
    pdl_wait();
    const float* base = pdl_coherent(logits);
    for (int t = warp; t < T; t += GROUTE_WARPS) {
        int sel_e   = 0;
        float sel_w = 0.0f;
        route_token_top8(base + static_cast<std::int64_t>(t) * ld, lane, sel_e, sel_w);
        if (lane < TOPK) {
            idx[t * TOPK + lane] = sel_e;
            wts[t * TOPK + lane] = sel_w;
            s_e[t * TOPK + lane] = sel_e;
        }
    }
    __syncthreads();

    // Rank of each slot among its expert's slots in slot order: within the warp from the match
    // mask, across warps from the earlier warps' counts.
    const int nslots    = T * TOPK;
    const int e         = tid < nslots ? s_e[tid] : -1 - tid;
    const unsigned same = __match_any_sync(0xffffffffu, e);
    const int rank_w    = __popc(same & ((1u << lane) - 1u));
    if (tid < nslots && rank_w == 0) s_hist[warp][e] = __popc(same);
    __syncthreads();

    int count = 0, n_it = 0;
    if (tid < E) {
#pragma unroll
        for (int w = 0; w < GROUTE_WARPS; ++w) {
            const int h    = s_hist[w][tid];
            s_hist[w][tid] = count;
            count += h;
        }
        n_it = (count + 7) >> 3;
    }
    int inc_c = count, inc_i = n_it;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int c = __shfl_up_sync(0xffffffffu, inc_c, o);
        const int i = __shfl_up_sync(0xffffffffu, inc_i, o);
        if (lane >= o) inc_c += c, inc_i += i;
    }
    if (tid < E && lane == 31) s_scan[0][warp] = inc_c, s_scan[1][warp] = inc_i;
    __syncthreads();
    if (tid < E) {
        int first = inc_c - count, it0 = inc_i - n_it;
        for (int w = 0; w < warp; ++w) first += s_scan[0][w], it0 += s_scan[1][w];
        s_first[tid] = first;
        for (int j = 0; j < n_it; ++j)
            items[it0 + j] = tid | ((first + 8 * j) << 8) | (min(8, count - 8 * j) << 20);
        if (tid == E - 1) *n_items = it0 + n_it;
    }
    __syncthreads();
    if (tid < nslots) pairs[s_first[e] + s_hist[warp][e] + rank_w] = tid;
}

// One CTA per (16-row tile of w13, work item): moe_up_decode_kernel's loop and epilogue with the
// item's slots as MMA columns.
__global__ void __launch_bounds__(UP_WARPS * 32, UP_WARPS == 4 ? 8 : (UP_WARPS == 8 ? 4 : 2))
moe_up_grouped_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ pairs,
                      const int* __restrict__ items, const int* __restrict__ n_items,
                      const std::uint8_t* __restrict__ w, const std::uint8_t* __restrict__ ws,
                      const float* __restrict__ gate_factor, const float* __restrict__ up_factor,
                      __nv_bfloat16* __restrict__ out) {
    constexpr int K = H, R = 2 * I;
    constexpr int CB = K / 2, SB = K / 16;
    __shared__ float red[UP_WARPS][32][4];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x, it = blockIdx.y;
    pdl_wait();
    // The down kernel reads the work list before its own pdl_wait(): trigger only after the
    // router (our predecessor) completed.
    pdl_trigger();
    if (it >= ld_dep(n_items)) return;
    const int item  = ld_dep(items + it);
    const int e     = item_expert(item);
    const int count = item_count(item);
    const int slot  = g < count ? ld_dep(pairs + item_begin(item) + g) : -1;

    const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
    const __nv_bfloat16* xrow = slot >= 0 ? x + static_cast<std::size_t>(slot >> 3) * K : nullptr;
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    const std::uint8_t* wrow = w + row * CB;
    const std::uint8_t* wsrow = ws + row * SB;

    Frag nxt;
    load_w<K>(nxt, wrow, wsrow, 4 * warp + t, wpol);
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < UP_ITERS; ++i) {
        const Frag cur = nxt;
        const int cc = 4 * (warp + i * UP_WARPS) + t;
        if (i + 1 < UP_ITERS) {
            const int cn = 4 * (warp + (i + 1) * UP_WARPS) + t;
            load_w<K>(nxt, wrow, wsrow, cn, wpol);
        }
        mma_frag(cur, xrow, cc, d);
    }

#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        const float factor = (g & 1) ? up_factor[e] : gate_factor[e];
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ww = 0; ww < UP_WARPS; ++ww)
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] *= factor;
        const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
        const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
        const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
        const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
        // Columns 2t and 2t + 1 belong to the slots held by lanes 8t and 8t + 4.
        const int slot0 = __shfl_sync(0xffffffffu, slot, 8 * t);
        const int slot1 = __shfl_sync(0xffffffffu, slot, 8 * t + 4);
        if ((g & 1) == 0) {
            const int p0 = tile * (TILE / 2) + (g >> 1);
            const int p1 = p0 + 4;
            if (slot0 >= 0) {
                const std::size_t base = static_cast<std::size_t>(slot0) * I;
                out[base + p0] = __float2bfloat16_rn((s[0] / (1.f + expf(-s[0]))) * u0);
                out[base + p1] = __float2bfloat16_rn((s[2] / (1.f + expf(-s[2]))) * u2);
            }
            if (slot1 >= 0) {
                const std::size_t base = static_cast<std::size_t>(slot1) * I;
                out[base + p0] = __float2bfloat16_rn((s[1] / (1.f + expf(-s[1]))) * u1);
                out[base + p1] = __float2bfloat16_rn((s[3] / (1.f + expf(-s[3]))) * u3);
            }
        }
    }
}

// One CTA per 16 output channels, DownPar work items in flight (moe_down_combine_decode_kernel's
// loop), then the same per-row combine over all T rows. ybuf (T x 8 slots x 16 channels) is
// dynamic shared memory.
template <int DownPar, bool PartialBf16 = false>
__global__ void __launch_bounds__(DOWN_GROUPS * DownPar * 32, (I == 256) ? 2 : 1)
moe_down_grouped_kernel(const __nv_bfloat16* __restrict__ act, const float* __restrict__ wts,
                        const int* __restrict__ pairs, const int* __restrict__ items,
                        const int* __restrict__ n_items_ptr, const std::uint8_t* __restrict__ w,
                        const std::uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                        int T, const float* __restrict__ y_shared, const float* __restrict__ inj,
                        void* __restrict__ X_raw) {
    constexpr int K = I, R = H;
    constexpr int CB = K / 2, SB = K / 16;
    constexpr int kDownWarps  = DOWN_GROUPS * DownPar;
    constexpr int kThreads    = kDownWarps * 32;
    constexpr int kPartStages = 2;
    constexpr int kYbufStride = TILE + 2;
    __shared__ float part[kPartStages][kDownWarps][4][32];
    __shared__ float swts[GMAX_SLOTS];
    __shared__ int sitems[GMAX_SLOTS];
    __shared__ int spairs[GMAX_SLOTS];
    __shared__ int s_nitems;
    extern __shared__ float ybuf[];  // [T * 8][kYbufStride]

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = T * TOPK;

    // The router completed before moe_up triggered: its outputs are settled (see pdl.cuh).
    if (threadIdx.x == 0) s_nitems = pdl_load_settled(n_items_ptr);
    for (int i = threadIdx.x; i < nslots; i += kThreads) {
        swts[i]   = pdl_load_settled_f32(wts + i);
        spairs[i] = pdl_load_settled(pairs + i);
    }
    __syncthreads();
    const int U = s_nitems;
    for (int i = threadIdx.x; i < U; i += kThreads) sitems[i] = pdl_load_settled(items + i);
    __syncthreads();

    const int p = warp / DOWN_GROUPS;
    const int j_warp = warp & (DOWN_GROUPS - 1);
    const int c = 4 * j_warp + t;
    auto xrow = [&](int u) -> const __nv_bfloat16* {
        const int item = sitems[u];
        return g < item_count(item)
                   ? act + static_cast<std::size_t>(spairs[item_begin(item) + g]) * K
                   : nullptr;
    };
    const std::uint64_t wpol = l2::policy<WEIGHT_L2>();
    auto load = [&](int u, FragX& f) {
        const int e = item_expert(sitems[u]);
        const std::size_t row = static_cast<std::size_t>(e) * R + tile * TILE + g;
        load_w_x<K>(f, w + row * CB, ws + row * SB, c, wpol);
    };

    FragX nxt;
    if (p < U) load(p, nxt);
    pdl_wait();
    pdl_trigger();
    if (p < U) load_x(nxt, xrow(p), c);

    int stage = 0;
#pragma unroll 1
    for (int base = 0; base < U; base += DownPar) {
        const int st = stage;
        const FragX cur = nxt;
        const int u = base + p;
        if (u + DownPar < U) load(u + DownPar, nxt), load_x(nxt, xrow(u + DownPar), c);
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        if (u < U) mma_frag_x(cur, d);
#pragma unroll
        for (int v = 0; v < 4; ++v) part[st][warp][v][lane] = d[v];
        __syncthreads();
        if (u < U) {
            const int item = sitems[u];
            const float wf = wfactor[item_expert(item)];
            const int ic   = item_count(item);
            const int ib   = item_begin(item);
#pragma unroll
            for (int v = j_warp; v < 4; v += DOWN_GROUPS) {
                float sum = 0.f;
#pragma unroll
                for (int grp = 0; grp < DOWN_GROUPS; ++grp) {
                    sum += part[st][p * DOWN_GROUPS + grp][v][lane];
                }
                sum *= wf;
                const int n = 2 * t + (v & 1);
                const int ch = g + ((v >> 1) << 3);
                if (n < ic) ybuf[spairs[ib + n] * kYbufStride + ch] = sum;
            }
        }
        stage ^= 1;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < TILE * T; i += kThreads) {
        const int r = i & (TILE - 1);
        const int n = i / TILE;
        const int ch = tile * TILE + r;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            acc = fmaf(swts[n * TOPK + k], ybuf[(n * TOPK + k) * kYbufStride + r], acc);
        }
        if (y_shared != nullptr) {
            acc += ld_dep(y_shared + static_cast<std::size_t>(n) * H + ch);
        }
        if constexpr (PartialBf16) {
            auto* Xb = static_cast<__nv_bfloat16*>(X_raw);
            pdl_coherent(Xb)[static_cast<std::size_t>(n) * H + ch] = __float2bfloat16_rn(acc);
        } else {
            auto* X = static_cast<float*>(X_raw);
            if (inj == nullptr) {
                pdl_coherent(X)[static_cast<std::size_t>(n) * H + ch] = acc;
            } else {
                const float* injp = inj + static_cast<std::size_t>(n) * 4;
                const float i0 = ld_dep(injp + 0);
                const float i1 = ld_dep(injp + 1);
                const float i2 = ld_dep(injp + 2);
                const float i3 = ld_dep(injp + 3);
                float* xbase = pdl_coherent(X) + static_cast<std::size_t>(n) * dims::kStreamHidden + ch;
                xbase[0 * H] = fmaf(i0, acc, xbase[0 * H]);
                xbase[1 * H] = fmaf(i1, acc, xbase[1 * H]);
                xbase[2 * H] = fmaf(i2, acc, xbase[2 * H]);
                xbase[3 * H] = fmaf(i3, acc, xbase[3 * H]);
            }
        }
    }
}

constexpr std::size_t grouped_ybuf_bytes(int T) {
    return static_cast<std::size_t>(T) * TOPK * (TILE + 2) * sizeof(float);
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("moe: ") + what);
}

template <typename... Params, typename... Args>
void launch_pdl(void (*kernel)(Params...), dim3 grid, int threads, bool pdl, cudaStream_t stream,
                Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = (pdl && current_device_supports_pdl()) ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...));
}

}  // namespace

constexpr int kMaxDownSplitU = 4;

std::size_t moe_decode_workspace_bytes() {
    std::size_t off = 0;
    off = align_up<256>(off + sizeof(std::int32_t) * MAXM * TOPK);
    off = align_up<256>(off + sizeof(float) * MAXM * TOPK);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * MAXM * TOPK * I);
    off = align_up<256>(off + sizeof(float) * kRouterKSlices * MAXM * kRouterRows);
    off = align_up<256>(off + sizeof(std::uint32_t));
    off = align_up<256>(off + sizeof(std::int32_t) * MAXM * TOPK);
    off = align_up<256>(off + sizeof(std::uint64_t) * MAXM * TOPK);
    off = align_up<256>(off + sizeof(std::int32_t));
    off = align_up<256>(off + sizeof(float) * (H / TILE) * kMaxDownSplitU * MAXM * TILE);
    off = align_up<256>(off + sizeof(std::uint32_t) * (H / TILE));
    return off;
}

MoeDecodeWorkspace make_moe_decode_workspace(void* base) {
    auto* p = static_cast<std::uint8_t*>(base);
    MoeDecodeWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * MAXM * TOPK);
    ws.wts = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * MAXM * TOPK);
    ws.act = reinterpret_cast<__nv_bfloat16*>(p + off);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * MAXM * TOPK * I);
    ws.router_partials = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * kRouterKSlices * MAXM * kRouterRows);
    ws.router_done = reinterpret_cast<std::uint32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::uint32_t));
    ws.uexp = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * MAXM * TOPK);
    ws.umask = reinterpret_cast<std::uint64_t*>(p + off);
    off = align_up<256>(off + sizeof(std::uint64_t) * MAXM * TOPK);
    ws.nuniq = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t));
    ws.down_partials = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * (H / TILE) * kMaxDownSplitU * MAXM * TILE);
    ws.down_done = reinterpret_cast<std::uint32_t*>(p + off);
    return ws;
}

void moe_router_and_route_decode(const __nv_bfloat16* x, const __nv_bfloat16* router_w,
                                 std::int32_t M, float* router_logits,
                                 const MoeDecodeWorkspace& ws, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "moe_router_and_route_decode: M must be in 1..8");
    require(x && router_w && router_logits && ws.idx && ws.wts && ws.router_partials && ws.router_done,
            "moe_router_and_route_decode: null pointer");
    launch_pdl(moe_router_and_route_decode_kernel, dim3(kRouterTiles, kRouterKSlices),
               kRouterWarps * 32, /*pdl=*/true, stream, x, router_w, int(M), ws.router_partials,
               ws.router_done, router_logits, ws.idx, ws.wts);
}

void moe_route_decode(const float* router_logits, std::int32_t router_ld, std::int32_t M,
                      std::int32_t* idx, float* wts, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "moe_route_decode: M must be in 1..8");
    require(router_logits && idx && wts, "moe_route_decode: null pointer");
    require(router_ld >= E, "moe_route_decode: router_ld < 256");
    launch_pdl(moe_route_decode_kernel, dim3(static_cast<unsigned>(M)), 32, /*pdl=*/true, stream,
               router_logits, router_ld, M, idx, wts);
}

void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "moe_up_decode: M must be in 1..8");
    require(x && idx && experts.w13 && experts.w13_scale && experts.w13_gate_factor &&
                experts.w13_up_factor && act,
            "moe_up_decode: null pointer");
    const dim3 grid(2 * I / TILE, M * TOPK);
    launch_pdl(moe_up_decode_kernel, grid, UP_WARPS * 32, pdl, stream, x, idx, experts.w13,
               experts.w13_scale, experts.w13_gate_factor, experts.w13_up_factor, int(M), act);
}

void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                             const float* inj, float* X, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "moe_down_combine_decode: M must be in 1..8");
    require(act && idx && wts && experts.w2 && experts.w2_scale && experts.w2_factor && X,
            "moe_down_combine_decode: null pointer");
    const bool use_par2 = !current_device_supports_cluster();
    auto launch = [&]<int MaxM>() {
        if (use_par2) {
            launch_pdl(moe_down_combine_decode_kernel<MaxM, 2>, dim3(H / TILE), DOWN_GROUPS * 2 * 32,
                       pdl, stream, act, idx, wts, experts.w2, experts.w2_scale, experts.w2_factor,
                       int(M), y_shared, inj, static_cast<void*>(X));
        } else {
            launch_pdl(moe_down_combine_decode_kernel<MaxM, DOWN_PAR>, dim3(H / TILE),
                       DOWN_GROUPS * DOWN_PAR * 32, pdl, stream, act, idx, wts, experts.w2,
                       experts.w2_scale, experts.w2_factor, int(M), y_shared, inj, static_cast<void*>(X));
        }
    };
    if (M <= 4) launch.template operator()<4>();
    else if (M <= 6) launch.template operator()<6>();
    else if (M == 7) launch.template operator()<7>();
    else launch.template operator()<MAXM>();
}

void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                             __nv_bfloat16* X_partial, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "moe_down_combine_decode(bf16): M must be in 1..8");
    require(act && idx && wts && experts.w2 && experts.w2_scale && experts.w2_factor && X_partial,
            "moe_down_combine_decode(bf16): null pointer");
    const bool use_par2 = !current_device_supports_nvfp4_mma();
    auto launch = [&]<int MaxM>() {
        if (use_par2) {
            launch_pdl(moe_down_combine_decode_kernel<MaxM, 2, true>, dim3(H / TILE), DOWN_GROUPS * 2 * 32,
                       pdl, stream, act, idx, wts, experts.w2, experts.w2_scale, experts.w2_factor,
                       int(M), y_shared, static_cast<const float*>(nullptr), static_cast<void*>(X_partial));
        } else {
            launch_pdl(moe_down_combine_decode_kernel<MaxM, DOWN_PAR, true>, dim3(H / TILE),
                       DOWN_GROUPS * DOWN_PAR * 32, pdl, stream, act, idx, wts, experts.w2,
                       experts.w2_scale, experts.w2_factor, int(M), y_shared,
                       static_cast<const float*>(nullptr), static_cast<void*>(X_partial));
        }
    };
    if (M <= 4) launch.template operator()<4>();
    else if (M <= 6) launch.template operator()<6>();
    else if (M == 7) launch.template operator()<7>();
    else launch.template operator()<MAXM>();
}

void moe_route_decode(const float* router_logits, std::int32_t router_ld, std::int32_t M,
                      const MoeDecodeWorkspace& ws, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "moe_route_decode(ws): M must be in 1..8");
    require(router_logits && ws.idx && ws.wts && ws.uexp && ws.umask && ws.nuniq,
            "moe_route_decode(ws): null pointer");
    require(router_ld >= E, "moe_route_decode(ws): router_ld < 256");
    launch_pdl(moe_route_compact_decode_kernel, dim3(1), static_cast<unsigned>(E),
               /*pdl=*/true, stream, router_logits, router_ld, M, ws.idx, ws.wts, ws.uexp,
               ws.umask, ws.nuniq);
}

void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const Nvfp4Experts& experts,
                   const MoeDecodeWorkspace& ws, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "moe_up_decode(ws): M must be in 1..8");
    require(x && ws.uexp && ws.umask && ws.nuniq && ws.act && experts.w13 && experts.w13_scale &&
                experts.w13_gate_factor && experts.w13_up_factor,
            "moe_up_decode(ws): null pointer");
    const dim3 grid(2 * I / TILE, static_cast<unsigned>(M * TOPK));
    launch_pdl(moe_up_compact_decode_kernel, grid, UP_WARPS * 32, pdl, stream, x, ws.uexp,
               ws.umask, ws.nuniq, experts.w13, experts.w13_scale, experts.w13_gate_factor,
               experts.w13_up_factor, int(M), ws.act);
}

void moe_down_combine_decode(std::int32_t M, const Nvfp4Experts& experts,
                             const MoeDecodeWorkspace& ws, const float* y_shared,
                             __nv_bfloat16* X_partial, bool pdl, cudaStream_t stream) {
    require(M >= 1 && M <= MAXM, "moe_down_combine_decode(ws): M must be in 1..8");
    require(ws.act && ws.uexp && ws.umask && ws.nuniq && ws.wts && ws.down_partials &&
                ws.down_done && experts.w2 && experts.w2_scale && experts.w2_factor && X_partial,
            "moe_down_combine_decode(ws): null pointer");
    static const int split_u_env = []() {
        const char* e = std::getenv("QWENGINE_MOE_DOWN_SPLIT_U");
        if (!e || !*e) return 0;  // auto: SplitU=1 for M<=1, SplitU=2 for M>=2
        int v = std::atoi(e);
        if (v < 1) v = 1;
        if (v > kMaxDownSplitU) v = kMaxDownSplitU;
        return v;
    }();
    const int split_u = (split_u_env > 0) ? split_u_env : ((M <= 1) ? 1 : 2);
    auto launch_su = [&]<int MaxM, int SU>() {
        launch_pdl(moe_down_combine_decode_split_kernel<MaxM, 2, SU>,
                   dim3(H / TILE, static_cast<unsigned>(SU)), DOWN_GROUPS * 2 * 32, pdl, stream,
                   ws.act, ws.uexp, ws.umask, ws.nuniq, ws.wts, experts.w2, experts.w2_scale,
                   experts.w2_factor, int(M), y_shared, ws.down_partials, ws.down_done, X_partial);
    };
    auto launch = [&]<int MaxM>() {
        if (split_u == 1) launch_su.template operator()<MaxM, 1>();
        else if (split_u == 2) launch_su.template operator()<MaxM, 2>();
        else if (split_u == 3) launch_su.template operator()<MaxM, 3>();
        else launch_su.template operator()<MaxM, 4>();
    };
    if (M <= 4) launch.template operator()<4>();
    else if (M <= 6) launch.template operator()<6>();
    else if (M == 7) launch.template operator()<7>();
    else launch.template operator()<MAXM>();
}

std::size_t moe_grouped_workspace_bytes() {
    std::size_t off = 0;
    off = align_up<256>(off + sizeof(std::int32_t) * GMAX_SLOTS);   // idx
    off = align_up<256>(off + sizeof(float) * GMAX_SLOTS);          // wts
    off = align_up<256>(off + sizeof(std::int32_t) * GMAX_SLOTS);   // pairs
    off = align_up<256>(off + sizeof(std::int32_t) * GMAX_SLOTS);   // items
    off = align_up<256>(off + sizeof(std::int32_t));                // n_items
    off = align_up<256>(off + sizeof(__nv_bfloat16) * GMAX_SLOTS * I);
    return off;
}

MoeGroupedWorkspace make_moe_grouped_workspace(void* base) {
    auto* p = static_cast<std::uint8_t*>(base);
    MoeGroupedWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * GMAX_SLOTS);
    ws.wts = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * GMAX_SLOTS);
    ws.pairs = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * GMAX_SLOTS);
    ws.items = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * GMAX_SLOTS);
    ws.n_items = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t));
    ws.act = reinterpret_cast<__nv_bfloat16*>(p + off);
    return ws;
}

void moe_route_grouped(const float* router_logits, std::int32_t router_ld, std::int32_t T,
                       const MoeGroupedWorkspace& ws, cudaStream_t stream) {
    require(T >= 1 && T <= GMAX_T, "moe_route_grouped: T must be in 1..64");
    require(router_logits && ws.idx && ws.wts && ws.pairs && ws.items && ws.n_items,
            "moe_route_grouped: null pointer");
    require(router_ld >= E, "moe_route_grouped: router_ld < 256");
    launch_pdl(moe_route_grouped_kernel, dim3(1), GROUTE_THREADS, /*pdl=*/true, stream,
               router_logits, router_ld, T, ws.idx, ws.wts, ws.pairs, ws.items, ws.n_items);
}

void moe_up_grouped(const __nv_bfloat16* x, std::int32_t T, const Nvfp4Experts& experts,
                    const MoeGroupedWorkspace& ws, cudaStream_t stream) {
    require(T >= 1 && T <= GMAX_T, "moe_up_grouped: T must be in 1..64");
    require(x && experts.w13 && experts.w13_scale && experts.w13_gate_factor &&
                experts.w13_up_factor && ws.act,
            "moe_up_grouped: null pointer");
    // At most one item per slot, and at most one partial item per used expert beyond T x 8 / 8.
    const int max_items = std::min(T * TOPK, E + T);
    const dim3 grid(2 * I / TILE, static_cast<unsigned>(max_items));
    launch_pdl(moe_up_grouped_kernel, grid, UP_WARPS * 32, /*pdl=*/true, stream, x,
               static_cast<const int*>(ws.pairs), static_cast<const int*>(ws.items),
               static_cast<const int*>(ws.n_items), experts.w13, experts.w13_scale,
               experts.w13_gate_factor, experts.w13_up_factor, ws.act);
}

void moe_down_combine_grouped(std::int32_t T, const Nvfp4Experts& experts,
                              const MoeGroupedWorkspace& ws, const float* y_shared,
                              const float* inj, float* X, bool pdl, cudaStream_t stream) {
    require(T >= 1 && T <= GMAX_T, "moe_down_combine_grouped: T must be in 1..64");
    require(ws.act && experts.w2 && experts.w2_scale && experts.w2_factor && X,
            "moe_down_combine_grouped: null pointer");
    const bool use_par2 = !current_device_supports_cluster() && T <= 16;
    const std::size_t smem = grouped_ybuf_bytes(T);
    static std::once_flag attr_once[16];
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    std::call_once(attr_once[cur_dev & 15], [&] {
        CUDA_CHECK(cudaFuncSetAttribute(
            moe_down_grouped_kernel<DOWN_PAR, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            int(grouped_ybuf_bytes(GMAX_T))));
        CUDA_CHECK(cudaFuncSetAttribute(
            moe_down_grouped_kernel<2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            int(grouped_ybuf_bytes(GMAX_T))));
    });
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(H / TILE);
    cfg.blockDim = dim3(DOWN_GROUPS * (use_par2 ? 2 : DOWN_PAR) * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute a[1];
    a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = a;
    cfg.numAttrs = (pdl && current_device_supports_pdl()) ? 1 : 0;
    if (use_par2) {
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_down_grouped_kernel<2, false>,
                                      static_cast<const __nv_bfloat16*>(ws.act),
                                      static_cast<const float*>(ws.wts),
                                      static_cast<const int*>(ws.pairs),
                                      static_cast<const int*>(ws.items),
                                      static_cast<const int*>(ws.n_items), experts.w2,
                                      experts.w2_scale, experts.w2_factor, int(T), y_shared, inj,
                                      static_cast<void*>(X)));
    } else {
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_down_grouped_kernel<DOWN_PAR, false>,
                                      static_cast<const __nv_bfloat16*>(ws.act),
                                      static_cast<const float*>(ws.wts),
                                      static_cast<const int*>(ws.pairs),
                                      static_cast<const int*>(ws.items),
                                      static_cast<const int*>(ws.n_items), experts.w2,
                                      experts.w2_scale, experts.w2_factor, int(T), y_shared, inj,
                                      static_cast<void*>(X)));
    }
}

void moe_down_combine_grouped(std::int32_t T, const Nvfp4Experts& experts,
                              const MoeGroupedWorkspace& ws, const float* y_shared,
                              __nv_bfloat16* X_partial, bool pdl, cudaStream_t stream) {
    require(T >= 1 && T <= GMAX_T, "moe_down_combine_grouped(bf16): T must be in 1..64");
    require(ws.act && experts.w2 && experts.w2_scale && experts.w2_factor && X_partial,
            "moe_down_combine_grouped(bf16): null pointer");
    const bool use_par2 = !current_device_supports_cluster() && T <= 16;
    const std::size_t smem = grouped_ybuf_bytes(T);
    static std::once_flag attr_once[16];
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    std::call_once(attr_once[cur_dev & 15], [&] {
        CUDA_CHECK(cudaFuncSetAttribute(
            moe_down_grouped_kernel<DOWN_PAR, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            int(grouped_ybuf_bytes(GMAX_T))));
        CUDA_CHECK(cudaFuncSetAttribute(
            moe_down_grouped_kernel<2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            int(grouped_ybuf_bytes(GMAX_T))));
    });
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(H / TILE);
    cfg.blockDim = dim3(DOWN_GROUPS * (use_par2 ? 2 : DOWN_PAR) * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute a[1];
    a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = a;
    cfg.numAttrs = (pdl && current_device_supports_pdl()) ? 1 : 0;
    if (use_par2) {
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_down_grouped_kernel<2, true>,
                                      static_cast<const __nv_bfloat16*>(ws.act),
                                      static_cast<const float*>(ws.wts),
                                      static_cast<const int*>(ws.pairs),
                                      static_cast<const int*>(ws.items),
                                      static_cast<const int*>(ws.n_items), experts.w2,
                                      experts.w2_scale, experts.w2_factor, int(T), y_shared,
                                      static_cast<const float*>(nullptr),
                                      static_cast<void*>(X_partial)));
    } else {
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_down_grouped_kernel<DOWN_PAR, true>,
                                      static_cast<const __nv_bfloat16*>(ws.act),
                                      static_cast<const float*>(ws.wts),
                                      static_cast<const int*>(ws.pairs),
                                      static_cast<const int*>(ws.items),
                                      static_cast<const int*>(ws.n_items), experts.w2,
                                      experts.w2_scale, experts.w2_factor, int(T), y_shared,
                                      static_cast<const float*>(nullptr),
                                      static_cast<void*>(X_partial)));
    }
}

}  // namespace qwengine::kernels
