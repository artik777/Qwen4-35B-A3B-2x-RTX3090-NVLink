// Wave 36B: Two-stage LM head (INT4 RTN g128 screen + exact GPU FP8 top-R rescore).
// INT4-g128 MMA-aligned nibble dequantization, B-fragment activation packing (xpack), and
// two-stage screening adapted from bpx03/QEngine (MIT License, Copyright (c) 2026 Krzysztof Jagus).
// See NOTICE.

#include "kernels/head/lm_head_q4.h"

#include "core/device.h"
#include "kernels/common/nvfp4_codec.cuh"

#include <cuda_bf16.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

__device__ __forceinline__ uint4 ldg_stream_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float c[4], const std::uint32_t a[4],
                                                  std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Unsigned nibbles (w+8) -> bf16x2 (w) via mantissa OR into 128.0f (0x4300) minus 136.0f.
__device__ __forceinline__ void dequant_w4_bf16(std::uint32_t q, std::uint32_t a[4]) {
    const __nv_bfloat162 bias = __floats2bfloat162_rn(136.0f, 136.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        std::uint32_t v  = ((q >> (4 * j)) & 0x000F000Fu) | 0x43004300u;
        __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&v);
        h                = __hsub2(h, bias);
        a[j]             = *reinterpret_cast<std::uint32_t*>(&h);
    }
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ bool cand_better(float va, std::int32_t ia, float vb, std::int32_t ib) {
    return va > vb || (va == vb && ia < ib);
}

// Quantizes FP8 E4M3FN row-scaled [N][K] -> MMA-aligned INT4-g128 (one warp per 16x128 tile-group).
__global__ __launch_bounds__(128) void quantize_fp8_to_q4_g128_mma_kernel(
    const std::uint8_t* __restrict__ fp8_codes,
    const __nv_bfloat16* __restrict__ fp8_scales,
    std::int32_t n, std::int32_t k,
    uint4* __restrict__ q_out,
    __nv_bfloat16* __restrict__ s_out) {
    const int groups  = k >> 7;
    const int n_tiles = n >> 4;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int tg      = static_cast<int>(blockIdx.x) * 4 + warp;
    if (tg >= n_tiles * groups) return;

    const int r  = tg / groups;
    const int gi = tg - r * groups;

    __shared__ std::uint8_t sm_u4[4][16][128];

    for (int u = 0; u < 16; ++u) {
        const int row      = r * 16 + u;
        const float rscale = __bfloat162float(fp8_scales[row]);
        const std::uint8_t* src =
            fp8_codes + static_cast<std::int64_t>(row) * k + gi * 128 + lane * 4;
        const std::uint32_t raw4 = *reinterpret_cast<const std::uint32_t*>(src);
        const float2 p0 = float2_from_e4m3x2(static_cast<std::uint16_t>(raw4 & 0xFFFFu));
        const float2 p1 = float2_from_e4m3x2(static_cast<std::uint16_t>(raw4 >> 16));
        const float v0  = p0.x * rscale;
        const float v1  = p0.y * rscale;
        const float v2  = p1.x * rscale;
        const float v3  = p1.y * rscale;

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax       = warp_max_f(amax);

        const __nv_bfloat16 gs_bf = __float2bfloat16_rn(amax > 0.0f ? (amax / 7.0f) : 0.0f);
        const float gs_f          = __bfloat162float(gs_bf);
        const float inv           = (gs_f > 0.0f) ? (1.0f / gs_f) : 0.0f;
        if (lane == 0) {
            s_out[(static_cast<std::size_t>(r) * groups + gi) * 16 + u] = gs_bf;
        }

        auto q4 = [&](float v) -> std::uint8_t {
            int qi = __float2int_rn(v * inv);
            qi     = qi < -8 ? -8 : (qi > 7 ? 7 : qi);
            return static_cast<std::uint8_t>(qi + 8);
        };
        sm_u4[warp][u][lane * 4 + 0] = q4(v0);
        sm_u4[warp][u][lane * 4 + 1] = q4(v1);
        sm_u4[warp][u][lane * 4 + 2] = q4(v2);
        sm_u4[warp][u][lane * 4 + 3] = q4(v3);
    }
    __syncwarp();

    const int g = lane >> 2;
    const int t = lane & 3;
    std::uint32_t words[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int k0 = j * 16;
        const std::uint32_t n0 = sm_u4[warp][g][k0 + 2 * t];
        const std::uint32_t n1 = sm_u4[warp][g + 8][k0 + 2 * t];
        const std::uint32_t n2 = sm_u4[warp][g][k0 + 2 * t + 8];
        const std::uint32_t n3 = sm_u4[warp][g + 8][k0 + 2 * t + 8];
        const std::uint32_t n4 = sm_u4[warp][g][k0 + 2 * t + 1];
        const std::uint32_t n5 = sm_u4[warp][g + 8][k0 + 2 * t + 1];
        const std::uint32_t n6 = sm_u4[warp][g][k0 + 2 * t + 9];
        const std::uint32_t n7 = sm_u4[warp][g + 8][k0 + 2 * t + 9];
        words[j] = (n0) | (n1 << 4) | (n2 << 8) | (n3 << 12) |
                   (n4 << 16) | (n5 << 20) | (n6 << 24) | (n7 << 28);
    }

    uint4* qp = q_out + static_cast<std::size_t>(r) * (k >> 6) * 32 + lane;
    qp[static_cast<std::size_t>(2 * gi) * 32]     = make_uint4(words[0], words[1], words[2], words[3]);
    qp[static_cast<std::size_t>(2 * gi + 1) * 32] = make_uint4(words[4], words[5], words[6], words[7]);
}

// Repack x[T][K] into MMA B-fragment uint4 layout:
// xp[(kp * NT + nt) * 32 + lane] holds bf16 pairs at k = 32*kp + {2*t, 8+2*t, 16+2*t, 24+2*t}
// for token (8*nt + g), so every 2 k16 MMA steps issue a single 100%-coalesced 128-bit load.
__global__ __launch_bounds__(256) void lm_head_xpack_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t T, std::int32_t K, std::int32_t NT,
    uint4* __restrict__ xp) {
    const int k32   = K >> 5;  // 64
    const int idx   = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int total = k32 * NT * 32;
    if (idx >= total) return;
    const int lane = idx & 31;
    const int blk  = idx >> 5;
    const int kp   = blk / NT;
    const int nt   = blk - kp * NT;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int tok  = 8 * nt + g;
    if (tok >= T) {
        xp[idx] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const __nv_bfloat16* p = x + static_cast<std::size_t>(tok) * K + kp * 32 + 2 * t;
    xp[idx] = make_uint4(
        *reinterpret_cast<const std::uint32_t*>(p + 0),
        *reinterpret_cast<const std::uint32_t*>(p + 8),
        *reinterpret_cast<const std::uint32_t*>(p + 16),
        *reinterpret_cast<const std::uint32_t*>(p + 24));
}

__device__ __forceinline__ void update_top2(float val, std::int32_t id,
                                            float& v0, std::int32_t& i0,
                                            float& v1, std::int32_t& i1) {
    if (cand_better(val, id, v0, i0)) {
        v1 = v0;
        i1 = i0;
        v0 = val;
        i0 = id;
    } else if (cand_better(val, id, v1, i1)) {
        v1 = val;
        i1 = id;
    }
}

// Persistent-grid fused INT4-g128 screen + per-block top-4 reduction (ZERO full logits writeout).
// Grid: 246 blocks x 8 warps (256 threads) = 1,968 warps (24 warps/SM on RTX 3090).
template <int NT, bool LaneTop2>
__global__ __launch_bounds__(256) void lm_head_q4_screen_kernel(
    const uint4* __restrict__ q,
    const __nv_bfloat16* __restrict__ s,
    std::int32_t n, std::int32_t k,
    const uint4* __restrict__ xp,
    std::int32_t T,
    float* __restrict__ cand_v,
    std::int32_t* __restrict__ cand_i) {
    constexpr int kWarps = 8;
    const int warp      = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int g         = lane >> 2;
    const int t         = lane & 3;
    const int n_tiles   = n >> 4;
    const int groups    = k >> 7;
    const int total_w   = static_cast<int>(gridDim.x) * kWarps;
    const int warp_id   = static_cast<int>(blockIdx.x) * kWarps + warp;

    // Per-lane running top-K across all ~4 tiles processed by this warp.
    float best_v0[NT][2];
    std::int32_t best_i0[NT][2];
    float best_v1[NT][2];
    std::int32_t best_i1[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        best_v0[nt][0] = best_v0[nt][1] = -INFINITY;
        best_i0[nt][0] = best_i0[nt][1] = INT_MAX;
        best_v1[nt][0] = best_v1[nt][1] = -INFINITY;
        best_i1[nt][0] = best_i1[nt][1] = INT_MAX;
    }

    for (int r = warp_id; r < n_tiles; r += total_w) {
        const uint4* qp         = q + static_cast<std::size_t>(r) * (k >> 6) * 32 + lane;
        const __nv_bfloat16* sp = s + static_cast<std::size_t>(r) * groups * 16;

        float acc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
        }

        uint4 w0         = ldg_stream_u4(qp);
        uint4 w1         = ldg_stream_u4(qp + 32);
        __nv_bfloat16 s0 = __ldg(sp + g);
        __nv_bfloat16 s8 = __ldg(sp + g + 8);

        for (int gi = 0; gi < groups; ++gi) {
            uint4 n0 = w0, n1 = w1;
            __nv_bfloat16 ns0 = s0, ns8 = s8;
            if (gi + 1 < groups) {
                n0  = ldg_stream_u4(qp + static_cast<std::size_t>(2 * gi + 2) * 32);
                n1  = ldg_stream_u4(qp + static_cast<std::size_t>(2 * gi + 3) * 32);
                ns0 = __ldg(sp + (gi + 1) * 16 + g);
                ns8 = __ldg(sp + (gi + 1) * 16 + g + 8);
            }
            const float sf0 = __bfloat162float(s0);
            const float sf8 = __bfloat162float(s8);
            float gc[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) gc[nt][0] = gc[nt][1] = gc[nt][2] = gc[nt][3] = 0.0f;
            const std::uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {  // 4 k32 pairs = 128 cols
                const int kp = gi * 4 + p;
                uint4 xb[NT];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    xb[nt] = __ldg(xp + (kp * NT + nt) * 32 + lane);
                }
                std::uint32_t a[4];
                dequant_w4_bf16(words[2 * p], a);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    mma_m16n8k16_bf16(gc[nt], a, xb[nt].x, xb[nt].y);
                }
                dequant_w4_bf16(words[2 * p + 1], a);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    mma_m16n8k16_bf16(gc[nt], a, xb[nt].z, xb[nt].w);
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                acc[nt][0] = fmaf(gc[nt][0], sf0, acc[nt][0]);
                acc[nt][1] = fmaf(gc[nt][1], sf0, acc[nt][1]);
                acc[nt][2] = fmaf(gc[nt][2], sf8, acc[nt][2]);
                acc[nt][3] = fmaf(gc[nt][3], sf8, acc[nt][3]);
            }
            w0 = n0;
            w1 = n1;
            s0 = ns0;
            s8 = ns8;
        }

        const std::int32_t row0 = r * 16 + g;
        const std::int32_t row1 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if constexpr (LaneTop2) {
                update_top2(acc[nt][0], row0, best_v0[nt][0], best_i0[nt][0],
                            best_v1[nt][0], best_i1[nt][0]);
                update_top2(acc[nt][2], row1, best_v0[nt][0], best_i0[nt][0],
                            best_v1[nt][0], best_i1[nt][0]);
                update_top2(acc[nt][1], row0, best_v0[nt][1], best_i0[nt][1],
                            best_v1[nt][1], best_i1[nt][1]);
                update_top2(acc[nt][3], row1, best_v0[nt][1], best_i0[nt][1],
                            best_v1[nt][1], best_i1[nt][1]);
            } else {
                if (cand_better(acc[nt][0], row0, best_v0[nt][0], best_i0[nt][0])) {
                    best_v0[nt][0] = acc[nt][0];
                    best_i0[nt][0] = row0;
                }
                if (cand_better(acc[nt][2], row1, best_v0[nt][0], best_i0[nt][0])) {
                    best_v0[nt][0] = acc[nt][2];
                    best_i0[nt][0] = row1;
                }
                if (cand_better(acc[nt][1], row0, best_v0[nt][1], best_i0[nt][1])) {
                    best_v0[nt][1] = acc[nt][1];
                    best_i0[nt][1] = row0;
                }
                if (cand_better(acc[nt][3], row1, best_v0[nt][1], best_i0[nt][1])) {
                    best_v0[nt][1] = acc[nt][3];
                    best_i0[nt][1] = row1;
                }
            }
        }
    }

    // Epilogue: 1-barrier per-block top-4 per active token!
    // Each warp reduces its 8 lanes (g=0..7) to top-2 via 8-lane warp shuffles (0 barriers),
    // writes 8 warps * 2 = 16 candidates/token into SMEM, 1 __syncthreads(), then 8 warps sort
    // up to 8 tokens in parallel using 16-lane warp-level bitonic sort (0 barriers).
    __shared__ float sv[8][16];
    __shared__ std::int32_t si[8][16];

    for (int nt = 0; nt < NT; ++nt) {
        const int tok_base = nt * 8;
        if (tok_base >= T) break;
        // Each lane (g, t) owns tokens tok_base + 2*t (sel=0) and tok_base + 2*t + 1 (sel=1).
        // Extract warp top-2 across g=0..7 (lanes lane ^ {4, 8, 16}) for sel=0 and sel=1.
#pragma unroll
        for (int sel = 0; sel < 2; ++sel) {
            const int sub = 2 * t + sel;
            {
                float v0        = best_v0[nt][sel];
                std::int32_t i0 = best_i0[nt][sel];
                // Pass 1: find #1 across g=0..7
                float m0 = v0;
                std::int32_t mi0 = i0;
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    const float ov        = __shfl_xor_sync(0xffffffffu, m0, o);
                    const std::int32_t oi = __shfl_xor_sync(0xffffffffu, mi0, o);
                    if (cand_better(ov, oi, m0, mi0)) { m0 = ov; mi0 = oi; }
                }
                // Pass 2: find #2 (if this lane held #1, substitute its own runner-up v1 if LaneTop2 else -INF)
                float m1        = (i0 == mi0) ? (LaneTop2 ? best_v1[nt][sel] : -INFINITY) : v0;
                std::int32_t mi1 = (i0 == mi0) ? (LaneTop2 ? best_i1[nt][sel] : INT_MAX) : i0;
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    const float ov        = __shfl_xor_sync(0xffffffffu, m1, o);
                    const std::int32_t oi = __shfl_xor_sync(0xffffffffu, mi1, o);
                    if (cand_better(ov, oi, m1, mi1)) { m1 = ov; mi1 = oi; }
                }
                if (g == 0 && tok_base + sub < T) {
                    sv[sub][warp * 2 + 0] = m0;
                    si[sub][warp * 2 + 0] = mi0;
                    sv[sub][warp * 2 + 1] = m1;
                    si[sub][warp * 2 + 1] = mi1;
                }
            }
        }
        __syncthreads();

        // Warp `warp` (0..7) picks top-4 out of 16 candidates for token `tok_base + warp` in registers!
        const int tok = tok_base + warp;
        if (tok < T && lane < 16) {
            float v        = sv[warp][lane];
            std::int32_t i = si[warp][lane];
            // 16-lane warp bitonic sort (descending by v, ascending by i)
#pragma unroll
            for (int ks = 2; ks <= 16; ks <<= 1) {
#pragma unroll
                for (int js = ks >> 1; js > 0; js >>= 1) {
                    const float ov        = __shfl_xor_sync(0x0000ffffu, v, js);
                    const std::int32_t oi = __shfl_xor_sync(0x0000ffffu, i, js);
                    const bool desc       = (lane & ks) == 0;
                    const bool take_hi    = ((lane & js) != 0) == desc;
                    const bool obetter    = cand_better(ov, oi, v, i);
                    if (take_hi ? !obetter : obetter) {
                        v = ov;
                        i = oi;
                    }
                }
            }
            if (lane < kHead4BlockTopK) {
                const std::size_t out_idx =
                    (static_cast<std::size_t>(tok) * kHead4GridBlocks + blockIdx.x) * kHead4BlockTopK + lane;
                cand_v[out_idx] = v;
                cand_i[out_idx] = i;
            }
        }
        if (nt + 1 < NT) __syncthreads();
    }
}

// Kernel 2: One block (256 threads = 8 warps) per token.
// 1) Bitonic-sorts the 984 (246*4) INT4 candidates in SMEM -> exact top-R (R=32).
// 2) Loads x[t, 0..K-1] into SMEM once, rescores all R=32 candidates with exact GPU FP8 lm_head.
// 3) Writes packed uint64 argmax key directly to argmax_keys[t].
__global__ __launch_bounds__(256) void lm_head_q4_rescore_argmax_kernel(
    const std::uint8_t* __restrict__ fp8_codes,
    const __nv_bfloat16* __restrict__ fp8_scales,
    std::int32_t k,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cand_v,
    const std::int32_t* __restrict__ cand_i,
    std::uint64_t* __restrict__ argmax_keys) {
    constexpr int kSortN = 1024;
    const int tok  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sv[kSortN];
    __shared__ std::int32_t si[kSortN];
    __shared__ __nv_bfloat16 sx[2048];
    __shared__ float ex_v[kHead4RescoreR];

    const std::size_t cbase = static_cast<std::size_t>(tok) * kHead4CandPerTok;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        if (idx < kHead4CandPerTok) {
            sv[idx] = cand_v[cbase + idx];
            si[idx] = cand_i[cbase + idx];
        } else {
            sv[idx] = -INFINITY;
            si[idx] = INT_MAX;
        }
    }
    reinterpret_cast<uint4*>(sx)[tid] =
        reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(tok) * k)[tid];
    __syncthreads();

    for (int ks = 2; ks <= kSortN; ks <<= 1) {
        for (int js = ks >> 1; js > 0; js >>= 1) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int pair_id = tid + p * 256;
                const int mask    = js - 1;
                const int a       = ((pair_id & ~mask) << 1) | (pair_id & mask);
                const int b       = a + js;
                const bool desc   = (a & ks) == 0;
                const bool before = cand_better(sv[b], si[b], sv[a], si[a]);
                if (desc == before) {
                    const float tv        = sv[a];
                    sv[a]                 = sv[b];
                    sv[b]                 = tv;
                    const std::int32_t ti = si[a];
                    si[a]                 = si[b];
                    si[b]                 = ti;
                }
            }
            __syncthreads();
        }
    }

    for (int c = warp; c < kHead4RescoreR; c += 8) {
        const std::int32_t row = si[c];
        float logit = -INFINITY;
        if (row >= 0 && row < INT_MAX) {
            const uint4* wptr = reinterpret_cast<const uint4*>(
                fp8_codes + static_cast<std::int64_t>(row) * k);
            float acc = 0.0f;
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int c16     = step * 32 + lane;
                const uint4 w4    = __ldg(wptr + c16);
                const uint4 xlo   = reinterpret_cast<const uint4*>(sx)[c16 * 2];
                const uint4 xhi   = reinterpret_cast<const uint4*>(sx)[c16 * 2 + 1];
                const std::uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
                const std::uint32_t xx[8] = {xlo.x, xlo.y, xlo.z, xlo.w,
                                             xhi.x, xhi.y, xhi.z, xhi.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float2 p0 = float2_from_e4m3x2(static_cast<std::uint16_t>(ww[u] & 0xFFFFu));
                    const float2 p1 = float2_from_e4m3x2(static_cast<std::uint16_t>(ww[u] >> 16));
                    const __nv_bfloat162 wb0 = __floats2bfloat162_rn(p0.x, p0.y);
                    const __nv_bfloat162 wb1 = __floats2bfloat162_rn(p1.x, p1.y);
                    const float2 wf0 = __bfloat1622float2(wb0);
                    const float2 wf1 = __bfloat1622float2(wb1);
                    const float2 xf0 = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(&xx[2 * u]));
                    const float2 xf1 = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(&xx[2 * u + 1]));
                    acc = fmaf(wf0.x, xf0.x, acc);
                    acc = fmaf(wf0.y, xf0.y, acc);
                    acc = fmaf(wf1.x, xf1.x, acc);
                    acc = fmaf(wf1.y, xf1.y, acc);
                }
            }
            acc = warp_sum_f(acc);
            if (lane == 0) {
                logit = acc * __bfloat162float(__ldg(fp8_scales + row));
            }
        }
        if (lane == 0) ex_v[c] = logit;
    }
    __syncthreads();

    if (warp == 0) {
        float bv        = ex_v[lane];
        std::int32_t bi = si[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov        = __shfl_down_sync(0xffffffffu, bv, o);
            const std::int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (cand_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            if (bv == 0.0f) bv = 0.0f;
            const std::uint32_t bits = __float_as_uint(bv);
            const std::uint32_t ord  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            const std::uint64_t key =
                (static_cast<std::uint64_t>(ord) << 32) |
                static_cast<std::uint64_t>(0xffffffffu - static_cast<std::uint32_t>(bi));
            argmax_keys[tok] = key;
        }
    }
}

}  // namespace

std::size_t lm_head_q4_q_bytes(std::int32_t n, std::int32_t k) {
    return static_cast<std::size_t>(n / 16) * static_cast<std::size_t>(k / 64) * 32 * sizeof(uint4);
}

std::size_t lm_head_q4_bytes(std::int32_t n, std::int32_t k) {
    const std::size_t qb = (lm_head_q4_q_bytes(n, k) + 255u) & ~std::size_t(255u);
    const std::size_t sb =
        static_cast<std::size_t>(n / 16) * static_cast<std::size_t>(k / 128) * 16 * sizeof(__nv_bfloat16);
    return qb + ((sb + 255u) & ~std::size_t(255u));
}

void quantize_fp8_to_lm_head_q4(const std::uint8_t* fp8_codes,
                                const __nv_bfloat16* fp8_scales,
                                std::int32_t n, std::int32_t k,
                                uint4* q_out, __nv_bfloat16* s_out,
                                cudaStream_t stream) {
    if (n <= 0 || (n & 15) != 0 || k <= 0 || (k & 127) != 0) {
        throw std::invalid_argument("quantize_fp8_to_lm_head_q4: n%16 and k%128 required");
    }
    const int total_tg = (n >> 4) * (k >> 7);
    const int grid     = (total_tg + 3) / 4;
    quantize_fp8_to_q4_g128_mma_kernel<<<grid, 128, 0, stream>>>(
        fp8_codes, fp8_scales, n, k, q_out, s_out);
    CUDA_CHECK(cudaGetLastError());
}

void lm_head_q4_screen_rescore_argmax(const LmHeadQ4Weight& q4,
                                      const std::uint8_t* fp8_codes,
                                      const __nv_bfloat16* fp8_scales,
                                      const __nv_bfloat16* x,
                                      std::int32_t T,
                                      uint4* x_pack,
                                      float* cand_v,
                                      std::int32_t* cand_i,
                                      std::uint64_t* argmax_keys,
                                      cudaStream_t stream) {
    if (T <= 0) return;
    if (q4.k != 2048 || (q4.n & 15) != 0) {
        throw std::invalid_argument("lm_head_q4_screen_rescore_argmax: invalid args");
    }
    for (std::int32_t off = 0; off < T; off += kHead4MaxTokens) {
        const std::int32_t cur = std::min<std::int32_t>(kHead4MaxTokens, T - off);
        const __nv_bfloat16* x_cur = x + static_cast<std::size_t>(off) * q4.k;
        const int NT    = (cur <= 8) ? 1 : (cur <= 16 ? 2 : 4);
        const int total = (q4.k >> 5) * NT * 32;
        lm_head_xpack_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x_cur, cur, q4.k, NT, x_pack);
        CUDA_CHECK(cudaGetLastError());

        if (NT == 1) {
            lm_head_q4_screen_kernel<1, true><<<kHead4GridBlocks, 256, 0, stream>>>(
                q4.q, q4.s, q4.n, q4.k, x_pack, cur, cand_v, cand_i);
        } else if (NT == 2) {
            lm_head_q4_screen_kernel<2, true><<<kHead4GridBlocks, 256, 0, stream>>>(
                q4.q, q4.s, q4.n, q4.k, x_pack, cur, cand_v, cand_i);
        } else {
            lm_head_q4_screen_kernel<4, false><<<kHead4GridBlocks, 256, 0, stream>>>(
                q4.q, q4.s, q4.n, q4.k, x_pack, cur, cand_v, cand_i);
        }
        CUDA_CHECK(cudaGetLastError());
        lm_head_q4_rescore_argmax_kernel<<<cur, 256, 0, stream>>>(
            fp8_codes, fp8_scales, q4.k, x_cur, cand_v, cand_i, argmax_keys + off);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace qwengine::kernels
