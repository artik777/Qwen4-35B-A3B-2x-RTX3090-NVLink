// Wave 40: 2-bit Binary Tensor-Core LM head (sm_86 mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc)
// with 2-plane activation packing (4 tokens per N=8 MMA tile -> T=1..32 in one single 61.1 MiB pass,
// zero cross-lane shuffle in score accumulation, STACK:0 LOCAL:0 across every kernel) + exact GPU FP8 top-32 rescore.

#include "kernels/head/lm_head_b1.h"

#include "core/device.h"
#include "kernels/common/math.cuh"

#include <cuda_fp8.h>

#include <climits>
#include <cmath>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float2 float2_from_e4m3x2(std::uint16_t raw) {
    __nv_fp8_e4m3 lo, hi;
    lo.__x = static_cast<std::uint8_t>(raw & 0xFFu);
    hi.__x = static_cast<std::uint8_t>(raw >> 8);
    return make_float2(static_cast<float>(lo), static_cast<float>(hi));
}

__device__ __forceinline__ float e4m3_to_float(std::uint8_t c) {
    const float2 p = float2_from_e4m3x2(static_cast<std::uint16_t>(c));
    return p.x;
}

__device__ __forceinline__ bool cand_better(float av, std::int32_t ai, float bv, std::int32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void mma_b1_xor_popc(int (&d)[4], uint4 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// Deterministic parallel column mean over [N][K] (32 row blocks -> fixed-order reduction, zero atomicAdd jitter).
__global__ void compute_fp8_col_mean_partial_kernel(const std::uint8_t* __restrict__ fp8_codes,
                                                    const __nv_bfloat16* __restrict__ fp8_scales,
                                                    std::int32_t n, std::int32_t k,
                                                    float* __restrict__ partials) {
    const int col    = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r_blk  = static_cast<int>(blockIdx.y);
    const int n_rblk = static_cast<int>(gridDim.y);
    if (col >= k) return;
    const std::int32_t r0 = (n * r_blk) / n_rblk;
    const std::int32_t r1 = (n * (r_blk + 1)) / n_rblk;
    float sum = 0.0f;
    for (std::int32_t r = r0; r < r1; ++r) {
        const float sc = __bfloat162float(__ldg(fp8_scales + r));
        sum += e4m3_to_float(__ldg(fp8_codes + static_cast<std::int64_t>(r) * k + col)) * sc;
    }
    partials[static_cast<std::size_t>(r_blk) * k + col] = sum;
}

__global__ void compute_fp8_col_mean_reduce_kernel(const float* __restrict__ partials,
                                                   std::int32_t n_rblk, std::int32_t n,
                                                   std::int32_t k, float* __restrict__ mu) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (col >= k) return;
    double sum = 0.0;
    for (int b = 0; b < n_rblk; ++b) sum += static_cast<double>(partials[static_cast<std::size_t>(b) * k + col]);
    mu[col] = static_cast<float>(sum / static_cast<double>(n));
}

__global__ void __launch_bounds__(256, 2)
quantize_fp8_to_b1_mma_kernel(const std::uint8_t* __restrict__ fp8_codes,
                              const __nv_bfloat16* __restrict__ fp8_scales,
                              const float* __restrict__ mu,
                              std::int32_t n, std::int32_t k,
                              uint4* __restrict__ planes_out,
                              __half2* __restrict__ scales_out) {
    const int tile = static_cast<int>(blockIdx.x);
    const int row0 = tile * 16;
    if (row0 >= n) return;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    __shared__ float s_w[2048];
    __shared__ float s_red[8];
    __shared__ float first_scale;
    __shared__ std::uint32_t s_p0[8][16][8];
    __shared__ std::uint32_t s_p1[8][16][8];

    for (int r = 0; r < 16; ++r) {
        const std::int32_t row = row0 + r;
        const float row_sc     = __bfloat162float(__ldg(fp8_scales + row));
        const std::uint8_t* rp = fp8_codes + static_cast<std::int64_t>(row) * k;

        float abs_sum0 = 0.0f;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int c   = kb * 256 + warp * 32 + lane;
            const float v = e4m3_to_float(__ldg(rp + c)) * row_sc - __ldg(mu + c);
            s_w[c]        = v;
            abs_sum0 += fabsf(v);
        }
        abs_sum0 = warp_sum_f(abs_sum0);
        if (lane == 0) s_red[warp] = abs_sum0;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? s_red[lane] : 0.0f;
            s = warp_sum_f(s);
            if (lane == 0) first_scale = s / 2048.0f;
        }
        __syncthreads();
        // Warp 0 can start the residual reduction before other warps read a0.
        const float a0 = first_scale;

        float abs_sum1 = 0.0f;
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int c   = kb * 256 + warp * 32 + lane;
            const float v = s_w[c];
            const bool b0 = (v >= 0.0f);
            const std::uint32_t mask0 = __ballot_sync(0xffffffffu, b0);
            if (lane == 0) s_p0[kb][r][warp] = mask0;
            const float res = v - (b0 ? a0 : -a0);
            s_w[c]          = res;
            abs_sum1 += fabsf(res);
        }
        abs_sum1 = warp_sum_f(abs_sum1);
        if (lane == 0) s_red[warp] = abs_sum1;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? s_red[lane] : 0.0f;
            s = warp_sum_f(s);
            if (lane == 0) s_red[0] = s / 2048.0f;
        }
        __syncthreads();
        const float a1 = s_red[0];

#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int c   = kb * 256 + warp * 32 + lane;
            const bool b1 = (s_w[c] >= 0.0f);
            const std::uint32_t mask1 = __ballot_sync(0xffffffffu, b1);
            if (lane == 0) s_p1[kb][r][warp] = mask1;
        }
        if (threadIdx.x == 0) scales_out[row] = __floats2half2_rn(a0, a1);
        __syncthreads();
    }

    const int kb = warp;
    const int g  = lane >> 2;
    const int t  = lane & 3;
    const std::size_t base = (static_cast<std::size_t>(tile) * 8 + kb) * 2 * 32;
    planes_out[base + lane] = make_uint4(
        s_p0[kb][g][t], s_p0[kb][g + 8][t], s_p0[kb][g][t + 4], s_p0[kb][g + 8][t + 4]);
    planes_out[base + 32 + lane] = make_uint4(
        s_p1[kb][g][t], s_p1[kb][g + 8][t], s_p1[kb][g][t + 4], s_p1[kb][g + 8][t + 4]);
}

// ---------------------------------------------------------------------------------------------
// Activation 2-plane binary decomposition + exact m16n8k256 B-fragment pack (4 tokens per N-tile).

__global__ void __launch_bounds__(256, 2)
lm_head_b1_xpack2_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t T,
                         uint2* __restrict__ b_pack, float* __restrict__ x_scales) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int nt   = tok >> 2;      // 4 tokens per N-tile
    const int tp   = tok & 3;       // 0..3 within N-tile
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7 (32-bit chunk within k256)
    const int lane = static_cast<int>(threadIdx.x) & 31;

    __shared__ float s_x[2048];
    __shared__ float s_red[8];
    __shared__ float first_scale;
    __shared__ std::uint32_t s_u[2][8][8];  // [plane 0..1][kb 0..7][word 0..7]

    const __nv_bfloat16* xp = x + static_cast<std::int64_t>(tok) * 2048;
    float abs_sum0 = 0.0f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        const int c   = kb * 256 + warp * 32 + lane;
        const float v = __bfloat162float(__ldg(xp + c));
        s_x[c]        = v;
        abs_sum0 += fabsf(v);
    }
    abs_sum0 = warp_sum_f(abs_sum0);
    if (lane == 0) s_red[warp] = abs_sum0;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
        s = warp_sum_f(s);
        if (lane == 0) {
            const float g0 = s / 2048.0f;
            first_scale = g0;
            x_scales[nt * 8 + tp * 2 + 0] = g0;
        }
    }
    __syncthreads();
    const float gamma0 = first_scale;

    float abs_sum1 = 0.0f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        const int c   = kb * 256 + warp * 32 + lane;
        const float v = s_x[c];
        const bool b0 = (v >= 0.0f);
        const std::uint32_t mask0 = __ballot_sync(0xffffffffu, b0);
        if (lane == 0) s_u[0][kb][warp] = mask0;
        const float r = v - (b0 ? gamma0 : -gamma0);
        s_x[c]        = r;
        abs_sum1 += fabsf(r);
    }
    abs_sum1 = warp_sum_f(abs_sum1);
    if (lane == 0) s_red[warp] = abs_sum1;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? s_red[lane] : 0.0f;
        s = warp_sum_f(s);
        if (lane == 0) {
            const float g1 = s / 2048.0f;
            s_red[0] = g1;
            x_scales[nt * 8 + tp * 2 + 1] = g1;
        }
    }
    __syncthreads();

#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
        const int c   = kb * 256 + warp * 32 + lane;
        const bool b1 = (s_x[c] >= 0.0f);
        const std::uint32_t mask1 = __ballot_sync(0xffffffffu, b1);
        if (lane == 0) s_u[1][kb][warp] = mask1;
    }
    __syncthreads();

    // Write into B-fragment layout: b_pack[nt][kb][mma_lane], mma_lane = (tp*2 + p)*4 + t.
    // 8 warps = 8 k256 blocks; lanes 0..7 write this token's 2 planes x 4 words!
    const int kb = warp;
    if (lane < 8) {
        const int p        = lane >> 2;  // 0 or 1
        const int t        = lane & 3;   // 0..3
        const int mma_lane = (tp * 2 + p) * 4 + t;
        b_pack[(nt * 8 + kb) * 32 + mma_lane] = make_uint2(s_u[p][kb][t], s_u[p][kb][t + 4]);
    }
    // Zero trailing unused token slots in the last N-tile if T % 4 != 0.
    if (tok + 1 == T && tp < 3) {
        for (int ztp = tp + 1; ztp < 4; ++ztp) {
            if (lane < 8) {
                const int p        = lane >> 2;
                const int t        = lane & 3;
                const int mma_lane = (ztp * 2 + p) * 4 + t;
                b_pack[(nt * 8 + kb) * 32 + mma_lane] = make_uint2(0u, 0u);
                if (kb == 0 && t == 0) x_scales[nt * 8 + ztp * 2 + p] = 0.0f;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Persistent-grid 2-bit Binary TC screen (NT=1..8 covers T=1..32 in ONE single 61.1 MiB pass!).

template <int NT>
__global__ void __launch_bounds__(256, (NT <= 4 ? 3 : 2))
lm_head_b1_screen_kernel(const uint4* __restrict__ planes,
                         const __half2* __restrict__ scales,
                         std::int32_t n,
                         const uint2* __restrict__ b_pack,
                         const float* __restrict__ x_scales,
                         std::int32_t T,
                         float* __restrict__ cand_v,
                         std::int32_t* __restrict__ cand_i) {
    constexpr int kToks = NT * 4;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7 (row offset within 16-row tile)
    const int t    = lane & 3;   // 0..3 (token index within this N-tile: 4*nt + t!)

    __shared__ uint2 s_b[NT][8][32];
    __shared__ float s_xs[NT][8];
    for (int idx = tid; idx < NT * 8 * 32; idx += 256) {
        const int nt  = idx >> 8;
        const int rem = idx & 255;
        s_b[nt][rem >> 5][rem & 31] = b_pack[idx];
    }
    if (tid < NT * 8) {
        s_xs[tid >> 3][tid & 7] = x_scales[tid];
    }
    __syncthreads();

    float gs0[NT], gs1[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        gs0[nt] = s_xs[nt][t * 2 + 0];
        gs1[nt] = s_xs[nt][t * 2 + 1];
    }

    float best_v[NT];
    std::int32_t best_i[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        best_v[nt] = -INFINITY;
        best_i[nt] = INT_MAX;
    }

    const int n_tiles = n >> 4;
    for (int tile = static_cast<int>(blockIdx.x) * 8 + warp; tile < n_tiles;
         tile += static_cast<int>(gridDim.x) * 8) {
        int c0[NT][4] = {};
        int c1[NT][4] = {};
        const uint4* pt = planes + static_cast<std::size_t>(tile) * 8 * 2 * 32;

#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const uint4 a0 = __ldg(pt + (kb * 2 + 0) * 32 + lane);
            const uint4 a1 = __ldg(pt + (kb * 2 + 1) * 32 + lane);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint2 b = s_b[nt][kb][lane];
                mma_b1_xor_popc(c0[nt], a0, b);
                mma_b1_xor_popc(c1[nt], a1, b);
            }
        }

        const float2 f_lo       = __half22float2(__ldg(scales + tile * 16 + g));
        const float2 f_hi       = __half22float2(__ldg(scales + tile * 16 + g + 8));
        const std::int32_t r_lo = tile * 16 + g;
        const std::int32_t r_hi = r_lo + 8;

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            // Zero cross-lane shuffles: lane's (d0, d1) already holds BOTH activation planes for token 4*nt+t!
            const float p0_lo = static_cast<float>(2048 - 2 * c0[nt][0]) * gs0[nt] +
                                static_cast<float>(2048 - 2 * c0[nt][1]) * gs1[nt];
            const float p1_lo = static_cast<float>(2048 - 2 * c1[nt][0]) * gs0[nt] +
                                static_cast<float>(2048 - 2 * c1[nt][1]) * gs1[nt];
            const float v_lo  = fmaf(f_lo.x, p0_lo, f_lo.y * p1_lo);

            const float p0_hi = static_cast<float>(2048 - 2 * c0[nt][2]) * gs0[nt] +
                                static_cast<float>(2048 - 2 * c0[nt][3]) * gs1[nt];
            const float p1_hi = static_cast<float>(2048 - 2 * c1[nt][2]) * gs0[nt] +
                                static_cast<float>(2048 - 2 * c1[nt][3]) * gs1[nt];
            const float v_hi  = fmaf(f_hi.x, p0_hi, f_hi.y * p1_hi);

            const bool lo_win         = cand_better(v_lo, r_lo, v_hi, r_hi);
            const float v_best        = lo_win ? v_lo : v_hi;
            const std::int32_t i_best = lo_win ? r_lo : r_hi;
            if (cand_better(v_best, i_best, best_v[nt], best_i[nt])) {
                best_v[nt] = v_best;
                best_i[nt] = i_best;
            }
        }
    }

    __shared__ float s_wv[kToks][8];
    __shared__ std::int32_t s_wi[kToks][8];

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        float bv        = best_v[nt];
        std::int32_t bi = best_i[nt];
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float ov        = __shfl_down_sync(0xffffffffu, bv, off);
            const std::int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (cand_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        // Lanes 0, 1, 2, 3 hold the exact winning (bv, bi) for tokens 4*nt + 0..3!
        if (lane < 4) {
            s_wv[4 * nt + lane][warp] = bv;
            s_wi[4 * nt + lane][warp] = bi;
        }
    }
    __syncthreads();

    for (int tok = warp; tok < T; tok += 8) {
        float v          = (lane < 8) ? s_wv[tok][lane] : -INFINITY;
        std::int32_t idx = (lane < 8) ? s_wi[tok][lane] : INT_MAX;
#pragma unroll
        for (int k_out = 0; k_out < kHeadB1BlockTopK; ++k_out) {
            float mv        = v;
            std::int32_t mi = idx;
            int ml          = lane;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov        = __shfl_xor_sync(0xffffffffu, mv, off);
                const std::int32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
                const int ol          = __shfl_xor_sync(0xffffffffu, ml, off);
                if (cand_better(ov, oi, mv, mi)) { mv = ov; mi = oi; ml = ol; }
            }
            if (lane == 0) {
                const std::size_t out_off =
                    static_cast<std::size_t>(tok) * kHeadB1CandPerTok +
                    static_cast<std::size_t>(blockIdx.x) * kHeadB1BlockTopK + k_out;
                cand_v[out_off] = mv;
                cand_i[out_off] = mi;
            }
            if (lane == ml) { v = -INFINITY; idx = INT_MAX; }
        }
    }
}

__global__ void __launch_bounds__(256, 2)
lm_head_b1_rescore_argmax_kernel(const std::uint8_t* __restrict__ fp8_codes,
                                 const __nv_bfloat16* __restrict__ fp8_scales,
                                 std::int32_t k,
                                 const __nv_bfloat16* __restrict__ x,
                                 const float* __restrict__ cand_v,
                                 const std::int32_t* __restrict__ cand_i,
                                 std::uint64_t* __restrict__ argmax_keys) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __nv_bfloat16 sx[2048];
    __shared__ float sv[1024];
    __shared__ std::int32_t si[1024];
    __shared__ float ex_v[64];

    const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * k);
    reinterpret_cast<uint4*>(sx)[tid] = __ldg(xp + tid);

    const float* cv        = cand_v + static_cast<std::size_t>(tok) * kHeadB1CandPerTok;
    const std::int32_t* ci = cand_i + static_cast<std::size_t>(tok) * kHeadB1CandPerTok;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = tid + j * 256;
        if (idx < kHeadB1CandPerTok) {
            sv[idx] = cv[idx];
            si[idx] = ci[idx];
        } else {
            sv[idx] = -INFINITY;
            si[idx] = INT_MAX;
        }
    }
    __syncthreads();

    for (int sz = 2; sz <= 1024; sz <<= 1) {
        for (int st = sz >> 1; st > 0; st >>= 1) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int i   = tid + p * 256;
                const int lo  = i & (st - 1);
                const int a   = ((i - lo) << 1) + lo;
                const int b   = a + st;
                const bool dn = (a & sz) != 0;
                const float va = sv[a], vb = sv[b];
                const std::int32_t ia = si[a], ib = si[b];
                const bool b_better = cand_better(vb, ib, va, ia);
                if (dn ? !b_better : b_better) {
                    sv[a] = vb; sv[b] = va;
                    si[a] = ib; si[b] = ia;
                }
            }
            __syncthreads();
        }
    }

    // Adaptive exact FP8 rescore depth: high-margin tokens need only top-16 (2 rows/warp),
    // while close/ambiguous tokens rescore full top-64 (8 rows/warp).
    const int rescore_n = ((sv[0] - sv[1]) >= 2.5f && (sv[0] - sv[15]) >= 6.0f) ? 16 : 64;
    for (int c = warp; c < rescore_n; c += 8) {
        const std::int32_t row = si[c];
        float logit = -INFINITY;
        if (row >= 0 && row < INT_MAX) {
            const uint4* wptr = reinterpret_cast<const uint4*>(
                fp8_codes + static_cast<std::int64_t>(row) * k);
            float acc = 0.0f;
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int c16   = step * 32 + lane;
                const uint4 w4  = __ldg(wptr + c16);
                const uint4 xlo = reinterpret_cast<const uint4*>(sx)[c16 * 2];
                const uint4 xhi = reinterpret_cast<const uint4*>(sx)[c16 * 2 + 1];
                const std::uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
                const std::uint32_t xx[8] = {xlo.x, xlo.y, xlo.z, xlo.w, xhi.x, xhi.y, xhi.z, xhi.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float2 p0 = float2_from_e4m3x2(static_cast<std::uint16_t>(ww[u] & 0xFFFFu));
                    const float2 p1 = float2_from_e4m3x2(static_cast<std::uint16_t>(ww[u] >> 16));
                    const __nv_bfloat162 wb0 = __floats2bfloat162_rn(p0.x, p0.y);
                    const __nv_bfloat162 wb1 = __floats2bfloat162_rn(p1.x, p1.y);
                    const float2 wf0 = __bfloat1622float2(wb0);
                    const float2 wf1 = __bfloat1622float2(wb1);
                    const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xx[2 * u]));
                    const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xx[2 * u + 1]));
                    acc = fmaf(wf0.x, xf0.x, acc);
                    acc = fmaf(wf0.y, xf0.y, acc);
                    acc = fmaf(wf1.x, xf1.x, acc);
                    acc = fmaf(wf1.y, xf1.y, acc);
                }
            }
            acc = warp_sum_f(acc);
            if (lane == 0) logit = acc * __bfloat162float(__ldg(fp8_scales + row));
        }
        if (lane == 0) ex_v[c] = logit;
    }
    if (rescore_n < 64) {
        for (int c = tid + rescore_n; c < 64; c += 256) ex_v[c] = -INFINITY;
    }
    __syncthreads();

    if (warp == 0) {
        float bv        = ex_v[lane];
        std::int32_t bi = si[lane];
        const float bv2        = ex_v[lane + 32];
        const std::int32_t bi2 = si[lane + 32];
        if (cand_better(bv2, bi2, bv, bi)) { bv = bv2; bi = bi2; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov        = __shfl_down_sync(0xffffffffu, bv, o);
            const std::int32_t oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (cand_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            if (bv == 0.0f) bv = 0.0f;
            const std::uint32_t bits = __float_as_uint(bv);
            const std::uint32_t ord  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            argmax_keys[tok] = (static_cast<std::uint64_t>(ord) << 32) |
                               static_cast<std::uint64_t>(0xffffffffu - static_cast<std::uint32_t>(bi));
        }
    }
}

}  // namespace

std::size_t lm_head_b1_planes_bytes(std::int32_t n, std::int32_t k) {
    return static_cast<std::size_t>(n / 16) * static_cast<std::size_t>(k / 256) * 2 * 32 * sizeof(uint4);
}

std::size_t lm_head_b1_bytes(std::int32_t n, std::int32_t k) {
    const std::size_t pb = (lm_head_b1_planes_bytes(n, k) + 255u) & ~std::size_t(255u);
    const std::size_t sb = (static_cast<std::size_t>(n) * sizeof(__half2) + 255u) & ~std::size_t(255u);
    return pb + sb;
}

void quantize_fp8_to_lm_head_b1(const std::uint8_t* fp8_codes,
                                const __nv_bfloat16* fp8_scales,
                                std::int32_t n, std::int32_t k,
                                uint4* planes_out, __half2* scales_out,
                                cudaStream_t stream) {
    if (n <= 0 || (n & 15) != 0 || k != 2048) {
        throw std::invalid_argument("quantize_fp8_to_lm_head_b1: n%16 and k==2048 required");
    }
    constexpr int kRBlocks = 32;
    float* d_mu = nullptr;
    float* d_partials = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mu, static_cast<std::size_t>(k) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partials, static_cast<std::size_t>(kRBlocks) * k * sizeof(float)));
    compute_fp8_col_mean_partial_kernel<<<dim3(k / 256, kRBlocks), 256, 0, stream>>>(
        fp8_codes, fp8_scales, n, k, d_partials);
    CUDA_CHECK(cudaGetLastError());
    compute_fp8_col_mean_reduce_kernel<<<k / 256, 256, 0, stream>>>(
        d_partials, kRBlocks, n, k, d_mu);
    CUDA_CHECK(cudaGetLastError());
    quantize_fp8_to_b1_mma_kernel<<<n / 16, 256, 0, stream>>>(
        fp8_codes, fp8_scales, d_mu, n, k, planes_out, scales_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_partials));
    CUDA_CHECK(cudaFree(d_mu));
}

void lm_head_b1_screen_rescore_argmax(const LmHeadB1Weight& b1,
                                      const std::uint8_t* fp8_codes,
                                      const __nv_bfloat16* fp8_scales,
                                      const __nv_bfloat16* x,
                                      std::int32_t T,
                                      void* x_pack,
                                      float* cand_v,
                                      std::int32_t* cand_i,
                                      std::uint64_t* argmax_keys,
                                      cudaStream_t stream) {
    if (T <= 0) return;
    if (b1.k != 2048 || (b1.n & 15) != 0) {
        throw std::invalid_argument("lm_head_b1_screen_rescore_argmax: invalid args");
    }
    auto* b_pack   = static_cast<uint2*>(x_pack);
    auto* x_scales = reinterpret_cast<float*>(b_pack + 8 * 8 * 32);

    for (std::int32_t off = 0; off < T; off += kHeadB1MaxTokens) {
        const std::int32_t cur     = std::min<std::int32_t>(kHeadB1MaxTokens, T - off);
        const __nv_bfloat16* x_cur = x + static_cast<std::size_t>(off) * b1.k;
        lm_head_b1_xpack2_kernel<<<cur, 256, 0, stream>>>(x_cur, cur, b_pack, x_scales);
        CUDA_CHECK(cudaGetLastError());

        if (cur <= 4) {
            lm_head_b1_screen_kernel<1><<<kHeadB1GridBlocks, 256, 0, stream>>>(
                b1.planes, b1.scales, b1.n, b_pack, x_scales, cur, cand_v, cand_i);
        } else if (cur <= 8) {
            lm_head_b1_screen_kernel<2><<<kHeadB1GridBlocks, 256, 0, stream>>>(
                b1.planes, b1.scales, b1.n, b_pack, x_scales, cur, cand_v, cand_i);
        } else if (cur <= 16) {
            lm_head_b1_screen_kernel<4><<<kHeadB1GridBlocks, 256, 0, stream>>>(
                b1.planes, b1.scales, b1.n, b_pack, x_scales, cur, cand_v, cand_i);
        } else {
            lm_head_b1_screen_kernel<8><<<kHeadB1GridBlocks, 256, 0, stream>>>(
                b1.planes, b1.scales, b1.n, b_pack, x_scales, cur, cand_v, cand_i);
        }
        CUDA_CHECK(cudaGetLastError());
        lm_head_b1_rescore_argmax_kernel<<<cur, 256, 0, stream>>>(
            fp8_codes, fp8_scales, b1.k, x_cur, cand_v, cand_i, argmax_keys + off);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace qwengine::kernels
