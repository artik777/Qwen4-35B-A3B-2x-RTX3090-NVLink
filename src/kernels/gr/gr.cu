#include "kernels/gr/gr.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/hadamard.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#ifndef QWENGINE_ENABLE_SM90_FEATURES
#define QWENGINE_ENABLE_SM90_FEATURES 1
#endif
#ifndef QWENGINE_HAS_PRE_SM90
#define QWENGINE_HAS_PRE_SM90 0
#endif

#if QWENGINE_ENABLE_SM90_FEATURES
#include <cooperative_groups.h>
#endif
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kHidden  = dims::kHidden;   // 2560
constexpr int kStreams = dims::kStreams;  // 4
constexpr int kWidth   = kHidden * kStreams;
constexpr int kVector  = 8;                     // dims per thread per stream
constexpr int kThreads = kHidden / kVector;     // 320
constexpr int kWarps   = kThreads / 32;         // 10
static_assert(kHidden % (kVector * 32) == 0);

// Sums four per-thread values over the CTA; every thread receives the totals (bit-exact via warp_sum4).
template <bool SyncAfter = true>
__device__ __forceinline__ float4 block_sum4(float4 v, float4* scratch) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const float w  = warp_sum4(v.x, v.y, v.z, v.w, lane);
    if (lane == 0) scratch[warp].x = w;
    if (lane == 8) scratch[warp].y = w;
    if (lane == 16) scratch[warp].z = w;
    if (lane == 24) scratch[warp].w = w;
    __syncthreads();
    float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int i = 0; i < kWarps; ++i) {
        const float4 s = scratch[i];
        total.x += s.x;
        total.y += s.y;
        total.z += s.z;
        total.w += s.w;
    }
    if constexpr (SyncAfter) __syncthreads();
    return total;
}

template <bool Inject>
__global__ __launch_bounds__(kThreads) void gr_norm_kernel(const float* __restrict__ x,
                                                           const float* __restrict__ hc_norm,
                                                           const __nv_bfloat16* __restrict__ inject,
                                                           __nv_bfloat16* __restrict__ xn,
                                                           float* __restrict__ inj) {
    __shared__ float4 scratch[kWarps];
    pdl_wait();
    pdl_trigger();
    const int token = static_cast<int>(blockIdx.x);
    const int d0    = static_cast<int>(threadIdx.x) * kVector;
    const float* xt = pdl_coherent(x) + static_cast<std::int64_t>(token) * kWidth;

    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();
    float v[kStreams][kVector];
    float ss[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const uint4 au = l2::ld_stream<l2::Evict::first>(xt + s * kHidden + d0, pol_first);
        const uint4 bu = l2::ld_stream<l2::Evict::first>(xt + s * kHidden + d0 + 4, pol_first);
        const float4 a = *reinterpret_cast<const float4*>(&au);
        const float4 b = *reinterpret_cast<const float4*>(&bu);
        v[s][0] = a.x, v[s][1] = a.y, v[s][2] = a.z, v[s][3] = a.w;
        v[s][4] = b.x, v[s][5] = b.y, v[s][6] = b.z, v[s][7] = b.w;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < kVector; ++i) acc = fmaf(v[s][i], v[s][i], acc);
        ss[s] = acc;
    }
    const float4 sums = block_sum4(make_float4(ss[0], ss[1], ss[2], ss[3]), scratch);
    const float rs[kStreams] = {rsqrtf(sums.x / kHidden + dims::kRmsEps),
                                rsqrtf(sums.y / kHidden + dims::kRmsEps),
                                rsqrtf(sums.z / kHidden + dims::kRmsEps),
                                rsqrtf(sums.w / kHidden + dims::kRmsEps)};

    __nv_bfloat16* xnt = xn + static_cast<std::int64_t>(token) * kWidth;
    float rounded[kStreams][kVector];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float4 ha = load_vec<float4>(hc_norm + s * kHidden + d0);
        const float4 hb = load_vec<float4>(hc_norm + s * kHidden + d0 + 4);
        const float h[kVector] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
        std::uint32_t packed[kVector / 2];
#pragma unroll
        for (int i = 0; i < kVector; i += 2) {
            const __nv_bfloat16 lo = __float2bfloat16_rn(v[s][i] * rs[s] * h[i]);
            const __nv_bfloat16 hi = __float2bfloat16_rn(v[s][i + 1] * rs[s] * h[i + 1]);
            rounded[s][i]          = __bfloat162float(lo);
            rounded[s][i + 1]      = __bfloat162float(hi);
            packed[i / 2] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                            (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
        }
        store_vec(xnt + s * kHidden + d0, make_uint4(packed[0], packed[1], packed[2], packed[3]));
    }

    if constexpr (Inject) {
        float dot[kStreams] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int r = 0; r < kStreams; ++r) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const uint4 w = load_vec<uint4>(inject + static_cast<std::int64_t>(r) * kWidth +
                                                s * kHidden + d0);
                const float2 w0 = bf16x2_bits_to_float2(w.x);
                const float2 w1 = bf16x2_bits_to_float2(w.y);
                const float2 w2 = bf16x2_bits_to_float2(w.z);
                const float2 w3 = bf16x2_bits_to_float2(w.w);
                const float wf[kVector] = {w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y};
#pragma unroll
                for (int i = 0; i < kVector; ++i) dot[r] = fmaf(wf[i], rounded[s][i], dot[r]);
            }
        }
        const float4 total = block_sum4<false>(make_float4(dot[0], dot[1], dot[2], dot[3]), scratch);
        if (threadIdx.x == 0) {
            store_vec(inj + static_cast<std::int64_t>(token) * kStreams,
                      make_float4(2.f * sigmoid(total.x * 0.25f), 2.f * sigmoid(total.y * 0.25f),
                                  2.f * sigmoid(total.z * 0.25f), 2.f * sigmoid(total.w * 0.25f)));
        }
    }
}

// ------------------------------------------------------------------ fused norm + GR down
#if QWENGINE_ENABLE_SM90_FEATURES
namespace cg = cooperative_groups;
#endif

constexpr int kDownRows      = dims::kGrLowRank;        // 256
constexpr int kRLd           = dims::kGrLowRankPadded;  // 256
constexpr int kFuseWarps     = dims::kHidden / 256;     // 8 K sub-slices of 256 inside a stream
constexpr int kFuseThreads   = kFuseWarps * 32;         // 256
constexpr int kFuseValues    = 8;                       // per lane: one 8-byte FP8 code pack
constexpr int kFuseSlice     = 32 * kFuseValues;        // 256 values per warp
#if QWENGINE_ENABLE_SM90_FEATURES
constexpr int kFuseRows      = 8;                       // default down rows per cluster
constexpr int kFuseChunk     = 4;                   // max tokens per register chunk
[[maybe_unused]] constexpr int kFuseMaxTokens = kGrNormDownMaxTokens;
#endif
static_assert(kFuseWarps * kFuseSlice == kHidden);

__device__ __forceinline__ uint2 load_codes_cg(const std::uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.cg.L2::256B.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

// E4M3 x8 (little-endian bytes) -> FP32, exact.
__device__ __forceinline__ void decode_e4m3x8(uint2 q, float (&w)[kFuseValues]) {
    const float4 a = float4_from_e4m3x4(q.x);
    const float4 b = float4_from_e4m3x4(q.y);
    w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w;
    w[4] = b.x, w[5] = b.y, w[6] = b.z, w[7] = b.w;
}

__device__ __forceinline__ void decode_s8x8(uint2 q, float (&w)[kFuseValues]) {
    const std::uint32_t words[2] = {q.x, q.y};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const std::uint32_t u = words[i];
        w[4 * i + 0] = __int2float_rn(static_cast<std::int8_t>(u & 0xffu));
        w[4 * i + 1] = __int2float_rn(static_cast<std::int8_t>((u >> 8) & 0xffu));
        w[4 * i + 2] = __int2float_rn(static_cast<std::int8_t>((u >> 16) & 0xffu));
        w[4 * i + 3] = __int2float_rn(static_cast<std::int8_t>((u >> 24) & 0xffu));
    }
}

__device__ __forceinline__ void load_f32x8(const float* p, float (&v)[kFuseValues]) {
    const float4 a = load_vec<float4>(p), b = load_vec<float4>(p + 4);
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

#if QWENGINE_ENABLE_SM90_FEATURES
// Lane dot of eight weights with eight BF16-rounded FP32 activations.
[[maybe_unused]] __device__ __forceinline__ float dot8_f32(const float (&w)[kFuseValues],
                                          const float (&x)[kFuseValues]) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < kFuseValues; ++i) a = fmaf(w[i], x[i], a);
    return a;
}
#endif

// Lane dot of eight weights with eight packed BF16 activations.
__device__ __forceinline__ float dot8(const float (&w)[kFuseValues], const uint4& xb) {
    const std::uint32_t words[4] = {xb.x, xb.y, xb.z, xb.w};
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = bf16x2_bits_to_float2(words[i]);
        a = fmaf(w[2 * i], f.x, a);
        a = fmaf(w[2 * i + 1], f.y, a);
    }
    return a;
}

#if QWENGINE_ENABLE_SM90_FEATURES
// Cluster rank s = stream s. Warp w / lane l own the eight values at s*2048 + w*256 + l*8 of every
// row; every lane keeps the FuseRows rows' code packs in registers for all tokens.
template <bool Inject, int Chunk, int FuseRows = kFuseRows, bool Exact = (Chunk < kFuseChunk), bool Int8 = false, bool H64 = false>
__global__ void
#if !QWENGINE_HAS_PRE_SM90
__cluster_dims__(4, 1, 1)
#endif
__launch_bounds__(kFuseThreads)
gr_norm_down_kernel(const float* __restrict__ x, int tokens, const float* __restrict__ hc_norm,
                    const __nv_bfloat16* __restrict__ inject, const std::uint8_t* __restrict__ codes,
                    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ xn,
                    float* __restrict__ inj, __nv_bfloat16* __restrict__ r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    static_cast<void>(x);
    static_cast<void>(tokens);
    static_cast<void>(hc_norm);
    static_cast<void>(inject);
    static_cast<void>(codes);
    static_cast<void>(scales);
    static_cast<void>(xn);
    static_cast<void>(inj);
    static_cast<void>(r);
    __trap();
#else
    if constexpr (Exact) tokens = Chunk;
    cg::cluster_group cluster = cg::this_cluster();
    const int s      = static_cast<int>(cluster.block_rank());
    const int group  = static_cast<int>(blockIdx.x) / 4;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int d0     = warp * kFuseSlice + lane * kFuseValues;  // offset inside stream s
    const int k0     = s * kHidden + d0;                         // offset inside a 10240 row
    const bool has_inject    = Inject && (group < 4);  // clusters 0..3 each handle 1 inject row
    constexpr int kRowsAll   = FuseRows + (Inject ? 1 : 0);
    constexpr int kScratchTokens = Exact ? Chunk : kFuseMaxTokens;
    auto writes_xn_token = [&](int t) -> bool {
        return Inject ? (group == 4 + (t & 3)) : (group == (t & 3));
    };

    __shared__ float s_ss[kFuseWarps][kScratchTokens];
    __shared__ float s_part[kFuseWarps][kRowsAll][Chunk];
    __shared__ float s_cta[4][kRowsAll][kScratchTokens];  // rank 0 only: stream partials

    // Every CTA writes its partials into rank 0's shared memory, which therefore must be running:
    // arrive now, wait right before the first remote store (normally long satisfied by then).
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");

    // Weights first: they do not depend on X (and are requested before pdl_wait()), as are the
    // single inject row on clusters 0..3 and the row scales of the epilogue (rank 0, thread i <
    // FuseRows * tokens finishes row i / tokens).
    uint2 wq[FuseRows];
#pragma unroll
    for (int j = 0; j < FuseRows; ++j)
        wq[j] = load_codes_cg(codes + static_cast<std::int64_t>(group * FuseRows + j) * kWidth + k0);
    float h[kFuseValues];
    load_f32x8(hc_norm + k0, h);
    uint4 iw = {};
    if (has_inject) {
        iw = load_vec<uint4>(inject + static_cast<std::int64_t>(group) * kWidth + k0);
    }
    static_assert(FuseRows * kFuseMaxTokens <= kFuseThreads, "one epilogue item per thread");
    const float row_scale =
        (s == 0) ? __bfloat162float(
                       scales[group * FuseRows + min(static_cast<int>(threadIdx.x) / tokens, FuseRows - 1)])
                 : 0.f;
    pdl_wait();
    // Trigger gr_up right after our predecessor finishes so gr_up prefetches over Pass 1+2 without
    // 3-way co-scheduling against moe_down / outproj.
    pdl_trigger();

    // Pass 1: per-token sum of squares of stream s (lane chain, warp butterfly, warps in order).
    // For Chunk <= 5, all tokens fit in float xv[Chunk][8] registers for pass 2; for Chunk >= 6,
    // keep tokens 0..3 in xv[4][8] and pack all Chunk normalized tokens into uint4 xb[Chunk]
    // (32 regs for Chunk=8 instead of 64) so FuseRows=8 runs at half the clusters and L2 X traffic.
    constexpr bool kPackExact = Exact && (Chunk >= 6);
    constexpr int kXvSlots    = kPackExact ? 4 : Chunk;
    float xv[kXvSlots][kFuseValues];
    const float* const xs = pdl_coherent(x);
    auto x_at = [&](int t) {
        return xs + (static_cast<std::int64_t>(t) * kStreams + s) * kHidden + d0;
    };
    auto lane_ss = [&](const float (&v)[kFuseValues]) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < kFuseValues; ++i) ss = fmaf(v[i], v[i], ss);
        return ss;
    };
    auto sum_squares = [&](int t, const float (&v)[kFuseValues]) {
        const float ss = warp_sum(lane_ss(v));
        if (lane == 0) s_ss[warp][t] = ss;
    };
#pragma unroll
    for (int u = 0; u < kXvSlots; ++u) {
        if (Exact || u < tokens) load_f32x8(x_at(u), xv[u]);
    }
    if constexpr (Chunk >= 3 && Chunk <= 8) {
        float ss4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int u = 0; u < (Chunk < 4 ? Chunk : 4); ++u)
            ss4[u] = (Exact || u < tokens) ? lane_ss(xv[u]) : 0.f;
        const float s4 = warp_sum4(ss4[0], ss4[1], ss4[2], ss4[3], lane);
        if ((lane & 7) == 0 && (lane >> 3) < tokens) s_ss[warp][lane >> 3] = s4;
        if constexpr (Chunk == 5) {
            if (Exact || 4 < tokens) sum_squares(4, xv[4]);
        } else if constexpr (Chunk >= 6) {
            float ss8[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int u = 4; u < Chunk; ++u) {
                float v[kFuseValues];
                load_f32x8(x_at(u), v);
                ss8[u - 4] = lane_ss(v);
            }
            const float s8 = warp_sum4(ss8[0], ss8[1], ss8[2], ss8[3], lane);
            if ((lane & 7) == 0 && (4 + (lane >> 3)) < tokens) s_ss[warp][4 + (lane >> 3)] = s8;
        }
    } else {
#pragma unroll
        for (int u = 0; u < Chunk; ++u) {
            if (Exact || u < tokens) sum_squares(u, xv[u]);
        }
    }
    if constexpr (!Exact) {
        for (int t = Chunk; t < tokens; ++t) {
            float v[kFuseValues];
            load_f32x8(x_at(t), v);
            sum_squares(t, v);
        }
    }
    __syncthreads();

    if constexpr (kPackExact) {
        // Exact packed-BF16 fast path for T=6..8 with FuseRows=8: pack normalized BF16 into
        // uint4 xb[Chunk] (32 regs for T=8), letting h[] and xv[] die before the 8-row dot loop.
        uint4 xb[Chunk];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][u];
            const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
            std::uint32_t packed[kFuseValues / 2];
#pragma unroll
            for (int i = 0; i < kFuseValues; i += 2) {
                packed[i / 2] = pack_bf16x2(xv[u][i] * rs * h[i], xv[u][i + 1] * rs * h[i + 1]);
            }
            xb[u] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            if (writes_xn_token(u)) store_vec(xn + static_cast<std::int64_t>(u) * kWidth + k0, xb[u]);
        }
#pragma unroll
        for (int u = 4; u < Chunk; ++u) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][u];
            const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
            float v[kFuseValues];
            load_f32x8(x_at(u), v);
            std::uint32_t packed[kFuseValues / 2];
#pragma unroll
            for (int i = 0; i < kFuseValues; i += 2) {
                packed[i / 2] = pack_bf16x2(v[i] * rs * h[i], v[i + 1] * rs * h[i + 1]);
            }
            xb[u] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            if (writes_xn_token(u)) store_vec(xn + static_cast<std::int64_t>(u) * kWidth + k0, xb[u]);
        }
#pragma unroll
        for (int j = 0; j < FuseRows; ++j) {
            float w[kFuseValues];
            if constexpr (Int8) { decode_s8x8(wq[j], w); if constexpr (H64) h64_inplace<8>(w, lane); } else { decode_e4m3x8(wq[j], w); }
            float a[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
            const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
            if ((lane & 7) == 0) s_part[warp][j][lane >> 3] = s4;
            const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                       Chunk >= 8 ? a[7] : 0.f, lane);
            if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                s_part[warp][j][4 + (lane >> 3)] = s8;
        }
        if (has_inject) {
            const std::uint32_t words[4] = {iw.x, iw.y, iw.z, iw.w};
            float w[kFuseValues];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = bf16x2_bits_to_float2(words[i]);
                w[2 * i] = f.x, w[2 * i + 1] = f.y;
            }
            float a[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
            const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
            if ((lane & 7) == 0) s_part[warp][FuseRows][lane >> 3] = s4;
            const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                       Chunk >= 8 ? a[7] : 0.f, lane);
            if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                s_part[warp][FuseRows][4 + (lane >> 3)] = s8;
        }
        __syncthreads();
        const int rows_here = has_inject ? kRowsAll : FuseRows;
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        if (static_cast<int>(threadIdx.x) < rows_here * Chunk) {
            const int j = static_cast<int>(threadIdx.x) / Chunk;
            const int u = static_cast<int>(threadIdx.x) % Chunk;
            float v     = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) v += s_part[w][j][u];
            *cluster.map_shared_rank(&s_cta[s][j][u], 0) = v;
        }
    } else if constexpr (Exact) {
        // Exact single-chunk fast path: overwrite xv[u] in-place with BF16-rounded floats so h[]
        // dies immediately and dot8_f32 avoids repeated BF16 unpack instructions across FuseRows.
#pragma unroll
        for (int u = 0; u < Chunk; ++u) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][u];
            const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
            std::uint32_t packed[kFuseValues / 2];
#pragma unroll
            for (int i = 0; i < kFuseValues; i += 2) {
                const std::uint32_t p2 = pack_bf16x2(xv[u][i] * rs * h[i], xv[u][i + 1] * rs * h[i + 1]);
                packed[i / 2]          = p2;
                const float2 f         = bf16x2_bits_to_float2(p2);
                xv[u][i]               = f.x;
                xv[u][i + 1]           = f.y;
            }
            if (writes_xn_token(u)) {
                store_vec(xn + static_cast<std::int64_t>(u) * kWidth + k0,
                          make_uint4(packed[0], packed[1], packed[2], packed[3]));
            }
        }
#pragma unroll
        for (int j = 0; j < FuseRows; ++j) {
            float w[kFuseValues];
            if constexpr (Int8) { decode_s8x8(wq[j], w); if constexpr (H64) h64_inplace<8>(w, lane); } else { decode_e4m3x8(wq[j], w); }
            float a[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) a[u] = dot8_f32(w, xv[u]);
            if constexpr (Chunk >= 3 && Chunk <= 8) {
                const float s4 = warp_sum4(a[0], a[1], a[2], Chunk >= 4 ? a[3] : 0.f, lane);
                if ((lane & 7) == 0 && (lane >> 3) < (Chunk < 4 ? Chunk : 4))
                    s_part[warp][j][lane >> 3] = s4;
                if constexpr (Chunk == 5) {
                    const float s5 = warp_sum(a[4]);
                    if (lane == 0) s_part[warp][j][4] = s5;
                } else if constexpr (Chunk >= 6) {
                    const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                               Chunk >= 8 ? a[7] : 0.f, lane);
                    if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                        s_part[warp][j][4 + (lane >> 3)] = s8;
                }
            } else if constexpr (Chunk == 2) {
                const float s2 = warp_sum2(a[0], a[1], lane);
                if ((lane & 15) == 0) s_part[warp][j][lane >> 4] = s2;
            } else {
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = warp_sum(a[u]);
                if (lane == 0) {
#pragma unroll
                    for (int u = 0; u < Chunk; ++u) s_part[warp][j][u] = a[u];
                }
            }
        }
        if (has_inject) {
            const std::uint32_t words[4] = {iw.x, iw.y, iw.z, iw.w};
            float w[kFuseValues];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = bf16x2_bits_to_float2(words[i]);
                w[2 * i] = f.x, w[2 * i + 1] = f.y;
            }
            float a[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) a[u] = dot8_f32(w, xv[u]);
            if constexpr (Chunk >= 3 && Chunk <= 8) {
                const float s4 = warp_sum4(a[0], a[1], a[2], Chunk >= 4 ? a[3] : 0.f, lane);
                if ((lane & 7) == 0 && (lane >> 3) < (Chunk < 4 ? Chunk : 4))
                    s_part[warp][FuseRows][lane >> 3] = s4;
                if constexpr (Chunk == 5) {
                    const float s5 = warp_sum(a[4]);
                    if (lane == 0) s_part[warp][FuseRows][4] = s5;
                } else if constexpr (Chunk >= 6) {
                    const float s8 = warp_sum4(a[4], a[5], Chunk >= 7 ? a[6] : 0.f,
                                               Chunk >= 8 ? a[7] : 0.f, lane);
                    if ((lane & 7) == 0 && (4 + (lane >> 3)) < Chunk)
                        s_part[warp][FuseRows][4 + (lane >> 3)] = s8;
                }
            } else if constexpr (Chunk == 2) {
                const float s2 = warp_sum2(a[0], a[1], lane);
                if ((lane & 15) == 0) s_part[warp][FuseRows][lane >> 4] = s2;
            } else {
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = warp_sum(a[u]);
                if (lane == 0) {
#pragma unroll
                    for (int u = 0; u < Chunk; ++u) s_part[warp][FuseRows][u] = a[u];
                }
            }
        }
        __syncthreads();
        const int rows_here = has_inject ? kRowsAll : FuseRows;
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        if (static_cast<int>(threadIdx.x) < rows_here * Chunk) {
            const int j = static_cast<int>(threadIdx.x) / Chunk;
            const int u = static_cast<int>(threadIdx.x) % Chunk;
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) v += s_part[w][j][u];
            *cluster.map_shared_rank(&s_cta[s][j][u], 0) = v;
        }
    } else {
        // Multi-chunk path for tokens in [5, 16].
        for (int t0 = 0; t0 < tokens; t0 += Chunk) {
            const int nt = min(Chunk, tokens - t0);
            uint4 xb[Chunk];
#pragma unroll
            for (int u = 0; u < Chunk; ++u) {
                xb[u] = make_uint4(0, 0, 0, 0);
                if (u >= nt) continue;
                const int t = t0 + u;
                float sum = 0.f;
#pragma unroll
                for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[w][t];
                const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
                float v[kFuseValues];
                if (t0 == 0) {
#pragma unroll
                    for (int i = 0; i < kFuseValues; ++i) v[i] = xv[u][i];
                } else {
                    load_f32x8(x_at(t), v);
                }
                std::uint32_t packed[kFuseValues / 2];
#pragma unroll
                for (int i = 0; i < kFuseValues; i += 2) {
                    packed[i / 2] = pack_bf16x2(v[i] * rs * h[i], v[i + 1] * rs * h[i + 1]);
                }
                xb[u] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                if (writes_xn_token(t)) store_vec(xn + static_cast<std::int64_t>(t) * kWidth + k0, xb[u]);
            }
#pragma unroll
            for (int j = 0; j < FuseRows; ++j) {
                float w[kFuseValues];
                if constexpr (Int8) { decode_s8x8(wq[j], w); if constexpr (H64) h64_inplace<8>(w, lane); } else { decode_e4m3x8(wq[j], w); }
                float a[Chunk];
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
                const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
                if ((lane & 7) == 0) s_part[warp][j][lane >> 3] = s4;
            }
            if (has_inject) {
                const std::uint32_t words[4] = {iw.x, iw.y, iw.z, iw.w};
                float w[kFuseValues];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = bf16x2_bits_to_float2(words[i]);
                    w[2 * i] = f.x, w[2 * i + 1] = f.y;
                }
                float a[Chunk];
#pragma unroll
                for (int u = 0; u < Chunk; ++u) a[u] = dot8(w, xb[u]);
                const float s4 = warp_sum4(a[0], a[1], a[2], a[3], lane);
                if ((lane & 7) == 0) s_part[warp][FuseRows][lane >> 3] = s4;
            }
            __syncthreads();
            const int rows_here = has_inject ? kRowsAll : FuseRows;
            if (t0 == 0) asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
            if (static_cast<int>(threadIdx.x) < rows_here * Chunk) {
                const int j = static_cast<int>(threadIdx.x) / Chunk;
                const int u = static_cast<int>(threadIdx.x) % Chunk;
                if (u < nt) {
                    float v = 0.f;
#pragma unroll
                    for (int w = 0; w < kFuseWarps; ++w) v += s_part[w][j][u];
                    *cluster.map_shared_rank(&s_cta[s][j][t0 + u], 0) = v;
                }
            }
            __syncthreads();
        }
    }

    // Rank 0 sums the four stream partials (streams in order) and runs the epilogues; the other
    // CTAs may exit once their stores are released.
    cluster.sync();
    if (s != 0) return;
    for (int i = static_cast<int>(threadIdx.x); i < FuseRows * tokens; i += kFuseThreads) {
        const int j = i / tokens, t = i % tokens;
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) v += s_cta[q][j][t];
        const int row = group * FuseRows + j;
        v *= row_scale;
        r[static_cast<std::int64_t>(t) * kRLd + row] = __float2bfloat16_rn(silu(v * 0.25f));
    }
    if (has_inject) {
        for (int t = static_cast<int>(threadIdx.x); t < tokens; t += kFuseThreads) {
            float v = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) v += s_cta[c][FuseRows][t];
            inj[static_cast<std::int64_t>(t) * kStreams + group] = 2.f * sigmoid(v * 0.25f);
        }
    }
#endif
}
#endif // QWENGINE_ENABLE_SM90_FEATURES

// Single-CTA fused norm + GR down for pre-Hopper GPUs (Ampere sm_86, Ada sm_89): no thread-block
// clusters or distributed shared memory. Each CTA owns CtaRows output rows and loops across all 4
// streams in chunks of up to CtaChunk tokens; CTA 0 also writes Xn and reduces inj.
// Specializing CtaChunk=1 for T=1 cuts register pressure >2x (zero stack spills, higher occupancy).
template <bool Inject, int CtaRows, int CtaChunk, bool Int8 = false, bool H64 = false>
__global__ void __launch_bounds__(kFuseThreads)
gr_norm_down_cta_kernel(const float* __restrict__ x, int tokens, const float* __restrict__ hc_norm,
                        const __nv_bfloat16* __restrict__ inject,
                        const std::uint8_t* __restrict__ codes,
                        const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ xn,
                        float* __restrict__ inj, __nv_bfloat16* __restrict__ r) {
    static_assert(kDownRows % CtaRows == 0);
    static_assert(CtaChunk == 1 || CtaChunk == 2 || CtaChunk == 4);
    if constexpr (CtaChunk == 1) tokens = 1;
    const int group  = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int d0     = warp * kFuseSlice + lane * kFuseValues;
    const bool owner = group == 0;
    constexpr int kRowsAll = CtaRows + 4;

    __shared__ float s_ss[2][kFuseWarps][CtaChunk];
    __shared__ float s_part[kFuseWarps][kRowsAll][CtaChunk];

    float row_scales[CtaRows];
#pragma unroll
    for (int j = 0; j < CtaRows; ++j) {
        row_scales[j] = __bfloat162float(scales[group * CtaRows + j]);
    }

    for (int t0 = 0; t0 < tokens; t0 += CtaChunk) {
        const int nt = (CtaChunk == 1) ? 1 : min(CtaChunk, tokens - t0);
        float acc[CtaRows][CtaChunk];
#pragma unroll
        for (int j = 0; j < CtaRows; ++j) {
#pragma unroll
            for (int u = 0; u < CtaChunk; ++u) acc[j][u] = 0.f;
        }
        float iacc[4][CtaChunk];
        if constexpr (Inject) {
            if (owner) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
#pragma unroll
                    for (int u = 0; u < CtaChunk; ++u) iacc[q][u] = 0.f;
                }
            }
        }

#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int ss_buf = s & 1;
            const int k0 = s * kHidden + d0;
            float xv[CtaChunk][kFuseValues];
            if constexpr (CtaChunk == 1) {
                load_f32x8(x + static_cast<std::int64_t>(s) * kHidden + d0, xv[0]);
                float sum_sq = 0.f;
#pragma unroll
                for (int i = 0; i < kFuseValues; ++i) sum_sq = fmaf(xv[0][i], xv[0][i], sum_sq);
                const float ws = warp_sum(sum_sq);
                if (lane == 0) s_ss[ss_buf][warp][0] = ws;
            } else {
                float ss4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int u = 0; u < CtaChunk; ++u) {
                    if (u < nt) {
                        load_f32x8(
                            x + (static_cast<std::int64_t>(t0 + u) * kStreams + s) * kHidden + d0,
                            xv[u]);
                        float sum_sq = 0.f;
#pragma unroll
                        for (int i = 0; i < kFuseValues; ++i) {
                            sum_sq = fmaf(xv[u][i], xv[u][i], sum_sq);
                        }
                        ss4[u] = sum_sq;
                    }
                }
                const float s4 = warp_sum4(ss4[0], ss4[1], ss4[2], ss4[3], lane);
                if ((lane & 7) == 0 && (lane >> 3) < nt) s_ss[ss_buf][warp][lane >> 3] = s4;
            }
            __syncthreads();

            float h[kFuseValues];
            load_f32x8(hc_norm + k0, h);

            uint4 xb[CtaChunk];
#pragma unroll
            for (int u = 0; u < CtaChunk; ++u) {
                if (CtaChunk == 1 || u < nt) {
                    float sum = 0.f;
#pragma unroll
                    for (int w = 0; w < kFuseWarps; ++w) sum += s_ss[ss_buf][w][u];
                    const float rs = rsqrtf(sum / kHidden + dims::kRmsEps);
                    std::uint32_t packed[kFuseValues / 2];
#pragma unroll
                    for (int i = 0; i < kFuseValues; i += 2) {
                        packed[i / 2] =
                            pack_bf16x2(xv[u][i] * rs * h[i], xv[u][i + 1] * rs * h[i + 1]);
                    }
                    xb[u] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                    if (owner) {
                        store_vec(xn + (static_cast<std::int64_t>(t0 + u) * kStreams + s) * kHidden + d0,
                                  xb[u]);
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < CtaRows; ++j) {
                const uint2 wq = load_codes_cg(
                    codes + static_cast<std::int64_t>(group * CtaRows + j) * kWidth + k0);
                float w[kFuseValues];
                if constexpr (Int8) {
                    decode_s8x8(wq, w);
                    if constexpr (H64) h64_inplace<8>(w, lane);
                } else {
                    decode_e4m3x8(wq, w);
                }
#pragma unroll
                for (int u = 0; u < CtaChunk; ++u) {
                    if (CtaChunk == 1 || u < nt) acc[j][u] += dot8(w, xb[u]);
                }
            }

            if constexpr (Inject) {
                if (owner) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint4 iwq =
                            load_vec<uint4>(inject + static_cast<std::int64_t>(q) * kWidth + k0);
                        const std::uint32_t words[4] = {iwq.x, iwq.y, iwq.z, iwq.w};
                        float iw[kFuseValues];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 f = bf16x2_bits_to_float2(words[i]);
                            iw[2 * i] = f.x, iw[2 * i + 1] = f.y;
                        }
#pragma unroll
                        for (int u = 0; u < CtaChunk; ++u) {
                            if (CtaChunk == 1 || u < nt) iacc[q][u] += dot8(iw, xb[u]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int j = 0; j < CtaRows; ++j) {
            if constexpr (CtaChunk == 1) {
                const float r0 = warp_sum(acc[j][0]);
                if (lane == 0) s_part[warp][j][0] = r0;
            } else if constexpr (CtaChunk == 2) {
                const float r4 = warp_sum4(acc[j][0], acc[j][1], 0.f, 0.f, lane);
                if ((lane & 7) == 0 && (lane >> 3) < nt) s_part[warp][j][lane >> 3] = r4;
            } else {
                const float r4 = warp_sum4(acc[j][0], acc[j][1], acc[j][2], acc[j][3], lane);
                if ((lane & 7) == 0 && (lane >> 3) < nt) s_part[warp][j][lane >> 3] = r4;
            }
        }
        if constexpr (Inject) {
            if (owner) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if constexpr (CtaChunk == 1) {
                        const float r0 = warp_sum(iacc[q][0]);
                        if (lane == 0) s_part[warp][CtaRows + q][0] = r0;
                    } else if constexpr (CtaChunk == 2) {
                        const float r4 = warp_sum4(iacc[q][0], iacc[q][1], 0.f, 0.f, lane);
                        if ((lane & 7) == 0 && (lane >> 3) < nt) {
                            s_part[warp][CtaRows + q][lane >> 3] = r4;
                        }
                    } else {
                        const float r4 =
                            warp_sum4(iacc[q][0], iacc[q][1], iacc[q][2], iacc[q][3], lane);
                        if ((lane & 7) == 0 && (lane >> 3) < nt) {
                            s_part[warp][CtaRows + q][lane >> 3] = r4;
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (tid < CtaRows * nt) {
            const int j = (CtaChunk == 1) ? tid : (tid / nt);
            const int u = (CtaChunk == 1) ? 0 : (tid % nt);
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < kFuseWarps; ++w) v += s_part[w][j][u];
            const int row = group * CtaRows + j;
            v *= row_scales[j];
            r[static_cast<std::int64_t>(t0 + u) * kRLd + row] = __float2bfloat16_rn(silu(v * 0.25f));
        }
        if constexpr (Inject) {
            if (owner && tid < 4 * nt) {
                const int q = (CtaChunk == 1) ? tid : (tid / nt);
                const int u = (CtaChunk == 1) ? 0 : (tid % nt);
                float v = 0.f;
#pragma unroll
                for (int w = 0; w < kFuseWarps; ++w) v += s_part[w][CtaRows + q][u];
                inj[static_cast<std::int64_t>(t0 + u) * kStreams + q] = 2.f * sigmoid(v * 0.25f);
            }
        }
        if constexpr (CtaChunk > 1) {
            if (t0 + CtaChunk < tokens) __syncthreads();
        }
    }
}

// gr_norm_kernel<false> for batched verify steps with one CTA per (token, stream): the same thread
// mapping, FMA chain and reduction tree (block_sum4 keeps each component's tree whatever the others
// hold; they are zero here), so Xn is bit-identical at a quarter of the per-thread work. The
// inject projection runs in gr_down_ksplit's extra CTAs (ks_inject_token), off the critical path.
__global__ __launch_bounds__(kThreads) void gr_norm_split_kernel(const float* __restrict__ x,
                                                                 const float* __restrict__ hc_norm,
                                                                 __nv_bfloat16* __restrict__ xn) {
    __shared__ float4 scratch[kWarps];
    const int token = static_cast<int>(blockIdx.x) / kStreams;
    const int s     = static_cast<int>(blockIdx.x) % kStreams;
    const int d0    = static_cast<int>(threadIdx.x) * kVector;
    // The norm weights do not depend on the predecessor: request them before pdl_wait().
    const uint4 hau = l2::ld_stream<l2::Evict::none>(hc_norm + s * kHidden + d0, 0);
    const uint4 hbu = l2::ld_stream<l2::Evict::none>(hc_norm + s * kHidden + d0 + 4, 0);
    pdl_wait();
    pdl_trigger();

    const float* xt = pdl_coherent(x) + static_cast<std::int64_t>(token) * kWidth + s * kHidden;
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint4 au = l2::ld_stream<l2::Evict::first>(xt + d0, pol_first);
    const uint4 bu = l2::ld_stream<l2::Evict::first>(xt + d0 + 4, pol_first);
    const float4 a = *reinterpret_cast<const float4*>(&au);
    const float4 b = *reinterpret_cast<const float4*>(&bu);
    const float v[kVector] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < kVector; ++i) ss = fmaf(v[i], v[i], ss);
    const float4 sums = block_sum4<false>(make_float4(s == 0 ? ss : 0.f, s == 1 ? ss : 0.f,
                                                      s == 2 ? ss : 0.f, s == 3 ? ss : 0.f),
                                          scratch);
    const float sum = s == 0 ? sums.x : s == 1 ? sums.y : s == 2 ? sums.z : sums.w;
    const float rs  = rsqrtf(sum / kHidden + dims::kRmsEps);

    const float4 ha = *reinterpret_cast<const float4*>(&hau);
    const float4 hb = *reinterpret_cast<const float4*>(&hbu);
    const float h[kVector] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
    std::uint32_t packed[kVector / 2];
#pragma unroll
    for (int i = 0; i < kVector; i += 2) {
        const __nv_bfloat16 lo = __float2bfloat16_rn(v[i] * rs * h[i]);
        const __nv_bfloat16 hi = __float2bfloat16_rn(v[i + 1] * rs * h[i + 1]);
        packed[i / 2] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                        (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
    }
    store_vec(xn + static_cast<std::int64_t>(token) * kWidth + s * kHidden + d0,
              make_uint4(packed[0], packed[1], packed[2], packed[3]));
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15) == 0; }

} // namespace

void gr_norm(const float* X, std::int32_t tokens, const float* hc_norm,
             const __nv_bfloat16* inject, __nv_bfloat16* Xn, float* inj, cudaStream_t stream,
             bool pdl, bool split) {
    if (tokens <= 0) throw std::invalid_argument("gr_norm: tokens must be positive");
    if (X == nullptr || hc_norm == nullptr || Xn == nullptr || (inject != nullptr && inj == nullptr)) {
        throw std::invalid_argument("gr_norm: null pointer");
    }
    if (!aligned16(X) || !aligned16(hc_norm) || !aligned16(Xn) ||
        (inject != nullptr && (!aligned16(inject) || !aligned16(inj)))) {
        throw std::invalid_argument("gr_norm: pointers must be 16-byte aligned");
    }
    if (split) {
        if (inject != nullptr) throw std::invalid_argument("gr_norm: split writes no inj");
        CUDA_CHECK(pdl_launch(gr_norm_split_kernel, dim3(unsigned(tokens) * kStreams), dim3(kThreads),
                              0, stream, X, hc_norm, Xn));
        return;
    }
    if (pdl) {
        if (inject != nullptr) {
            CUDA_CHECK(pdl_launch(gr_norm_kernel<true>, dim3(unsigned(tokens)), dim3(kThreads), 0,
                                  stream, X, hc_norm, inject, Xn, inj));
        } else {
            CUDA_CHECK(pdl_launch(gr_norm_kernel<false>, dim3(unsigned(tokens)), dim3(kThreads), 0,
                                  stream, X, hc_norm, static_cast<const __nv_bfloat16*>(nullptr),
                                  Xn, static_cast<float*>(nullptr)));
        }
        return;
    }
    if (inject != nullptr) {
        gr_norm_kernel<true><<<tokens, kThreads, 0, stream>>>(X, hc_norm, inject, Xn, inj);
    } else {
        gr_norm_kernel<false><<<tokens, kThreads, 0, stream>>>(X, hc_norm, nullptr, Xn, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------ batched GR down, K-split MMA
namespace {

constexpr int kKsSlices   = 16;                    // K slices of 512 (4 per stream)
constexpr int kKsRowTile  = 16;                    // m16n8k16 rows per CTA
constexpr int kKsRowTiles = kDownRows / kKsRowTile;
constexpr int kKsWarps    = 4;                     // 128 K per warp
constexpr int kKsSliceK   = kWidth / kKsSlices;    // 512
constexpr int kKsWarpK    = kKsSliceK / kKsWarps;  // 128
constexpr int kKsCounterStride        = 32;  // 128 B per tile (zero L2 cache-line false-sharing)
constexpr std::size_t kKsCounterBytes = kGrDownKsCounterBytes;
static_assert(kKsRowTiles * kKsCounterStride * sizeof(unsigned) <= kKsCounterBytes);
static_assert(kKsWarpK == 128, "a lane quad holds one row's 128 codes in two 64-byte halves");

[[maybe_unused]] __device__ __forceinline__ uint4 load_u4_cg(const std::uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint32_t s8x2_to_bf16x2_lo(std::uint32_t bits32) {
    const std::uint32_t u = bits32 ^ 0x80808080u;
    std::uint32_t b0, b1, out;
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7650;" : "=r"(b0) : "r"(u));
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7651;" : "=r"(b1) : "r"(u));
    const std::uint32_t f0 = __float_as_uint(__uint_as_float(b0) - 8388736.0f);
    const std::uint32_t f1 = __float_as_uint(__uint_as_float(b1) - 8388736.0f);
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(out) : "r"(f0), "r"(f1));
    return out;
}

__device__ __forceinline__ std::uint32_t s8x2_to_bf16x2_hi(std::uint32_t bits32) {
    const std::uint32_t u = bits32 ^ 0x80808080u;
    std::uint32_t b2, b3, out;
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7652;" : "=r"(b2) : "r"(u));
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7653;" : "=r"(b3) : "r"(u));
    const std::uint32_t f2 = __float_as_uint(__uint_as_float(b2) - 8388736.0f);
    const std::uint32_t f3 = __float_as_uint(__uint_as_float(b3) - 8388736.0f);
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(out) : "r"(f2), "r"(f3));
    return out;
}

__device__ __forceinline__ void h64_u4_pair(uint4& x0, uint4& x1, int lane) {
    // Fully scalar-unrolled exact 23-bit FP32 H64 (4 lanes x 16 elements = 64, STACK:0!).
    auto u2f = [](std::uint32_t w) -> float2 {
        __nv_bfloat162 b;
        *reinterpret_cast<std::uint32_t*>(&b) = w;
        return __bfloat1622float2(b);
    };
    auto f2u = [](float a, float b) -> std::uint32_t {
        const __nv_bfloat162 r = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const std::uint32_t*>(&r);
    };
    const float2 p0 = u2f(x0.x), p1 = u2f(x0.y), p2 = u2f(x0.z), p3 = u2f(x0.w);
    const float2 p4 = u2f(x1.x), p5 = u2f(x1.y), p6 = u2f(x1.z), p7 = u2f(x1.w);
    // Stage 0 (stride 1)
    float v0 = p0.x + p0.y, v1 = p0.x - p0.y;
    float v2 = p1.x + p1.y, v3 = p1.x - p1.y;
    float v4 = p2.x + p2.y, v5 = p2.x - p2.y;
    float v6 = p3.x + p3.y, v7 = p3.x - p3.y;
    float v8 = p4.x + p4.y, v9 = p4.x - p4.y;
    float v10 = p5.x + p5.y, v11 = p5.x - p5.y;
    float v12 = p6.x + p6.y, v13 = p6.x - p6.y;
    float v14 = p7.x + p7.y, v15 = p7.x - p7.y;
    auto bfly = [](float& a, float& b) { float t = a; a = t + b; b = t - b; };
    // Stage 1 (stride 2)
    bfly(v0, v2); bfly(v1, v3); bfly(v4, v6); bfly(v5, v7);
    bfly(v8, v10); bfly(v9, v11); bfly(v12, v14); bfly(v13, v15);
    // Stage 2 (stride 4)
    bfly(v0, v4); bfly(v1, v5); bfly(v2, v6); bfly(v3, v7);
    bfly(v8, v12); bfly(v9, v13); bfly(v10, v14); bfly(v11, v15);
    // Stage 3 (stride 8)
    bfly(v0, v8); bfly(v1, v9); bfly(v2, v10); bfly(v3, v11);
    bfly(v4, v12); bfly(v5, v13); bfly(v6, v14); bfly(v7, v15);
    // Stages 4 & 5 (inter-lane XOR 1 and XOR 2)
    auto sh = [](float& v, int off, bool hi) {
        const float o = __shfl_xor_sync(0xffffffffu, v, off);
        v = hi ? (o - v) : (v + o);
    };
    const bool h1 = (lane & 1) != 0;
    sh(v0,1,h1); sh(v1,1,h1); sh(v2,1,h1); sh(v3,1,h1); sh(v4,1,h1); sh(v5,1,h1); sh(v6,1,h1); sh(v7,1,h1);
    sh(v8,1,h1); sh(v9,1,h1); sh(v10,1,h1); sh(v11,1,h1); sh(v12,1,h1); sh(v13,1,h1); sh(v14,1,h1); sh(v15,1,h1);
    const bool h2 = (lane & 2) != 0;
    sh(v0,2,h2); sh(v1,2,h2); sh(v2,2,h2); sh(v3,2,h2); sh(v4,2,h2); sh(v5,2,h2); sh(v6,2,h2); sh(v7,2,h2);
    sh(v8,2,h2); sh(v9,2,h2); sh(v10,2,h2); sh(v11,2,h2); sh(v12,2,h2); sh(v13,2,h2); sh(v14,2,h2); sh(v15,2,h2);
    x0 = make_uint4(f2u(v0*0.125f, v1*0.125f), f2u(v2*0.125f, v3*0.125f),
                    f2u(v4*0.125f, v5*0.125f), f2u(v6*0.125f, v7*0.125f));
    x1 = make_uint4(f2u(v8*0.125f, v9*0.125f), f2u(v10*0.125f, v11*0.125f),
                    f2u(v12*0.125f, v13*0.125f), f2u(v14*0.125f, v15*0.125f));
}

__device__ __forceinline__ std::uint32_t e4m3x2_to_bf16x2(std::uint32_t bits16) {
    const std::uint32_t h = f16x2_from_e4m3x2(static_cast<std::uint16_t>(bits16));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const std::uint32_t*>(&b);
}

__device__ __forceinline__ std::uint32_t e4m3x2_hi_to_bf16x2(std::uint32_t word) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const std::uint32_t h = f16x2_from_e4m3x2(static_cast<std::uint16_t>(word >> 16));
#else
    const std::uint32_t h = f16x2_from_e4m3x2_hi_sw(word);
#endif
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const std::uint32_t*>(&b);
}

// One element inj[t][r] of gr_norm_kernel<true> from the stored Xn (its BF16 values are the kernel's
// `rounded` operands). The 128 threads play gr_norm_kernel's 256 (thread j as j and j + 128) with
// the same FMA chain for row r and the same reduction tree (warp_sum4 / block_sum4 keep each
// component's tree whatever the other components hold; they are zero here), so inj is
// bit-identical. The inject row is requested before pdl_wait().
__device__ __forceinline__ void ks_inject(const __nv_bfloat16* xn, int token, int r,
                                          const __nv_bfloat16* __restrict__ inject,
                                          float* __restrict__ inj) {
    constexpr int kHalf = kKsWarps * 32;
    static_assert(2 * kHalf == kThreads && 2 * kKsWarps == kWarps);
    __shared__ float s_warp[kWarps];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const __nv_bfloat16* wr = inject + static_cast<std::int64_t>(r) * kWidth;
    uint4 w[2][kStreams];
#pragma unroll
    for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int s = 0; s < kStreams; ++s)
            w[half][s] = l2::ld_stream<l2::Evict::none>(
                wr + s * kHidden + (half * kHalf + static_cast<int>(threadIdx.x)) * kVector, 0);
    pdl_wait();
    pdl_trigger();
    const __nv_bfloat16* xt = pdl_coherent(xn) + static_cast<std::int64_t>(token) * kWidth;
    uint4 xq[2][kStreams];
#pragma unroll
    for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int s = 0; s < kStreams; ++s)
            xq[half][s] = *reinterpret_cast<const uint4*>(
                xt + s * kHidden + (half * kHalf + static_cast<int>(threadIdx.x)) * kVector);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float dot = 0.f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const std::uint32_t xw[4] = {xq[half][s].x, xq[half][s].y, xq[half][s].z, xq[half][s].w};
            const std::uint32_t ww[4] = {w[half][s].x, w[half][s].y, w[half][s].z, w[half][s].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = bf16x2_bits_to_float2(xw[i]);
                const float2 wf = bf16x2_bits_to_float2(ww[i]);
                dot = fmaf(wf.x, xf.x, dot);
                dot = fmaf(wf.y, xf.y, dot);
            }
        }
        // block_sum4's warp step for virtual warp half * kKsWarps + warp; component r is lane 8r.
        const float v = warp_sum4(r == 0 ? dot : 0.f, r == 1 ? dot : 0.f, r == 2 ? dot : 0.f,
                                  r == 3 ? dot : 0.f, lane);
        if (lane == 8 * r) s_warp[half * kKsWarps + warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) total += s_warp[i];
        inj[static_cast<std::int64_t>(token) * kStreams + r] = 2.f * sigmoid(total * 0.25f);
    }
}

// grid (16 row tiles, inject rows + 16 K slices), 128 threads. Lane quad g (lanes 4g..4g+3) owns
// rows g and g+8 of the tile; lane q of the quad loads codes [16q, 16q+16) and [64+16q, 64+16q+16)
// of the warp's 128-code K range and the same 16 K of token g of each token MMA (two 16-byte
// loads), and feeds them to four MMAs per 64-K block without shuffles. The first inject_rows grid
// rows (dispatched first) each form inj[t][r] for one (t, r).
template <int TileTokens, bool Int8 = false, bool H64 = false>
__global__ void __launch_bounds__(kKsWarps * 32)
gr_down_ksplit_kernel(const __nv_bfloat16* xn, int tokens, const std::uint8_t* __restrict__ codes,
                      const __nv_bfloat16* __restrict__ scales, float* partials,
                      unsigned* counters, __nv_bfloat16* r, const __nv_bfloat16* __restrict__ inject,
                      float* __restrict__ inj, int inject_rows) {
    constexpr int kTokenMmas = TileTokens / 8;
    __shared__ float red[kKsWarps - 1][kTokenMmas][32][4];
    __shared__ int s_last;

    if (static_cast<int>(blockIdx.y) < inject_rows) {
        const int item = static_cast<int>(blockIdx.y) * kKsRowTiles + static_cast<int>(blockIdx.x);
        if (item < tokens * kStreams) ks_inject(xn, item / kStreams, item % kStreams, inject, inj);
        return;
    }

    const int tile  = static_cast<int>(blockIdx.x);
    const int slice = static_cast<int>(blockIdx.y) - inject_rows;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int gid   = lane >> 2;
    const int lid   = lane & 3;
    const int row0  = tile * kKsRowTile + gid;
    const int k_base = slice * kKsSliceK + warp * kKsWarpK;

    // Weights are immutable: in flight before pdl_wait().
    const std::uint8_t* c0 = codes + static_cast<std::int64_t>(row0) * kWidth + k_base;
    const std::uint8_t* c1 = c0 + static_cast<std::int64_t>(8) * kWidth;
    const std::uint64_t wpol = l2::policy<l2::Evict::first>();
    const uint4 w0a = l2::ld_stream<l2::Evict::first>(c0 + lid * 16, wpol);
    const uint4 w0b = l2::ld_stream<l2::Evict::first>(c0 + 64 + lid * 16, wpol);
    const uint4 w1a = l2::ld_stream<l2::Evict::first>(c1 + lid * 16, wpol);
    const uint4 w1b = l2::ld_stream<l2::Evict::first>(c1 + 64 + lid * 16, wpol);
    pdl_wait();
    pdl_trigger();
    const __nv_bfloat16* x = pdl_coherent(xn);

    float acc[kTokenMmas][4];
#pragma unroll
    for (int tm = 0; tm < kTokenMmas; ++tm) acc[tm][0] = acc[tm][1] = acc[tm][2] = acc[tm][3] = 0.f;

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        uint4 xv[kTokenMmas][2];
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm) {
            const int tok = tm * 8 + gid;
            xv[tm][0] = xv[tm][1] = make_uint4(0u, 0u, 0u, 0u);
            if (tok < tokens) {
                const __nv_bfloat16* xp =
                    x + static_cast<std::int64_t>(tok) * kWidth + k_base + 64 * b + 16 * lid;
                xv[tm][0] = *reinterpret_cast<const uint4*>(xp);
                xv[tm][1] = *reinterpret_cast<const uint4*>(xp + 8);
            }
            if constexpr (H64) {
                h64_u4_pair(xv[tm][0], xv[tm][1], lane);
            }
        }
        const uint4& v0 = b == 0 ? w0a : w0b;
        const uint4& v1 = b == 0 ? w1a : w1b;
        const std::uint32_t r0[4] = {v0.x, v0.y, v0.z, v0.w};
        const std::uint32_t r1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const std::uint32_t a0 = Int8 ? s8x2_to_bf16x2_lo(r0[m]) : e4m3x2_to_bf16x2(r0[m]);
            const std::uint32_t a1 = Int8 ? s8x2_to_bf16x2_lo(r1[m]) : e4m3x2_to_bf16x2(r1[m]);
            const std::uint32_t a2 = Int8 ? s8x2_to_bf16x2_hi(r0[m]) : e4m3x2_hi_to_bf16x2(r0[m]);
            const std::uint32_t a3 = Int8 ? s8x2_to_bf16x2_hi(r1[m]) : e4m3x2_hi_to_bf16x2(r1[m]);
#pragma unroll
            for (int tm = 0; tm < kTokenMmas; ++tm) {
                if (tm * 8 >= tokens) break;
                const std::uint32_t bx0 = (m == 0) ? xv[tm][0].x : (m == 1) ? xv[tm][0].z : (m == 2) ? xv[tm][1].x : xv[tm][1].z;
                const std::uint32_t bx1 = (m == 0) ? xv[tm][0].y : (m == 1) ? xv[tm][0].w : (m == 2) ? xv[tm][1].y : xv[tm][1].w;
                mma_bf16(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3], a0, a1, a2, a3, bx0, bx1);
            }
        }
    }

    if (warp > 0) {
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm)
#pragma unroll
            for (int i = 0; i < 4; ++i) red[warp - 1][tm][lane][i] = acc[tm][i];
    }
    __syncthreads();
    if (warp == 0) {
        float* dst = partials + static_cast<std::int64_t>(slice) * tokens * kRLd;
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm) {
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = ((acc[tm][i] + red[0][tm][lane][i]) + red[1][tm][lane][i]) + red[2][tm][lane][i];
            const int t0 = tm * 8 + 2 * lid;  // C fragment: rows gid / gid + 8, tokens t0 / t0 + 1
            auto st_rel_f32 = [](float* p, float val) {
                asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(val) : "memory");
            };
            if (t0 < tokens) {
                st_rel_f32(dst + static_cast<std::int64_t>(t0) * kRLd + row0, v[0]);
                st_rel_f32(dst + static_cast<std::int64_t>(t0) * kRLd + row0 + 8, v[2]);
            }
            if (t0 + 1 < tokens) {
                st_rel_f32(dst + static_cast<std::int64_t>(t0 + 1) * kRLd + row0, v[1]);
                st_rel_f32(dst + static_cast<std::int64_t>(t0 + 1) * kRLd + row0 + 8, v[3]);
            }
        }
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(prev)
                     : "l"(counters + tile * kKsCounterStride)
                     : "memory");
        s_last = (prev == kKsSlices - 1);
    }
    __syncthreads();
    if (!s_last) return;
    constexpr int kElemsPerThread = kKsRowTile * TileTokens / (kKsWarps * 32);
    static_assert(kKsRowTile * TileTokens % (kKsWarps * 32) == 0);
    const std::int64_t slice_stride = static_cast<std::int64_t>(tokens) * kRLd;
    if constexpr (kElemsPerThread == 1) {
        const int i = static_cast<int>(threadIdx.x);
        if (i < kKsRowTile * tokens) {
            const int tok = i / kKsRowTile;
            const int row = tile * kKsRowTile + (i % kKsRowTile);
            const float* base = partials + static_cast<std::int64_t>(tok) * kRLd + row;
            float vals[kKsSlices];
#pragma unroll
            for (int ks = 0; ks < kKsSlices; ++ks) {
                asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(vals[ks]) : "l"(base + ks * slice_stride) : "memory");
            }
            float acc_sum = 0.f;
#pragma unroll
            for (int ks = 0; ks < kKsSlices; ++ks) acc_sum += vals[ks];
            const float x = acc_sum * __bfloat162float(scales[row]) * 0.25f;
            const float y = silu(x);
            r[static_cast<std::int64_t>(tok) * kRLd + row] = __float2bfloat16_rn(y);
        }
    } else {
        const float* part[kElemsPerThread];
        float sum[kElemsPerThread];
#pragma unroll
        for (int j = 0; j < kElemsPerThread; ++j) {
            const int i = static_cast<int>(threadIdx.x) + j * kKsWarps * 32;
            const int tok = i / kKsRowTile;
            part[j] = partials + static_cast<std::int64_t>(tok) * kRLd + tile * kKsRowTile + (i % kKsRowTile);
            sum[j]  = 0.f;
        }
#pragma unroll
        for (int ks = 0; ks < kKsSlices; ++ks) {
#pragma unroll
            for (int j = 0; j < kElemsPerThread; ++j) {
                const int i = static_cast<int>(threadIdx.x) + j * kKsWarps * 32;
                if (i < kKsRowTile * tokens) {
                    float val;
                    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(part[j] + ks * slice_stride) : "memory");
                    sum[j] += val;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kElemsPerThread; ++j) {
            const int i = static_cast<int>(threadIdx.x) + j * kKsWarps * 32;
            if (i >= kKsRowTile * tokens) continue;
            const int row = tile * kKsRowTile + (i % kKsRowTile);
            const int tok = i / kKsRowTile;
            const float x = sum[j] * __bfloat162float(scales[row]) * 0.25f;
            const float y = silu(x);
            r[static_cast<std::int64_t>(tok) * kRLd + row] = __float2bfloat16_rn(y);
        }
    }
    if (threadIdx.x == 0) counters[tile * kKsCounterStride] = 0u;
}

}  // namespace

std::size_t gr_down_ksplit_workspace_bytes(std::int32_t max_tokens) {
    return kKsCounterBytes +
           std::size_t(kKsSlices) * std::size_t(max_tokens) * kRLd * sizeof(float);
}

namespace {

// SM86 Tensor Core GR up [8192, 256] + 4-stream OutGrMix for T in 1..8.
// When H64=true, stages r[tokens][256] (4 KB) ONCE per CTA in SMEM with exact FP32 h64_inplace<8>,
// cutting redundant H64 compute by 4x-8x and dropping REG from 102 -> ~52 (STACK:0, LOCAL:0).
template <bool Int8 = false, bool H64 = false>
__global__ void __launch_bounds__(128, 4)
gr_up_mma_sm86_kernel(const __nv_bfloat16* __restrict__ r_in, int tokens,
                      const std::uint8_t* __restrict__ codes,
                      const __nv_bfloat16* __restrict__ scales,
                      const __nv_bfloat16* __restrict__ xn_in,
                      __nv_bfloat16* __restrict__ mix_out) {
    __shared__ __align__(16) __nv_bfloat16 s_r[H64 ? 8 : 1][H64 ? kRLd : 1];

    const int tile  = static_cast<int>(blockIdx.x);
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int gid   = lane >> 2;
    const int lid   = lane & 3;
    const int row_w = tile * 64 + warp * 16;

    const std::uint8_t* c0 = codes + static_cast<std::int64_t>(row_w + gid) * kRLd;
    const std::uint8_t* c1 = codes + static_cast<std::int64_t>(row_w + gid + 8) * kRLd;
    const std::uint64_t wpol = l2::policy<l2::Evict::first>();

    uint4 w0_cur = l2::ld_stream<l2::Evict::first>(c0 + 16 * lid, wpol);
    uint4 w1_cur = l2::ld_stream<l2::Evict::first>(c1 + 16 * lid, wpol);

    pdl_wait();
    pdl_trigger();
    const __nv_bfloat16* r  = pdl_coherent(r_in);
    const __nv_bfloat16* xn = pdl_coherent(xn_in);

    if constexpr (H64) {
        for (int tok = warp; tok < tokens; tok += 4) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                r + static_cast<std::int64_t>(tok) * kRLd + lane * 8);
            const auto* bp = reinterpret_cast<const __nv_bfloat16*>(&raw);
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(bp[j]);
            h64_inplace<8>(v, lane);
            __nv_bfloat16 out_b[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) out_b[j] = __float2bfloat16_rn(v[j]);
            *reinterpret_cast<uint4*>(&s_r[tok][lane * 8]) =
                *reinterpret_cast<const uint4*>(out_b);
        }
        __syncthreads();
    }

    float acc[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint4 v0 = w0_cur;
        const uint4 v1 = w1_cur;
        if (b + 1 < 4) {
            w0_cur = l2::ld_stream<l2::Evict::first>(c0 + (b + 1) * 64 + 16 * lid, wpol);
            w1_cur = l2::ld_stream<l2::Evict::first>(c1 + (b + 1) * 64 + 16 * lid, wpol);
        }
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
        if (gid < tokens) {
            const __nv_bfloat16* xp =
                H64 ? (&s_r[gid][b * 64 + 16 * lid])
                    : (r + static_cast<std::int64_t>(gid) * kRLd + b * 64 + 16 * lid);
            x0 = *reinterpret_cast<const uint4*>(xp);
            x1 = *reinterpret_cast<const uint4*>(xp + 8);
        }
        const std::uint32_t r0[4] = {v0.x, v0.y, v0.z, v0.w};
        const std::uint32_t r1[4] = {v1.x, v1.y, v1.z, v1.w};
        const std::uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const std::uint32_t a0 = Int8 ? s8x2_to_bf16x2_lo(r0[m]) : e4m3x2_to_bf16x2(r0[m]);
            const std::uint32_t a1 = Int8 ? s8x2_to_bf16x2_lo(r1[m]) : e4m3x2_to_bf16x2(r1[m]);
            const std::uint32_t a2 = Int8 ? s8x2_to_bf16x2_hi(r0[m]) : e4m3x2_hi_to_bf16x2(r0[m]);
            const std::uint32_t a3 = Int8 ? s8x2_to_bf16x2_hi(r1[m]) : e4m3x2_hi_to_bf16x2(r1[m]);
            mma_bf16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, xw[2 * m], xw[2 * m + 1]);
        }
    }

    const float sc_lo = __bfloat162float(scales[row_w + gid]);
    const float sc_hi = __bfloat162float(scales[row_w + gid + 8]);
    const int s       = gid & 3;
    const int d_lo    = tile * 16 + warp * 4 + (gid >> 2);
    const int d_hi    = d_lo + 2;
    const int t0      = 2 * lid;
    const int t1      = t0 + 1;

    auto emit = [&](float val, float sc, int tok, int d) {
        float prod = 0.f;
        if (tok < tokens) {
            const float v   = val * sc;
            const float e   = __expf(-fabsf(v));
            const float inv = __fdividef(1.0f, 1.0f + e);
            const float sig = v >= 0.0f ? inv : e * inv;
            const float xv =
                __bfloat162float(xn[static_cast<std::int64_t>(tok) * kWidth + s * kHidden + d]);
            prod = sig * xv;
        }
        prod += __shfl_xor_sync(0xffffffffu, prod, 4);
        prod += __shfl_xor_sync(0xffffffffu, prod, 8);
        if (s == 0 && tok < tokens) {
            mix_out[static_cast<std::int64_t>(tok) * kHidden + d] = __float2bfloat16_rn(0.25f * prod);
        }
    };
    emit(acc[0], sc_lo, t0, d_lo);
    emit(acc[1], sc_lo, t1, d_lo);
    emit(acc[2], sc_hi, t0, d_hi);
    emit(acc[3], sc_hi, t1, d_hi);
}

// Single-pass T=9..16 SM86 GR up [8192, 256] + 4-stream OutGrMix: reads each weight byte ONCE
// and multiplies both 8-row token halves (0..7 and 8..15).
template <bool Int8 = false, bool H64 = false>
__global__ void __launch_bounds__(128, 4)
gr_up_mma_sm86_b16_kernel(const __nv_bfloat16* __restrict__ r_in, int tokens,
                          const std::uint8_t* __restrict__ codes,
                          const __nv_bfloat16* __restrict__ scales,
                          const __nv_bfloat16* __restrict__ xn_in,
                          __nv_bfloat16* __restrict__ mix_out) {
    __shared__ __align__(16) __nv_bfloat16 s_r[H64 ? 16 : 1][H64 ? kRLd : 1];

    const int tile  = static_cast<int>(blockIdx.x);
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int gid   = lane >> 2;
    const int lid   = lane & 3;
    const int row_w = tile * 64 + warp * 16;

    const std::uint8_t* c0   = codes + static_cast<std::int64_t>(row_w + gid) * kRLd;
    const std::uint8_t* c1   = codes + static_cast<std::int64_t>(row_w + gid + 8) * kRLd;
    const std::uint64_t wpol = l2::policy<l2::Evict::first>();

    uint4 w0_cur = l2::ld_stream<l2::Evict::first>(c0 + 16 * lid, wpol);
    uint4 w1_cur = l2::ld_stream<l2::Evict::first>(c1 + 16 * lid, wpol);

    pdl_wait();
    pdl_trigger();
    const __nv_bfloat16* r  = pdl_coherent(r_in);
    const __nv_bfloat16* xn = pdl_coherent(xn_in);

    if constexpr (H64) {
        for (int tok = warp; tok < tokens; tok += 4) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                r + static_cast<std::int64_t>(tok) * kRLd + lane * 8);
            const auto* bp = reinterpret_cast<const __nv_bfloat16*>(&raw);
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(bp[j]);
            h64_inplace<8>(v, lane);
            __nv_bfloat16 out_b[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) out_b[j] = __float2bfloat16_rn(v[j]);
            *reinterpret_cast<uint4*>(&s_r[tok][lane * 8]) =
                *reinterpret_cast<const uint4*>(out_b);
        }
        __syncthreads();
    }

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        const uint4 v0 = w0_cur;
        const uint4 v1 = w1_cur;
        if (b + 1 < 4) {
            w0_cur = l2::ld_stream<l2::Evict::first>(c0 + (b + 1) * 64 + 16 * lid, wpol);
            w1_cur = l2::ld_stream<l2::Evict::first>(c1 + (b + 1) * 64 + 16 * lid, wpol);
        }
        const __nv_bfloat16* xp0 =
            H64 ? (&s_r[gid][b * 64 + 16 * lid])
                : (r + static_cast<std::int64_t>(gid) * kRLd + b * 64 + 16 * lid);
        const uint4 x00 = *reinterpret_cast<const uint4*>(xp0);
        const uint4 x01 = *reinterpret_cast<const uint4*>(xp0 + 8);
        uint4 x10       = make_uint4(0u, 0u, 0u, 0u);
        uint4 x11       = make_uint4(0u, 0u, 0u, 0u);
        if (8 + gid < tokens) {
            const __nv_bfloat16* xp1 =
                H64 ? (&s_r[8 + gid][b * 64 + 16 * lid])
                    : (r + static_cast<std::int64_t>(8 + gid) * kRLd + b * 64 + 16 * lid);
            x10 = *reinterpret_cast<const uint4*>(xp1);
            x11 = *reinterpret_cast<const uint4*>(xp1 + 8);
        }
        const std::uint32_t r0[4]  = {v0.x, v0.y, v0.z, v0.w};
        const std::uint32_t r1[4]  = {v1.x, v1.y, v1.z, v1.w};
        const std::uint32_t xw0[8] = {x00.x, x00.y, x00.z, x00.w, x01.x, x01.y, x01.z, x01.w};
        const std::uint32_t xw1[8] = {x10.x, x10.y, x10.z, x10.w, x11.x, x11.y, x11.z, x11.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const std::uint32_t a0 = Int8 ? s8x2_to_bf16x2_lo(r0[m]) : e4m3x2_to_bf16x2(r0[m]);
            const std::uint32_t a1 = Int8 ? s8x2_to_bf16x2_lo(r1[m]) : e4m3x2_to_bf16x2(r1[m]);
            const std::uint32_t a2 = Int8 ? s8x2_to_bf16x2_hi(r0[m]) : e4m3x2_hi_to_bf16x2(r0[m]);
            const std::uint32_t a3 = Int8 ? s8x2_to_bf16x2_hi(r1[m]) : e4m3x2_hi_to_bf16x2(r1[m]);
            mma_bf16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, xw0[2 * m], xw0[2 * m + 1]);
            mma_bf16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, xw1[2 * m], xw1[2 * m + 1]);
        }
    }

    const float sc_lo = __bfloat162float(scales[row_w + gid]);
    const float sc_hi = __bfloat162float(scales[row_w + gid + 8]);
    const int s       = gid & 3;
    const int d_lo    = tile * 16 + warp * 4 + (gid >> 2);
    const int d_hi    = d_lo + 2;
    const int t0      = 2 * lid;
    const int t1      = t0 + 1;

    auto emit = [&](float val, float sc, int tok, int d) {
        float prod = 0.f;
        if (tok < tokens) {
            const float v   = val * sc;
            const float e   = __expf(-fabsf(v));
            const float inv = __fdividef(1.0f, 1.0f + e);
            const float sig = v >= 0.0f ? inv : e * inv;
            const float xv =
                __bfloat162float(xn[static_cast<std::int64_t>(tok) * kWidth + s * kHidden + d]);
            prod = sig * xv;
        }
        prod += __shfl_xor_sync(0xffffffffu, prod, 4);
        prod += __shfl_xor_sync(0xffffffffu, prod, 8);
        if (s == 0 && tok < tokens) {
            mix_out[static_cast<std::int64_t>(tok) * kHidden + d] = __float2bfloat16_rn(0.25f * prod);
        }
    };
    emit(acc0[0], sc_lo, t0, d_lo);
    emit(acc0[1], sc_lo, t1, d_lo);
    emit(acc0[2], sc_hi, t0, d_hi);
    emit(acc0[3], sc_hi, t1, d_hi);
    emit(acc1[0], sc_lo, 8 + t0, d_lo);
    emit(acc1[1], sc_lo, 8 + t1, d_lo);
    emit(acc1[2], sc_hi, 8 + t0, d_hi);
    emit(acc1[3], sc_hi, 8 + t1, d_hi);
}

}  // namespace

void gr_up_mma_sm86(const __nv_bfloat16* r, std::int32_t tokens,
                    const std::uint8_t* up_codes, const __nv_bfloat16* up_scales,
                    const __nv_bfloat16* Xn, __nv_bfloat16* mix_out, cudaStream_t stream,
                    bool is_int8, bool is_h64, __nv_bfloat16* /*mix_h64_out*/) {
    if (tokens <= 0) return;
    if (tokens > 16) throw std::invalid_argument("gr_up_mma_sm86: tokens > 16");
    if (tokens <= 8) {
        if (is_int8 && is_h64) {
            CUDA_CHECK(pdl_launch(gr_up_mma_sm86_kernel<true, true>, dim3(128), dim3(128), 0, stream, r,
                                  int(tokens), up_codes, up_scales, Xn, mix_out));
        } else if (is_int8) {
            CUDA_CHECK(pdl_launch(gr_up_mma_sm86_kernel<true, false>, dim3(128), dim3(128), 0, stream, r,
                                  int(tokens), up_codes, up_scales, Xn, mix_out));
        } else {
            CUDA_CHECK(pdl_launch(gr_up_mma_sm86_kernel<false, false>, dim3(128), dim3(128), 0, stream, r,
                                  int(tokens), up_codes, up_scales, Xn, mix_out));
        }
    } else {
        if (is_int8 && is_h64) {
            CUDA_CHECK(pdl_launch(gr_up_mma_sm86_b16_kernel<true, true>, dim3(128), dim3(128), 0, stream, r,
                                  int(tokens), up_codes, up_scales, Xn, mix_out));
        } else if (is_int8) {
            CUDA_CHECK(pdl_launch(gr_up_mma_sm86_b16_kernel<true, false>, dim3(128), dim3(128), 0, stream, r,
                                  int(tokens), up_codes, up_scales, Xn, mix_out));
        } else {
            CUDA_CHECK(pdl_launch(gr_up_mma_sm86_b16_kernel<false, false>, dim3(128), dim3(128), 0, stream, r,
                                  int(tokens), up_codes, up_scales, Xn, mix_out));
        }
    }
}

namespace {
__device__ __forceinline__ std::uint32_t ld_u32_ef(const void* p, std::uint64_t pol) {
    std::uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(pol));
    return v;
}

__global__ void __launch_bounds__(kKsWarps * 32, 6)
gr_down_int8_a8_ksplit_kernel(const std::uint8_t* __restrict__ a8_codes,
                              const float* __restrict__ a8_scales, int tokens,
                              const std::uint8_t* __restrict__ codes,
                              const __nv_bfloat16* __restrict__ scales, int* partials,
                              unsigned* counters, __nv_bfloat16* __restrict__ r) {
    __shared__ int red[kKsWarps - 1][4][32][4];
    __shared__ int s_last;

    const int tile   = static_cast<int>(blockIdx.x);
    const int slice  = static_cast<int>(blockIdx.y);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int gid    = lane >> 2;
    const int lid    = lane & 3;
    const int row0   = tile * kKsRowTile + gid;
    const int k_base = slice * kKsSliceK + warp * kKsWarpK;

    const std::uint8_t* c0   = codes + static_cast<std::int64_t>(row0) * kWidth + k_base;
    const std::uint8_t* c1   = c0 + static_cast<std::int64_t>(8) * kWidth;
    const std::uint64_t wpol = l2::policy<l2::Evict::first>();

    std::uint32_t w0[8], w1[8];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        w0[2 * ks + 0] = ld_u32_ef(c0 + ks * 32 + lid * 4, wpol);
        w0[2 * ks + 1] = ld_u32_ef(c0 + ks * 32 + 16 + lid * 4, wpol);
        w1[2 * ks + 0] = ld_u32_ef(c1 + ks * 32 + lid * 4, wpol);
        w1[2 * ks + 1] = ld_u32_ef(c1 + ks * 32 + 16 + lid * 4, wpol);
    }

    pdl_wait();
    pdl_trigger();
    const std::uint8_t* x = pdl_coherent(a8_codes);
    int* dst_slice        = partials + static_cast<std::int64_t>(slice) * tokens * kRLd;

#pragma unroll 1
    for (int t_blk = 0; t_blk < tokens; t_blk += 32) {
        int acc[4][4] = {};
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            const int t_base = t_blk + tm * 8;
            if (t_base >= tokens) break;
            const int tok          = t_base + gid;
            const std::uint8_t* xp =
                (tok < tokens) ? (x + static_cast<std::int64_t>(tok) * kWidth + k_base) : nullptr;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                std::uint32_t b0 = 0u, b1 = 0u;
                if (xp != nullptr) {
                    b0 = *reinterpret_cast<const std::uint32_t*>(xp + ks * 32 + lid * 4);
                    b1 = *reinterpret_cast<const std::uint32_t*>(xp + ks * 32 + 16 + lid * 4);
                }
                mma_s8(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3], w0[2 * ks + 0],
                       w1[2 * ks + 0], w0[2 * ks + 1], w1[2 * ks + 1], b0, b1);
            }
        }
        if (warp > 0) {
#pragma unroll
            for (int tm = 0; tm < 4; ++tm)
#pragma unroll
                for (int i = 0; i < 4; ++i) red[warp - 1][tm][lane][i] = acc[tm][i];
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
                const int t0 = t_blk + tm * 8 + 2 * lid;
                if (t0 >= tokens) break;
                int v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    v[i] = acc[tm][i] + red[0][tm][lane][i] + red[1][tm][lane][i] +
                           red[2][tm][lane][i];
                auto st_cg = [](int* p, int val) {
                    asm volatile("st.global.cg.s32 [%0], %1;" ::"l"(p), "r"(val) : "memory");
                };
                st_cg(dst_slice + static_cast<std::int64_t>(t0) * kRLd + row0, v[0]);
                st_cg(dst_slice + static_cast<std::int64_t>(t0) * kRLd + row0 + 8, v[2]);
                if (t0 + 1 < tokens) {
                    st_cg(dst_slice + static_cast<std::int64_t>(t0 + 1) * kRLd + row0, v[1]);
                    st_cg(dst_slice + static_cast<std::int64_t>(t0 + 1) * kRLd + row0 + 8, v[3]);
                }
            }
        }
        if (t_blk + 32 < tokens) __syncthreads();
    }

    if (warp == 0) __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(prev)
                     : "l"(counters + tile * kKsCounterStride)
                     : "memory");
        s_last = (prev == kKsSlices - 1);
    }
    __syncthreads();
    if (!s_last) return;

    const std::int64_t slice_stride = static_cast<std::int64_t>(tokens) * kRLd;
    const float* asc                = pdl_coherent(a8_scales);
    for (int i = static_cast<int>(threadIdx.x); i < kKsRowTile * tokens; i += kKsWarps * 32) {
        const int tok   = i >> 4;
        const int row   = tile * kKsRowTile + (i & 15);
        const int* base = partials + static_cast<std::int64_t>(tok) * kRLd + row;
        int acc_sum     = 0;
#pragma unroll
        for (int ks = 0; ks < kKsSlices; ++ks) {
            int val;
            asm volatile("ld.global.cg.s32 %0, [%1];"
                         : "=r"(val)
                         : "l"(base + ks * slice_stride)
                         : "memory");
            acc_sum += val;
        }
        const float v = __int2float_rn(acc_sum) * asc[tok] * __bfloat162float(scales[row]) * 0.25f;
        r[static_cast<std::int64_t>(tok) * kRLd + row] = __float2bfloat16_rn(silu(v));
    }
    if (threadIdx.x == 0) counters[tile * kKsCounterStride] = 0u;
}
}  // namespace

void gr_down_int8_a8_ksplit(const std::uint8_t* a8_codes, const float* a8_scales,
                            std::int32_t tokens, const std::uint8_t* down_codes,
                            const __nv_bfloat16* down_scales, void* workspace, __nv_bfloat16* r,
                            cudaStream_t stream) {
    if (tokens <= 0 || tokens > kGrDownKSplitMaxTokens) {
        throw std::invalid_argument("gr_down_int8_a8_ksplit: tokens out of range");
    }
    auto* counters = static_cast<unsigned*>(workspace);
    auto* partials =
        reinterpret_cast<int*>(static_cast<unsigned char*>(workspace) + kKsCounterBytes);
    const dim3 grid(kKsRowTiles, kKsSlices);
    CUDA_CHECK(pdl_launch(gr_down_int8_a8_ksplit_kernel, grid, dim3(kKsWarps * 32), 0, stream,
                          a8_codes, a8_scales, int(tokens), down_codes, down_scales, partials,
                          counters, r));
}

void gr_down_ksplit(const __nv_bfloat16* Xn, std::int32_t tokens, const std::uint8_t* down_codes,
                    const __nv_bfloat16* down_scales, void* workspace, __nv_bfloat16* r,
                    cudaStream_t stream, const __nv_bfloat16* inject, float* inj,
                    bool is_int8, bool is_h64, __nv_bfloat16* /*mix_h64_out*/) {
    if (tokens <= 0 || tokens > kGrDownKSplitMaxTokens)
        throw std::invalid_argument("gr_down_ksplit: tokens must be in [1, 64]");
    if (Xn == nullptr || down_codes == nullptr || down_scales == nullptr || workspace == nullptr ||
        r == nullptr || (inject != nullptr && inj == nullptr)) {
        throw std::invalid_argument("gr_down_ksplit: null pointer");
    }
    if (!aligned16(Xn) || !aligned16(down_codes) || !aligned16(workspace) ||
        (inject != nullptr && (!aligned16(inject) || !aligned16(inj)))) {
        throw std::invalid_argument("gr_down_ksplit: pointers must be 16-byte aligned");
    }
    auto* counters = static_cast<unsigned*>(workspace);
    auto* partials = reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) + kKsCounterBytes);
    auto launch = [&]<bool I8, bool H>() {
        for (std::int32_t t0 = 0; t0 < tokens; t0 += 64) {
            const std::int32_t m      = std::min<std::int32_t>(64, tokens - t0);
            const __nv_bfloat16* xn_c = Xn + static_cast<std::size_t>(t0) * kWidth;
            __nv_bfloat16* r_c        = r + static_cast<std::size_t>(t0) * kRLd;
            float* inj_c = inj != nullptr ? (inj + static_cast<std::size_t>(t0) * kStreams) : nullptr;
            const int inject_rows =
                inject != nullptr ? (m * kStreams + kKsRowTiles - 1) / kKsRowTiles : 0;
            const dim3 grid(kKsRowTiles, unsigned(kKsSlices + inject_rows));
            if (m <= 8) {
                CUDA_CHECK(pdl_launch(gr_down_ksplit_kernel<8, I8, H>, grid, dim3(kKsWarps * 32), 0,
                                      stream, xn_c, int(m), down_codes, down_scales, partials,
                                      counters, r_c, inject, inj_c, inject_rows));
            } else if (m <= 16) {
                CUDA_CHECK(pdl_launch(gr_down_ksplit_kernel<16, I8, H>, grid, dim3(kKsWarps * 32), 0,
                                      stream, xn_c, int(m), down_codes, down_scales, partials,
                                      counters, r_c, inject, inj_c, inject_rows));
            } else if (m <= 32) {
                CUDA_CHECK(pdl_launch(gr_down_ksplit_kernel<32, I8, H>, grid, dim3(kKsWarps * 32), 0,
                                      stream, xn_c, int(m), down_codes, down_scales, partials,
                                      counters, r_c, inject, inj_c, inject_rows));
            } else {
                CUDA_CHECK(pdl_launch(gr_down_ksplit_kernel<64, I8, H>, grid, dim3(kKsWarps * 32), 0,
                                      stream, xn_c, int(m), down_codes, down_scales, partials,
                                      counters, r_c, inject, inj_c, inject_rows));
            }
        }
    };
    if (is_int8 && is_h64) launch.template operator()<true, true>();
    else if (is_int8) launch.template operator()<true, false>();
    else launch.template operator()<false, false>();
}

namespace {
#if QWENGINE_ENABLE_SM90_FEATURES
template <bool Inject, int Chunk, int FuseRows = kFuseRows, bool Exact = (Chunk < kFuseChunk),
          bool Int8 = false, bool H64 = false>
void launch_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                      const __nv_bfloat16* inject, const std::uint8_t* codes,
                      const __nv_bfloat16* scales, __nv_bfloat16* Xn, float* inj, __nv_bfloat16* r,
                      cudaStream_t stream) {
    constexpr int kClusters = kDownRows / FuseRows;
#if !QWENGINE_HAS_PRE_SM90
    CUDA_CHECK(pdl_launch(gr_norm_down_kernel<Inject, Chunk, FuseRows, Exact, Int8, H64>,
                          dim3(kClusters * 4), dim3(kFuseThreads), 0, stream, X, int(tokens),
                          hc_norm, inject, codes, scales, Xn, inj, r));
#else
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = dim3(kClusters * 4);
    cfg.blockDim         = dim3(kFuseThreads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream           = stream;
    cudaLaunchAttribute attrs[2];
    attrs[0].id            = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim = {4, 1, 1};
    attrs[1].id            = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs    = attrs;
    cfg.numAttrs = 2;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, gr_norm_down_kernel<Inject, Chunk, FuseRows, Exact, Int8, H64>, X,
                                  int(tokens), hc_norm, inject, codes, scales, Xn, inj, r));
#endif
}

template <bool Inject, bool Int8, bool H64>
void dispatch_norm_down_cluster(const float* X, std::int32_t tokens, const float* hc_norm,
                                const __nv_bfloat16* inject, const std::uint8_t* codes,
                                const __nv_bfloat16* scales, __nv_bfloat16* Xn, float* inj,
                                __nv_bfloat16* r, cudaStream_t stream) {
    if (tokens == 1) {
        launch_norm_down<Inject, 1, 4, true, Int8, H64>(X, tokens, hc_norm, inject, codes, scales, Xn,
                                                        inj, r, stream);
    } else if (tokens == 2) {
        launch_norm_down<Inject, 2, 4, true, Int8, H64>(X, tokens, hc_norm, inject, codes, scales, Xn,
                                                        inj, r, stream);
    } else if (tokens == 3) {
        launch_norm_down<Inject, 3, 8, true, Int8, H64>(X, tokens, hc_norm, inject, codes, scales, Xn,
                                                        inj, r, stream);
    } else if (tokens == 4) {
        launch_norm_down<Inject, 4, 8, true, Int8, H64>(X, tokens, hc_norm, inject, codes, scales, Xn,
                                                        inj, r, stream);
    } else if (tokens == 5) {
        launch_norm_down<Inject, 5, 8, true, Int8, H64>(X, tokens, hc_norm, inject, codes, scales, Xn,
                                                        inj, r, stream);
    } else if (tokens == 6) {
        launch_norm_down<Inject, 6, 8, true, Int8, H64>(X, tokens, hc_norm, inject, codes, scales, Xn,
                                                        inj, r, stream);
    } else if (tokens == 7) {
        launch_norm_down<Inject, 7, 8, true, Int8, H64>(X, tokens, hc_norm, inject, codes, scales, Xn,
                                                        inj, r, stream);
    } else if (tokens == 8) {
        launch_norm_down<Inject, 8, 8, true, Int8, H64>(X, tokens, hc_norm, inject, codes, scales, Xn,
                                                        inj, r, stream);
    } else {
        launch_norm_down<Inject, kFuseChunk, 8, false, Int8, H64>(X, tokens, hc_norm, inject, codes,
                                                                  scales, Xn, inj, r, stream);
    }
}
#endif // QWENGINE_ENABLE_SM90_FEATURES

template <bool Inject, bool Int8, bool H64>
void dispatch_norm_down_cta(const float* X, std::int32_t tokens, const float* hc_norm,
                            const __nv_bfloat16* inject, const std::uint8_t* codes,
                            const __nv_bfloat16* scales, __nv_bfloat16* Xn, float* inj,
                            __nv_bfloat16* r, cudaStream_t stream) {
    if (tokens == 1) {
        constexpr int kRows = 2;
        gr_norm_down_cta_kernel<Inject, kRows, 1, Int8, H64><<<kDownRows / kRows, kFuseThreads, 0, stream>>>(
            X, 1, hc_norm, inject, codes, scales, Xn, inj, r);
    } else if (tokens == 2) {
        constexpr int kRows = 2;
        gr_norm_down_cta_kernel<Inject, kRows, 2, Int8, H64><<<kDownRows / kRows, kFuseThreads, 0, stream>>>(
            X, 2, hc_norm, inject, codes, scales, Xn, inj, r);
    } else if (tokens <= 8) {
        // 128 CTAs saturate all 82 SMs on RTX 3090 and all 128 SMs on RTX 4090 in 1 wave.
        constexpr int kRows = 2;
        gr_norm_down_cta_kernel<Inject, kRows, 4, Int8, H64><<<kDownRows / kRows, kFuseThreads, 0, stream>>>(
            X, int(tokens), hc_norm, inject, codes, scales, Xn, inj, r);
    } else {
        constexpr int kRows = 4;
        gr_norm_down_cta_kernel<Inject, kRows, 4, Int8, H64><<<kDownRows / kRows, kFuseThreads, 0, stream>>>(
            X, int(tokens), hc_norm, inject, codes, scales, Xn, inj, r);
    }
}

template <bool Inject, bool Int8, bool H64>
void dispatch_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                        const __nv_bfloat16* inject, const std::uint8_t* codes,
                        const __nv_bfloat16* scales, __nv_bfloat16* Xn, float* inj,
                        __nv_bfloat16* r, cudaStream_t stream) {
#if QWENGINE_ENABLE_SM90_FEATURES
    if (current_device_supports_cluster()) {
        dispatch_norm_down_cluster<Inject, Int8, H64>(X, tokens, hc_norm, inject, codes, scales, Xn,
                                                      inj, r, stream);
        return;
    }
#endif
    dispatch_norm_down_cta<Inject, Int8, H64>(X, tokens, hc_norm, inject, codes, scales, Xn, inj, r,
                                              stream);
}
} // namespace

void gr_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                  const __nv_bfloat16* inject, const std::uint8_t* down_codes,
                  const __nv_bfloat16* down_scales, __nv_bfloat16* Xn, float* inj,
                  __nv_bfloat16* r, cudaStream_t stream, bool is_int8, bool is_h64, __nv_bfloat16* /*mix_h64_out*/) {
    if (tokens <= 0 || tokens > kGrNormDownMaxTokens)
        throw std::invalid_argument("gr_norm_down: tokens must be in [1, 16]");
    if (X == nullptr || hc_norm == nullptr || Xn == nullptr || down_codes == nullptr ||
        down_scales == nullptr || r == nullptr || (inject != nullptr && inj == nullptr)) {
        throw std::invalid_argument("gr_norm_down: null pointer");
    }
    if (!aligned16(X) || !aligned16(hc_norm) || !aligned16(Xn) || !aligned16(down_codes) ||
        (inject != nullptr && (!aligned16(inject) || !aligned16(inj)))) {
        throw std::invalid_argument("gr_norm_down: pointers must be 16-byte aligned");
    }
    if (inject != nullptr) {
        if (is_int8 && is_h64) dispatch_norm_down<true, true, true>(X, tokens, hc_norm, inject, down_codes, down_scales, Xn, inj, r, stream);
        else if (is_int8) dispatch_norm_down<true, true, false>(X, tokens, hc_norm, inject, down_codes, down_scales, Xn, inj, r, stream);
        else dispatch_norm_down<true, false, false>(X, tokens, hc_norm, inject, down_codes, down_scales, Xn, inj, r, stream);
    } else {
        if (is_int8 && is_h64) dispatch_norm_down<false, true, true>(X, tokens, hc_norm, nullptr, down_codes, down_scales, Xn, nullptr, r, stream);
        else if (is_int8) dispatch_norm_down<false, true, false>(X, tokens, hc_norm, nullptr, down_codes, down_scales, Xn, nullptr, r, stream);
        else dispatch_norm_down<false, false, false>(X, tokens, hc_norm, nullptr, down_codes, down_scales, Xn, nullptr, r, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
