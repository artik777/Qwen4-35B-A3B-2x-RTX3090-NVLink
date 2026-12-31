// GDN prefill recurrence (Wave 39A): chunked WY32 (kBT=32) form with L2-resident 256-token
// macro-stripes (~3.2 MiB workspace on 6 MiB L2 RTX 3090), optional fused Conv1D+SiLU+gating
// directly from qkvz/ab (zero conv_out HBM round-trip), 128-CTA kVTile=16 4-warp chunk_scan
// (27.6 KiB SMEM -> 3 CTAs/SM saturating all 82 SMs on sm_86), FP32 WY forward substitution,
// FP32 register-resident state S, and exact per-token FP32 recurrence for the <32-token tail.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/layout.h"
#include "kernels/gdn/recurrent.cuh"

#include "core/device.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace gdn {

struct DirectParams {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    std::int64_t qk_ld;
    const __nv_bfloat16* v;
    std::int64_t v_ld;
    const float* g;
    const float* beta;
    const GdnStateScalar* state_read;
    GdnStateScalar* state_write;
    __nv_bfloat16* out;
    std::int32_t width;
};

__device__ __forceinline__ void load_normalized_lane(float (&key)[kQkPerLane],
                                                     const __nv_bfloat16* base,
                                                     std::uint32_t dqk_base, int lane) {
    const RawQkLane raw = load_raw_qk_lane(base, dqk_base);
    const float scale   = head_l2_scale(lane_sumsq(raw.value), lane);
#pragma unroll
    for (int c = 0; c < kQkPerLane; ++c) { key[c] = raw.value[c] * scale; }
}

__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdn_direct_kernel(const __grid_constant__ DirectParams p) {
    const int lane                 = static_cast<int>(threadIdx.x);
    const int warp                 = static_cast<int>(threadIdx.y);
    const std::uint32_t value_head = blockIdx.x;
    const std::uint32_t qk_head    = value_head / kGroup;
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(blockIdx.z * kBlockDv + warp * kDvPerWarp);
    const std::uint32_t dqk_base = static_cast<std::uint32_t>(lane * kQkPerLane);
    const std::int64_t head_offset = static_cast<std::int64_t>(value_head) * kStateDim * kStateDim;
    const int owned_row            = (lane >> 3) & (kDvPerWarp - 1);

    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, p.state_read + head_offset, dv_base, dqk_base);

    for (std::int32_t token = 0; token < p.width; ++token) {
        float key[kQkPerLane];
        load_normalized_lane(key, p.k + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        const std::int64_t gate = static_cast<std::int64_t>(token) * kValueHeadCount + value_head;
        const float alpha       = expf(p.g[gate]);
        const float beta        = p.beta[gate];
        const float v_r = __bfloat162float(p.v[token * p.v_ld + value_head * kStateDim + dv_base +
                                               owned_row]);

        float partial[kDvPerWarp];
        row_partials(state, key, partial);
        const float owned_delta = gdn_delta(beta, v_r, alpha, gdn_row_sums(partial, lane));
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float delta = __shfl_sync(kFullWarpMask, owned_delta, r * 8);
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                state[r][c] = gdn_update(alpha, state[r][c], delta, key[c]);
            }
        }

        float query[kQkPerLane];
        load_normalized_lane(query, p.q + token * p.qk_ld + qk_head * kStateDim, dqk_base, lane);
        row_partials(state, query, partial);
        const float attn_val = gdn_row_sums(partial, lane);
        if ((lane & 7) == 0) {
            p.out[static_cast<std::int64_t>(token) * gdn_dims::kValueDim +
                  static_cast<std::int64_t>(value_head) * kStateDim + dv_base + owned_row] =
                __float2bfloat16(attn_val * kOutputScale);
        }
    }
    store_state_tile(state, p.state_write + head_offset, dv_base, dqk_base);
}

} // namespace gdn

namespace {

constexpr int kChunk        = 32;
constexpr int kBT           = kChunk;
constexpr int kQkHeads      = gdn_dims::kQkHeads;
constexpr int kValueHeads   = gdn_dims::kValueHeads;
constexpr int kKeyDim       = gdn_dims::kKeyDim;
constexpr int kValueDim     = gdn_dims::kValueDim;
constexpr int kConvChannels = gdn_dims::kConvChannels;
constexpr int kQkvzLd       = gdn_dims::kQkvzLd;
constexpr int kAbLd         = gdn_dims::kAbLd;
constexpr int kD            = 128;
constexpr int kPadD         = kD + 8;       // 136 bf16 = 272 B (16B aligned, conflict-free ldmatrix)
constexpr int kPadA         = kBT + 8;      // 40 bf16  = 80 B
constexpr int kVTile        = 16;           // 16 value rows/CTA -> 16*8 = 128 CTAs on TP2 (saturates 82 SMs!)
constexpr int kPadV         = kVTile + 8;   // 24 bf16  = 48 B
constexpr int kPrepThreads  = 256;          // 8 warps
constexpr int kScanThreads  = 128;          // 4 warps (3 CTAs/SM @ 27.6 KiB SMEM!)
constexpr int kQkGroup      = kValueHeads / kQkHeads;  // 2 value heads per Q/K head
// 8 chunks = 256 tokens -> ~3.1 MiB workspace under TP2, 100% L2-resident on RTX 3090 6 MiB L2!
constexpr int kStripeChunks = 16;
constexpr int kStripeTokens = kStripeChunks * kBT;
constexpr std::size_t kAlign = 256;

static_assert(kValueHeads % kQkHeads == 0);
static_assert(kD % kVTile == 0);
static_assert(kBT == 32 && kD == 128);

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("gdn_prefill: ") + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

__device__ __forceinline__ std::uint32_t pack_bf2(float lo, float hi) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const std::uint32_t*>(&p);
}

__device__ __forceinline__ float2 unpack_bf2(std::uint32_t u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

__device__ __forceinline__ __half float_to_f16_sat(float x) {
    return __float2half_rn(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

__device__ __forceinline__ std::uint32_t pack_f16x2_sat(float lo, float hi) {
    const __half2 p = __floats2half2_rn(fminf(fmaxf(lo, -65504.0f), 65504.0f),
                                        fminf(fmaxf(hi, -65504.0f), 65504.0f));
    return *reinterpret_cast<const std::uint32_t*>(&p);
}

__device__ __forceinline__ float2 unpack_f16x2(std::uint32_t u) {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

__device__ __forceinline__ float conv4_silu_f(float4 w, __nv_bfloat16 x0, __nv_bfloat16 x1,
                                              __nv_bfloat16 x2, __nv_bfloat16 x3) {
    float acc = w.x * __bfloat162float(x0);
    acc       = fmaf(w.y, __bfloat162float(x1), acc);
    acc       = fmaf(w.z, __bfloat162float(x2), acc);
    acc       = fmaf(w.w, __bfloat162float(x3), acc);
    return silu(acc);
}

struct ChunkBuffers {
    __nv_bfloat16* qn;   // [C][kQkHeads][32][128]
    __nv_bfloat16* kn;   // [C][kQkHeads][32][128]
    __nv_bfloat16* U;    // [C][kValueHeads][32][128]
    __nv_bfloat16* W;    // [C][kValueHeads][32][128]
    __nv_bfloat16* aqk;  // [C][kValueHeads][32][32]
    float* eg;           // [C][kValueHeads][32]
    float* ekd;          // [C][kValueHeads][32]
    float* dlast;        // [C][kValueHeads]
};

struct PrefillLayout {
    gdn::LayoutRegion qn, kn, U, W, aqk, eg, ekd, dlast;
    std::size_t total = 0;
};

PrefillLayout plan_prefill(std::int32_t tokens) {
    PrefillLayout layout{};
    const std::int32_t full = std::min(tokens / kChunk * kChunk, kStripeTokens);
    if (full == 0) { return layout; }
    const std::size_t chunks = static_cast<std::size_t>(full / kChunk);
    gdn::LayoutBuilder b;
    layout.qn    = b.add(chunks * kQkHeads * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN qn");
    layout.kn    = b.add(chunks * kQkHeads * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN kn");
    layout.U     = b.add(chunks * kValueHeads * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN U");
    layout.W     = b.add(chunks * kValueHeads * kBT * kD * sizeof(__nv_bfloat16), kAlign, "GDN W");
    layout.aqk   = b.add(chunks * kValueHeads * kBT * kBT * sizeof(__nv_bfloat16), kAlign, "GDN Aqk");
    layout.eg    = b.add(chunks * kValueHeads * kBT * sizeof(float), kAlign, "GDN e^G");
    layout.ekd   = b.add(chunks * kValueHeads * kBT * sizeof(float), kAlign, "GDN key decay");
    layout.dlast = b.add(chunks * kValueHeads * sizeof(float), kAlign, "GDN chunk decay");
    layout.total = b.finish(kAlign, "GDN prefill workspace");
    return layout;
}

// ---------------------------------------------------------------------------------------------
// Stage 1: WY32 prepare (20.2 KiB SMEM -> 4 CTAs/SM on sm_86).
// When FusedConv == true, reads qkvz + conv_w + conv_state_in + ab + A_log + dt_bias directly,
// skipping standalone gdn_conv_prefill and gdn_gating completely.

struct PrepareSmem {
    static constexpr int kKsBytes    = kBT * kPadD * sizeof(__nv_bfloat16);  // 8704 B
    static constexpr int kQsBytes    = kBT * kPadD * sizeof(__nv_bfloat16);  // 8704 B (>= 32*32*4)
    static constexpr int kKkLowElems = kBT * (kBT - 1) / 2;                  // 496 floats
    static constexpr int kKkLowBytes = kKkLowElems * sizeof(float);          // 1984 B (16B aligned)
    static constexpr int kOffKs      = 0;
    static constexpr int kOffQs      = kOffKs + kKsBytes;
    static constexpr int kOffKkLow   = kOffQs + kQsBytes;
    static constexpr int kOffG       = kOffKkLow + kKkLowBytes;
    static constexpr int kOffBt      = kOffG + kQkGroup * kBT * sizeof(float);
    static constexpr int kOffBtEg    = kOffBt + kQkGroup * kBT * sizeof(float);
    static constexpr int kTotalBytes = kOffBtEg + kQkGroup * kBT * sizeof(float);  // 20160 B
};
static_assert(PrepareSmem::kQsBytes >= kBT * kBT * static_cast<int>(sizeof(float)));
static_assert(PrepareSmem::kTotalBytes <= 24 * 1024);

__device__ __forceinline__ int tri_idx(int r, int j) { return ((r * (r - 1)) >> 1) + j; }

template <bool FusedConv>
__global__ void __launch_bounds__(kPrepThreads, 2)
    chunk_prepare_kernel(const __nv_bfloat16* __restrict__ in_ptr,  // conv_out if !FusedConv, else qkvz (base at global t=0)
                         std::int32_t stripe_off,                   // global token offset of chunk 0
                         const float* __restrict__ conv_w,
                         const __nv_bfloat16* __restrict__ conv_state_in,
                         const float* __restrict__ g_or_ab,         // g if !FusedConv, else ab (base at global t=0)
                         const float* __restrict__ beta_or_alog,    // beta if !FusedConv, else A_log
                         const float* __restrict__ dt_bias,
                         ChunkBuffers ws) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* const Ks     = reinterpret_cast<__nv_bfloat16*>(smem_raw + PrepareSmem::kOffKs);
    auto* const Qs     = reinterpret_cast<__nv_bfloat16*>(smem_raw + PrepareSmem::kOffQs);
    auto* const L      = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffQs);
    auto* const KkLow  = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffKkLow);
    auto* const G_all  = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffG);
    auto* const Bt_all = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffBt);
    auto* const BE_all = reinterpret_cast<float*>(smem_raw + PrepareSmem::kOffBtEg);

    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const int chunk          = static_cast<int>(blockIdx.x);
    const int qh             = static_cast<int>(blockIdx.y);
    const std::int64_t t_loc = static_cast<std::int64_t>(chunk) * kBT;
    const std::int64_t t_abs = static_cast<std::int64_t>(stripe_off) + t_loc;

    __nv_bfloat16* const kn_dst =
        ws.kn + (static_cast<std::int64_t>(chunk) * kQkHeads + qh) * (kBT * kD);
    __nv_bfloat16* const qn_dst =
        ws.qn + (static_cast<std::int64_t>(chunk) * kQkHeads + qh) * (kBT * kD);

    // 1. Q & K load (+ fused Conv1D+SiLU when FusedConv) + L2-norm -> SMEM & ws.qn/ws.kn.
    const std::uint32_t d = static_cast<std::uint32_t>(lane * 4);
    if constexpr (FusedConv) {
        // 8 warps x 2 halves (Q / K): each warp handles 4 tokens of either Q or K?
        // Better: warps 0..3 handle Q (8 tokens/warp), warps 4..7 handle K (8 tokens/warp)!
        // Each warp preloads its 4 channel conv weights ONCE and shifts 4-tap taps across its 8 rows!
        const bool is_q          = (warp < 4);
        const int w_sub          = warp & 3;
        const int r_beg          = w_sub * 8;
        const std::int64_t cbase = (is_q ? 0 : kKeyDim) + static_cast<std::int64_t>(qh) * kD + d;
        float4 cw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { cw[i] = load_vec<float4>(conv_w + (cbase + i) * 4); }

        auto load_tap4 = [&](std::int64_t gt, __nv_bfloat16 (&dst)[4]) {
            const __nv_bfloat16* ptr = (gt < 0)
                ? (conv_state_in + (3 + gt) * kConvChannels + cbase)
                : (in_ptr + gt * kQkvzLd + cbase);
            const uint2 v = load_vec<uint2>(ptr);
            const auto* b = reinterpret_cast<const __nv_bfloat16*>(&v);
            dst[0] = b[0]; dst[1] = b[1]; dst[2] = b[2]; dst[3] = b[3];
        };

        __nv_bfloat16 h0[4], h1[4], h2[4], h3[4];
        const std::int64_t gt0 = t_abs + r_beg;
        load_tap4(gt0 - 3, h0);
        load_tap4(gt0 - 2, h1);
        load_tap4(gt0 - 1, h2);

#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = r_beg + step;
            load_tap4(gt0 + step, h3);
            float val[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { val[i] = conv4_silu_f(cw[i], h0[i], h1[i], h2[i], h3[i]); }
            const float scale  = gdn::head_l2_scale(gdn::lane_sumsq(val), lane);
            const uint2 packed = make_uint2(pack_f16x2_sat(val[0] * scale, val[1] * scale),
                                            pack_f16x2_sat(val[2] * scale, val[3] * scale));
            store_vec((is_q ? Qs : Ks) + r * kPadD + d, packed);
            store_vec((is_q ? qn_dst : kn_dst) + r * kD + d, packed);
#pragma unroll
            for (int i = 0; i < 4; ++i) { h0[i] = h1[i]; h1[i] = h2[i]; h2[i] = h3[i]; }
        }
    } else {
        for (int row = warp; row < 2 * kBT; row += 8) {
            const bool is_q          = row >= kBT;
            const int r              = is_q ? row - kBT : row;
            const std::int64_t off   = (t_loc + r) * kConvChannels + (is_q ? 0 : kKeyDim) + qh * kD;
            const gdn::RawQkLane raw = gdn::load_raw_qk_lane(in_ptr + off, d);
            const float scale        = gdn::head_l2_scale(gdn::lane_sumsq(raw.value), lane);
            const uint2 packed       = make_uint2(pack_f16x2_sat(raw.value[0] * scale, raw.value[1] * scale),
                                                  pack_f16x2_sat(raw.value[2] * scale, raw.value[3] * scale));
            store_vec((is_q ? Qs : Ks) + r * kPadD + d, packed);
            store_vec((is_q ? qn_dst : kn_dst) + r * kD + d, packed);
        }
    }

    // 2. Single-warp prefix sum per value head (2 warps = kQkGroup * 32 threads, zero sync!).
    static_assert(kQkGroup * kBT <= kPrepThreads);
    if (tid < kQkGroup * kBT) {
        const int gh = warp;  // 0 or 1
        const int tt = lane;  // 0..31
        const int h  = qh * kQkGroup + gh;
        float gv, bv;
        if constexpr (FusedConv) {
            const float* ab_row = g_or_ab + (t_abs + tt) * kAbLd;
            const float av      = ab_row[h];
            const float b_raw   = ab_row[kValueHeads + h];
            gv                  = -expf(beta_or_alog[h]) * softplus(av + dt_bias[h]);
            bv                  = sigmoid(b_raw);
        } else {
            gv = g_or_ab[(t_loc + tt) * kValueHeads + h];
            bv = beta_or_alog[(t_loc + tt) * kValueHeads + h];
        }
        Bt_all[tid] = bv;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, gv, off);
            if (tt >= off) { gv += prev; }
        }
        const float glast = __shfl_sync(0xffffffffu, gv, kBT - 1);
        const float eg    = expf(gv);
        G_all[tid]        = gv;
        BE_all[tid]       = bv * eg;
        const std::int64_t ch = static_cast<std::int64_t>(chunk) * kValueHeads + h;
        ws.eg[ch * kBT + tt]  = eg;
        ws.ekd[ch * kBT + tt] = expf(glast - gv);
        if (tt == 0) { ws.dlast[ch] = expf(glast); }
    }
    __syncthreads();  // Ks, Qs, G_all, Bt_all, BE_all ready.

    // 3. K K^T and Q K^T (32 x 32): 2 M-warps (16 rows each) x 4 N-warps (8 cols each) = 8 warps.
    {
        const int wt = warp >> 2;  // 0..1
        const int wn = warp & 3;   // 0..3
        const int mg = lane >> 2;
        const int mc = lane & 3;
        float kk[4] = {};
        float qk[4] = {};
        const int a_row = wt * 16 + (lane & 15);
        const int b_row = wn * 8 + (lane & 7);
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
            const int a_col = ks * 16 + (lane >> 4) * 8;
            const int b_col = ks * 16 + ((lane >> 3) & 1) * 8;
            unsigned ak0, ak1, ak2, ak3, aq0, aq1, aq2, aq3, b0, b1;
            ldmatrix_x4(ak0, ak1, ak2, ak3, smem_addr(Ks + a_row * kPadD + a_col));
            ldmatrix_x4(aq0, aq1, aq2, aq3, smem_addr(Qs + a_row * kPadD + a_col));
            ldmatrix_x2(b0, b1, smem_addr(Ks + b_row * kPadD + b_col));
            mma_f16(kk[0], kk[1], kk[2], kk[3], ak0, ak1, ak2, ak3, b0, b1);
            mma_f16(qk[0], qk[1], qk[2], qk[3], aq0, aq1, aq2, aq3, b0, b1);
        }
        __syncthreads();  // Qs is now free and aliased by L[32][32].

        const int r0 = wt * 16 + mg;
        const int r1 = r0 + 8;
        const int j0 = wn * 8 + 2 * mc;
        const int j1 = j0 + 1;
        if (r0 > j0) KkLow[tri_idx(r0, j0)] = kk[0];
        if (r0 > j1) KkLow[tri_idx(r0, j1)] = kk[1];
        if (r1 > j0) KkLow[tri_idx(r1, j0)] = kk[2];
        if (r1 > j1) KkLow[tri_idx(r1, j1)] = kk[3];

#pragma unroll
        for (int gh = 0; gh < kQkGroup; ++gh) {
            const int h                  = qh * kQkGroup + gh;
            const std::int64_t ch        = static_cast<std::int64_t>(chunk) * kValueHeads + h;
            const float* const G         = G_all + gh * kBT;
            const float* const Bt        = Bt_all + gh * kBT;
            __nv_bfloat16* const aqk_dst = ws.aqk + ch * (kBT * kBT);
            const float gr0 = G[r0], gr1 = G[r1];
            const float br0 = Bt[r0], br1 = Bt[r1];
            const float gj0 = G[j0], gj1 = G[j1];
            const float d00 = r0 >= j0 ? expf(gr0 - gj0) : 0.0f;
            const float d01 = r0 >= j1 ? expf(gr0 - gj1) : 0.0f;
            const float d10 = r1 >= j0 ? expf(gr1 - gj0) : 0.0f;
            const float d11 = r1 >= j1 ? expf(gr1 - gj1) : 0.0f;
            if (gh == 0) {
                store_vec(L + r0 * kBT + j0,
                          make_float2(r0 > j0 ? br0 * kk[0] * d00 : 0.0f,
                                      r0 > j1 ? br0 * kk[1] * d01 : 0.0f));
                store_vec(L + r1 * kBT + j0,
                          make_float2(r1 > j0 ? br1 * kk[2] * d10 : 0.0f,
                                      r1 > j1 ? br1 * kk[3] * d11 : 0.0f));
            }
            store_vec(aqk_dst + r0 * kBT + j0,
                      pack_f16x2_sat(r0 >= j0 ? qk[0] * d00 : 0.0f,
                               r0 >= j1 ? qk[1] * d01 : 0.0f));
            store_vec(aqk_dst + r1 * kBT + j0,
                      pack_f16x2_sat(r1 >= j0 ? qk[2] * d10 : 0.0f,
                               r1 >= j1 ? qk[3] * d11 : 0.0f));
        }
    }
    __syncthreads();  // L for gh = 0 and KkLow visible.

    // 4. Exact FP32 32x32 WY forward substitution (cols 0..127 -> U, cols 128..255 -> W).
    const bool is_u = tid < kD;
    const int col   = tid & (kD - 1);

    for (int gh = 0; gh < kQkGroup; ++gh) {
        const int h           = qh * kQkGroup + gh;
        const std::int64_t ch = static_cast<std::int64_t>(chunk) * kValueHeads + h;
        const float* const G  = G_all + gh * kBT;
        const float* const Bt = Bt_all + gh * kBT;
        const float* const BE = BE_all + gh * kBT;

        if (gh > 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int idx = tid + k * kPrepThreads;
                const int r   = idx >> 5;
                const int j   = idx & 31;
                L[idx]        = (r > j) ? Bt[r] * KkLow[tri_idx(r, j)] * expf(G[r] - G[j]) : 0.0f;
            }
            __syncthreads();
        }

        __nv_bfloat16* const dst = (is_u ? ws.U : ws.W) + ch * (kBT * kD) + col;
        float x[kBT - 1];

        if constexpr (FusedConv) {
            if (is_u) {
                const std::int64_t vc =
                    2 * kKeyDim + static_cast<std::int64_t>(h) * kD + col;
                const float4 wv = load_vec<float4>(conv_w + vc * 4);
                auto ld_v = [&](std::int64_t gt) -> __nv_bfloat16 {
                    return (gt < 0) ? conv_state_in[(3 + gt) * kConvChannels + vc]
                                    : in_ptr[gt * kQkvzLd + vc];
                };
                __nv_bfloat16 v0 = ld_v(t_abs - 3);
                __nv_bfloat16 v1 = ld_v(t_abs - 2);
                __nv_bfloat16 v2 = ld_v(t_abs - 1);
#pragma unroll
                for (int i = 0; i < kBT; ++i) {
                    const __nv_bfloat16 v3 = ld_v(t_abs + i);
                    float rhs = Bt[i] * conv4_silu_f(wv, v0, v1, v2, v3);
                    v0 = v1; v1 = v2; v2 = v3;
#pragma unroll
                    for (int j = 0; j < i; ++j) { rhs = fmaf(-L[i * kBT + j], x[j], rhs); }
                    if (i < kBT - 1) { x[i] = rhs; }
                    reinterpret_cast<__half*>(dst)[i * kD] = float_to_f16_sat(rhs);
                }
            } else {
#pragma unroll
                for (int i = 0; i < kBT; ++i) {
                    float rhs = BE[i] * __half2float(reinterpret_cast<const __half*>(Ks)[i * kPadD + col]);
#pragma unroll
                    for (int j = 0; j < i; ++j) { rhs = fmaf(-L[i * kBT + j], x[j], rhs); }
                    if (i < kBT - 1) { x[i] = rhs; }
                    reinterpret_cast<__half*>(dst)[i * kD] = float_to_f16_sat(rhs);
                }
            }
        } else {
            const __nv_bfloat16* const vcol =
                in_ptr + 2 * kKeyDim + t_loc * kConvChannels + static_cast<std::int64_t>(h) * kD + col;
#pragma unroll
            for (int i = 0; i < kBT; ++i) {
                float rhs = is_u
                    ? Bt[i] * __bfloat162float(vcol[static_cast<std::int64_t>(i) * kConvChannels])
                    : BE[i] * __half2float(reinterpret_cast<const __half*>(Ks)[i * kPadD + col]);
#pragma unroll
                for (int j = 0; j < i; ++j) { rhs = fmaf(-L[i * kBT + j], x[j], rhs); }
                if (i < kBT - 1) { x[i] = rhs; }
                reinterpret_cast<__half*>(dst)[i * kD] = float_to_f16_sat(rhs);
            }
        }
        if (gh + 1 < kQkGroup) { __syncthreads(); }
    }
}

// Tiny trailing conv_state_out copy for fused path when tokens >= 32 (copies last 3 rows of qkvz).
__global__ void conv_state_tail_copy_kernel(const __nv_bfloat16* __restrict__ qkvz,
                                            __nv_bfloat16* __restrict__ conv_state_out,
                                            std::int32_t tokens) {
    const std::int64_t c8 = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (c8 >= kConvChannels) return;
    const int s = static_cast<int>(blockIdx.y);  // 0, 1, 2
    const std::int64_t gt = static_cast<std::int64_t>(tokens) - 3 + s;
    const uint4 v = load_vec<uint4>(qkvz + gt * kQkvzLd + c8);
    store_vec(conv_state_out + static_cast<std::int64_t>(s) * kConvChannels + c8, v);
}

// ---------------------------------------------------------------------------------------------
// Stage 2: 128-CTA kVTile=16 4-warp WY32 chunk_scan (27.6 KiB SMEM -> 3 CTAs/SM on RTX 3090!).

struct ScanSmem {
    static constexpr int kSBytes     = kVTile * kPadD * sizeof(__nv_bfloat16);  // 4352 B
    static constexpr int kBufBytes   = kBT * kPadD * sizeof(__nv_bfloat16);     // 8704 B
    static constexpr int kABytes     = kBT * kPadA * sizeof(__nv_bfloat16);     // 2560 B
    static constexpr int kVnBytes    = kBT * kPadV * sizeof(__nv_bfloat16);     // 1536 B
    static constexpr int kOffS       = 0;
    static constexpr int kOffBuf0    = kOffS + kSBytes;
    static constexpr int kOffBuf1    = kOffBuf0 + kBufBytes;
    static constexpr int kOffA       = kOffBuf1 + kBufBytes;
    static constexpr int kOffVn      = kOffA + kABytes;
    static constexpr int kOffVnDec   = kOffVn + kVnBytes;
    static constexpr int kOffEg      = kOffVnDec + kVnBytes;
    static constexpr int kOffEkd     = kOffEg + kBT * sizeof(float);
    static constexpr int kTotalBytes = kOffEkd + kBT * sizeof(float);           // 27648 B
};
static_assert(ScanSmem::kTotalBytes <= 32 * 1024);

__device__ __forceinline__ void cp_tile_32x128(__nv_bfloat16* dst,
                                               const __nv_bfloat16* __restrict__ src, int tid) {
    // 32 * 16 = 512 chunks of 16 bytes -> 4 chunks per thread across 128 threads.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * kScanThreads;
        const int r   = idx >> 4;
        const int c8  = (idx & 15) << 3;
        cp_async<16, Cache::ca>(dst + r * kPadD + c8, src + r * kD + c8);
    }
}

__device__ __forceinline__ void cp_tile_32x32(__nv_bfloat16* dst,
                                              const __nv_bfloat16* __restrict__ src, int tid) {
    // 32 * 4 = 128 chunks of 16 bytes -> 1 chunk per thread across 128 threads!
    const int r  = tid >> 2;
    const int c8 = (tid & 3) << 3;
    cp_async<16, Cache::ca>(dst + r * kPadA + c8, src + r * kBT + c8);
}

__global__ void __launch_bounds__(kScanThreads, 3)
    chunk_scan_kernel(const GdnStateScalar* state_in, GdnStateScalar* state_out, __nv_bfloat16* __restrict__ out,
                      ChunkBuffers ws, int chunks) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* const S_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffS);
    auto* const buf0   = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffBuf0);
    auto* const buf1   = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffBuf1);
    auto* const A_bf16 = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffA);
    auto* const Vn     = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffVn);
    auto* const Vn_dec = reinterpret_cast<__nv_bfloat16*>(smem_raw + ScanSmem::kOffVnDec);
    auto* const eg     = reinterpret_cast<float*>(smem_raw + ScanSmem::kOffEg);
    auto* const ekd    = reinterpret_cast<float*>(smem_raw + ScanSmem::kOffEkd);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;
    const int mg   = lane >> 2;
    const int mc   = lane & 3;
    const int h    = static_cast<int>(blockIdx.x);
    const int qh   = h / kQkGroup;
    const int v0   = static_cast<int>(blockIdx.y) * kVTile;
    const std::int64_t state_base = (static_cast<std::int64_t>(h) * kD + v0) * kD;

    // Phase (c) warp mapping for S[16][128]: 1 V-warp x 4 K-warps (32 cols = 4 n-tiles each).
    const int wk = warp;
    // Phase (a)/(b) warp mapping for [32][16]: 2 T-warps (16 tokens) x 2 V-warps (8 cols = 1 n-tile).
    const int wt  = warp >> 1;
    const int wvn = warp & 1;

    float s_reg[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int sr0 = mg;
        const int sr1 = sr0 + 8;
        const int sc  = wk * 32 + nt * 8 + 2 * mc;
        const __half2 h_lo = load_vec<__half2>(state_in + state_base + sr0 * kD + sc);
        const __half2 h_hi = load_vec<__half2>(state_in + state_base + sr1 * kD + sc);
        const float2 v_lo  = __half22float2(h_lo);
        const float2 v_hi  = __half22float2(h_hi);
        s_reg[nt][0] = v_lo.x;
        s_reg[nt][1] = v_lo.y;
        s_reg[nt][2] = v_hi.x;
        s_reg[nt][3] = v_hi.y;
    }

    // Kick off chunk 0 W load into buf0.
    cp_tile_32x128(buf0, ws.W + static_cast<std::int64_t>(h) * (kBT * kD), tid);
    cp_commit();

    const int tr0 = wt * 16 + mg;
    const int tr1 = tr0 + 8;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const std::int64_t ch  = static_cast<std::int64_t>(chunk) * kValueHeads + h;
        const std::int64_t cqh = static_cast<std::int64_t>(chunk) * kQkHeads + qh;
        const std::int64_t t0  = static_cast<std::int64_t>(chunk) * kBT;

        // Overlap S FP32->BF16 packing and eg/ekd loads with W[chunk] copy.
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int sr0 = mg;
            const int sr1 = sr0 + 8;
            const int sc  = wk * 32 + nt * 8 + 2 * mc;
            store_vec(S_bf16 + sr0 * kPadD + sc, pack_f16x2_sat(s_reg[nt][0], s_reg[nt][1]));
            store_vec(S_bf16 + sr1 * kPadD + sc, pack_f16x2_sat(s_reg[nt][2], s_reg[nt][3]));
        }
        if (tid < kBT) {
            eg[tid]  = ws.eg[ch * kBT + tid];
            ekd[tid] = ws.ekd[ch * kBT + tid];
        }

        // Prefetch Q[chunk] -> buf1 and Aqk[chunk] -> A_bf16 while running Phase (a).
        cp_tile_32x128(buf1, ws.qn + cqh * (kBT * kD), tid);
        cp_tile_32x32(A_bf16, ws.aqk + ch * (kBT * kBT), tid);
        cp_commit();

        cp_wait<1>();
        __syncthreads();

        // (a) v_new = U - W S^T (each warp owns 16 tokens x 8 V-cols).
        const float dl = ws.dlast[ch];
        {
            const __nv_bfloat16* const u_base = ws.U + ch * (kBT * kD) + v0;
            const int vc = wvn * 8 + 2 * mc;
            const std::uint32_t u0_bits = load_vec<std::uint32_t>(u_base + tr0 * kD + vc);
            const std::uint32_t u1_bits = load_vec<std::uint32_t>(u_base + tr1 * kD + vc);

            float acc[4] = {};
            const int a_row  = wt * 16 + (lane & 15);
            const int a_col0 = (lane >> 4) * 8;
            const int b_row  = wvn * 8 + (lane & 7);
            const int b_col0 = ((lane >> 3) & 1) * 8;
            unsigned a[2][4], b[2][2];
            ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3],
                        smem_addr(buf0 + a_row * kPadD + a_col0));
            ldmatrix_x2(b[0][0], b[0][1], smem_addr(S_bf16 + b_row * kPadD + b_col0));
#pragma unroll
            for (int ks = 0; ks < kD / 16; ++ks) {
                const int cur = ks & 1;
                if (ks + 1 < kD / 16) {
                    const int nxt = cur ^ 1;
                    ldmatrix_x4(a[nxt][0], a[nxt][1], a[nxt][2], a[nxt][3],
                                smem_addr(buf0 + a_row * kPadD + (ks + 1) * 16 + a_col0));
                    ldmatrix_x2(b[nxt][0], b[nxt][1],
                                smem_addr(S_bf16 + b_row * kPadD + (ks + 1) * 16 + b_col0));
                }
                mma_f16(acc[0], acc[1], acc[2], acc[3],
                         a[cur][0], a[cur][1], a[cur][2], a[cur][3], b[cur][0], b[cur][1]);
            }

            const float2 u0 = unpack_f16x2(u0_bits);
            const float2 u1 = unpack_f16x2(u1_bits);
            const float vn00 = u0.x - acc[0];
            const float vn01 = u0.y - acc[1];
            const float vn10 = u1.x - acc[2];
            const float vn11 = u1.y - acc[3];
            const float d0   = ekd[tr0];
            const float d1   = ekd[tr1];
            store_vec(Vn + tr0 * kPadV + vc, pack_f16x2_sat(vn00, vn01));
            store_vec(Vn + tr1 * kPadV + vc, pack_f16x2_sat(vn10, vn11));
            store_vec(Vn_dec + tr0 * kPadV + vc, pack_f16x2_sat(vn00 * d0, vn01 * d0));
            store_vec(Vn_dec + tr1 * kPadV + vc, pack_f16x2_sat(vn10 * d1, vn11 * d1));
        }

        __syncthreads();  // Done reading buf0 (W) and writing Vn.
        cp_tile_32x128(buf0, ws.kn + cqh * (kBT * kD), tid);
        cp_commit();

        cp_wait<1>();
        __syncthreads();  // Q[chunk] in buf1 and Aqk[chunk] in A_bf16 ready.

        // (b) o = scale * (eg * (Q S^T) + Aqk Vn).
        {
            float o[4] = {};
            const int a_row  = wt * 16 + (lane & 15);
            const int a_col0 = (lane >> 4) * 8;
            const int b_row  = wvn * 8 + (lane & 7);
            const int b_col0 = ((lane >> 3) & 1) * 8;
            unsigned a[2][4], b[2][2];
            ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3],
                        smem_addr(buf1 + a_row * kPadD + a_col0));
            ldmatrix_x2(b[0][0], b[0][1], smem_addr(S_bf16 + b_row * kPadD + b_col0));
#pragma unroll
            for (int ks = 0; ks < kD / 16; ++ks) {
                const int cur = ks & 1;
                if (ks + 1 < kD / 16) {
                    const int nxt = cur ^ 1;
                    ldmatrix_x4(a[nxt][0], a[nxt][1], a[nxt][2], a[nxt][3],
                                smem_addr(buf1 + a_row * kPadD + (ks + 1) * 16 + a_col0));
                    ldmatrix_x2(b[nxt][0], b[nxt][1],
                                smem_addr(S_bf16 + b_row * kPadD + (ks + 1) * 16 + b_col0));
                }
                mma_f16(o[0], o[1], o[2], o[3],
                         a[cur][0], a[cur][1], a[cur][2], a[cur][3], b[cur][0], b[cur][1]);
            }
            const float eg0 = eg[tr0];
            const float eg1 = eg[tr1];
            o[0] *= eg0; o[1] *= eg0;
            o[2] *= eg1; o[3] *= eg1;

            // Causal skip: Aqk is lower-triangular -> wt=0 runs ks=0, wt=1 runs ks=0..1.
            for (int ks = 0; ks <= wt; ++ks) {
                unsigned a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3,
                            smem_addr(A_bf16 + a_row * kPadA + ks * 16 + a_col0));
                ldmatrix_x2_t(b0, b1,
                              smem_addr(Vn + (ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)) * kPadV +
                                        wvn * 8));
                mma_f16(o[0], o[1], o[2], o[3], a0, a1, a2, a3, b0, b1);
            }
            const std::int64_t h_col = static_cast<std::int64_t>(h) * kD + v0;
            const int vc             = wvn * 8 + 2 * mc;
            store_vec(out + (t0 + tr0) * kValueDim + h_col + vc,
                      pack_bf2(o[0] * gdn::kOutputScale, o[1] * gdn::kOutputScale));
            store_vec(out + (t0 + tr1) * kValueDim + h_col + vc,
                      pack_bf2(o[2] * gdn::kOutputScale, o[3] * gdn::kOutputScale));
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] *= dl;
            s_reg[nt][1] *= dl;
            s_reg[nt][2] *= dl;
            s_reg[nt][3] *= dl;
        }

        cp_wait<0>();
        __syncthreads();  // K[chunk] ready in buf0.

        // (c) S = S e^{G_31} + Vn_dec^T K in FP32 registers (only 2 K-iterations for kBT=32).
        {
            const int vn_r0 = (lane & 7) + ((lane >> 4) << 3);
            const int vn_c  = ((lane >> 3) & 1) * 8;
            const int k_r0  = (lane & 7) + (((lane >> 3) & 1) << 3);
            const int k_c0  = wk * 32 + (lane >> 4) * 8;
#pragma unroll
            for (int ks = 0; ks < kBT / 16; ++ks) {
                unsigned a0, a1, a2, a3, b0, b1, b2, b3, bn0, bn1, bn2, bn3;
                ldmatrix_x4_t(a0, a1, a2, a3,
                              smem_addr(Vn_dec + (ks * 16 + vn_r0) * kPadV + vn_c));
                ldmatrix_x4_t(b0, b1, b2, b3,
                              smem_addr(buf0 + (ks * 16 + k_r0) * kPadD + k_c0));
                ldmatrix_x4_t(bn0, bn1, bn2, bn3,
                              smem_addr(buf0 + (ks * 16 + k_r0) * kPadD + k_c0 + 16));
                mma_f16(s_reg[0][0], s_reg[0][1], s_reg[0][2], s_reg[0][3],
                         a0, a1, a2, a3, b0, b1);
                mma_f16(s_reg[1][0], s_reg[1][1], s_reg[1][2], s_reg[1][3],
                         a0, a1, a2, a3, b2, b3);
                mma_f16(s_reg[2][0], s_reg[2][1], s_reg[2][2], s_reg[2][3],
                         a0, a1, a2, a3, bn0, bn1);
                mma_f16(s_reg[3][0], s_reg[3][1], s_reg[3][2], s_reg[3][3],
                         a0, a1, a2, a3, bn2, bn3);
            }
        }
        __syncthreads();  // Done reading buf0 (K).
        if (chunk + 1 < chunks) {
            const std::int64_t next_ch = static_cast<std::int64_t>(chunk + 1) * kValueHeads + h;
            cp_tile_32x128(buf0, ws.W + next_ch * (kBT * kD), tid);
            cp_commit();
        }
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int sr0 = mg;
        const int sr1 = sr0 + 8;
        const int sc  = wk * 32 + nt * 8 + 2 * mc;
        auto to_h2_sat = [](float a, float b) -> __half2 {
            const float ca = (a != a) ? a : fminf(fmaxf(a, -65504.0f), 65504.0f);
            const float cb = (b != b) ? b : fminf(fmaxf(b, -65504.0f), 65504.0f);
            return __floats2half2_rn(ca, cb);
        };
        store_vec(state_out + state_base + sr0 * kD + sc, to_h2_sat(s_reg[nt][0], s_reg[nt][1]));
        store_vec(state_out + state_base + sr1 * kD + sc, to_h2_sat(s_reg[nt][2], s_reg[nt][3]));
    }
}

ChunkBuffers bind_chunk_buffers(const PrefillLayout& layout, void* workspace,
                                std::size_t workspace_bytes) {
    ChunkBuffers ws{};
    ws.qn    = static_cast<__nv_bfloat16*>(layout.qn.bind(workspace, workspace_bytes));
    ws.kn    = static_cast<__nv_bfloat16*>(layout.kn.bind(workspace, workspace_bytes));
    ws.U     = static_cast<__nv_bfloat16*>(layout.U.bind(workspace, workspace_bytes));
    ws.W     = static_cast<__nv_bfloat16*>(layout.W.bind(workspace, workspace_bytes));
    ws.aqk   = static_cast<__nv_bfloat16*>(layout.aqk.bind(workspace, workspace_bytes));
    ws.eg    = static_cast<float*>(layout.eg.bind(workspace, workspace_bytes));
    ws.ekd   = static_cast<float*>(layout.ekd.bind(workspace, workspace_bytes));
    ws.dlast = static_cast<float*>(layout.dlast.bind(workspace, workspace_bytes));
    return ws;
}

} // namespace

std::size_t gdn_prefill_workspace_bytes(std::int32_t tokens) {
    require(tokens >= 1, "tokens must be positive");
    return plan_prefill(tokens).total;
}

void gdn_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                 const GdnStateScalar* state_in, GdnStateScalar* state_out, __nv_bfloat16* core,
                 std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                 cudaStream_t stream) {
    require(tokens >= 1, "tokens must be positive");
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(state_in, 16) &&
                aligned(state_out, 16) && aligned(core, 16),
            "invalid tensor pointer");
    const std::int32_t full = tokens / kChunk * kChunk;
    const std::int32_t tail = tokens - full;

    if (full > 0) {
        const PrefillLayout layout = plan_prefill(full);
        require(workspace_bytes >= layout.total, "workspace too small");
        const ChunkBuffers ws  = bind_chunk_buffers(layout, workspace, workspace_bytes);
        const GdnStateScalar* cur_state = state_in;
        for (std::int32_t off = 0; off < full; off += kStripeTokens) {
            const std::int32_t stripe = std::min(kStripeTokens, full - off);
            const int chunks          = stripe / kChunk;
            chunk_prepare_kernel<false><<<dim3(static_cast<unsigned>(chunks), kQkHeads),
                                          kPrepThreads, PrepareSmem::kTotalBytes, stream>>>(
                conv_out + static_cast<std::int64_t>(off) * kConvChannels, 0, nullptr, nullptr,
                g + static_cast<std::int64_t>(off) * kValueHeads,
                beta + static_cast<std::int64_t>(off) * kValueHeads, nullptr, ws);
            CUDA_CHECK(cudaGetLastError());

            chunk_scan_kernel<<<dim3(kValueHeads, kD / kVTile), kScanThreads, ScanSmem::kTotalBytes,
                                stream>>>(
                cur_state, state_out, core + static_cast<std::int64_t>(off) * kValueDim, ws,
                chunks);
            CUDA_CHECK(cudaGetLastError());
            cur_state = state_out;
        }
    }

    if (tail > 0) {
        const std::int64_t off = full;
        gdn::DirectParams p{};
        p.q           = conv_out + off * kConvChannels;
        p.k           = p.q + kKeyDim;
        p.qk_ld       = kConvChannels;
        p.v           = p.k + kKeyDim;
        p.v_ld        = kConvChannels;
        p.g           = g + off * kValueHeads;
        p.beta        = beta + off * kValueHeads;
        p.state_read  = full > 0 ? state_out : state_in;
        p.state_write = state_out;
        p.out         = core + off * kValueDim;
        p.width       = tail;
        gdn::gdn_direct_kernel<<<dim3(kValueHeads, 1, kD / gdn::kBlockDv),
                                 dim3(kWarpSize, gdn::kNumWarps), 0, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
    }
}

void gdn_prefill_fused(const __nv_bfloat16* qkvz, const float* conv_w,
                       const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_state_out,
                       const float* ab, const float* A_log, const float* dt_bias,
                       const GdnStateScalar* state_in, GdnStateScalar* state_out, __nv_bfloat16* core,
                       std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                       __nv_bfloat16* tail_conv_out, float* tail_g, float* tail_beta,
                       cudaStream_t stream) {
    require(tokens >= 1, "tokens must be positive");
    const std::int32_t full = tokens / kChunk * kChunk;
    const std::int32_t tail = tokens - full;

    if (full == 0) {
        gdn_conv_prefill(qkvz, conv_w, conv_state_in, conv_state_out, tail_conv_out, tokens, stream);
        gdn_gating(ab, A_log, dt_bias, tail_g, tail_beta, tokens, stream);
        gdn_prefill(tail_conv_out, tail_g, tail_beta, state_in, state_out, core, tokens, workspace,
                    workspace_bytes, stream);
        return;
    }

    require(aligned(qkvz, 16) && aligned(conv_w, 16) && aligned(conv_state_in, 16) &&
                aligned(conv_state_out, 16) && aligned(ab, 4) && aligned(A_log, 4) &&
                aligned(dt_bias, 4) && aligned(state_in, 16) && aligned(state_out, 16) &&
                aligned(core, 16),
            "invalid tensor pointer");
    const PrefillLayout layout = plan_prefill(full);
    require(workspace_bytes >= layout.total, "workspace too small");
    const ChunkBuffers ws  = bind_chunk_buffers(layout, workspace, workspace_bytes);
    const GdnStateScalar* cur_state = state_in;
    for (std::int32_t off = 0; off < full; off += kStripeTokens) {
        const std::int32_t stripe = std::min(kStripeTokens, full - off);
        const int chunks          = stripe / kChunk;
        chunk_prepare_kernel<true><<<dim3(static_cast<unsigned>(chunks), kQkHeads),
                                     kPrepThreads, PrepareSmem::kTotalBytes, stream>>>(
            qkvz, off, conv_w, conv_state_in, ab, A_log, dt_bias, ws);
        CUDA_CHECK(cudaGetLastError());

        chunk_scan_kernel<<<dim3(kValueHeads, kD / kVTile), kScanThreads, ScanSmem::kTotalBytes,
                            stream>>>(
            cur_state, state_out, core + static_cast<std::int64_t>(off) * kValueDim, ws, chunks);
        CUDA_CHECK(cudaGetLastError());
        cur_state = state_out;
    }

    // Update trailing conv_state_out after all full chunks have read conv_state_in (aliasing-safe).
    const unsigned copy_blocks = static_cast<unsigned>((kConvChannels / 8 + 255) / 256);
    if (tail == 0) {
        conv_state_tail_copy_kernel<<<dim3(copy_blocks, 3), 256, 0, stream>>>(
            qkvz, conv_state_out, full);
        CUDA_CHECK(cudaGetLastError());
    } else {
        // First set conv_state_out to the 3 rows ending at `full - 1`, then run tail conv+gating+direct.
        conv_state_tail_copy_kernel<<<dim3(copy_blocks, 3), 256, 0, stream>>>(
            qkvz, conv_state_out, full);
        CUDA_CHECK(cudaGetLastError());
        gdn_conv_prefill(qkvz + static_cast<std::int64_t>(full) * kQkvzLd, conv_w,
                         conv_state_out, conv_state_out, tail_conv_out, tail, stream);
        gdn_gating(ab + static_cast<std::int64_t>(full) * kAbLd, A_log, dt_bias, tail_g, tail_beta,
                   tail, stream);
        gdn::DirectParams p{};
        p.q           = tail_conv_out;
        p.k           = p.q + kKeyDim;
        p.qk_ld       = kConvChannels;
        p.v           = p.k + kKeyDim;
        p.v_ld        = kConvChannels;
        p.g           = tail_g;
        p.beta        = tail_beta;
        p.state_read  = state_out;
        p.state_write = state_out;
        p.out         = core + static_cast<std::int64_t>(full) * kValueDim;
        p.width       = tail;
        gdn::gdn_direct_kernel<<<dim3(kValueHeads, 1, kD / gdn::kBlockDv),
                                 dim3(kWarpSize, gdn::kNumWarps), 0, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace qwengine::kernels
