#include <mutex>
// Prefill grouped NVFP4 MoE kernels for Qwen4-35B-A3B.
// Adapted from ingine:native/src/kernels/prefill/{moe,wgemm}.cu (Apache-2.0):
//   H = 2048, I = 512, E = 256, TOPK = 8.
//   Softmax-renormalized top-8 routing, on-the-fly NVFP4 decoding into BF16 MMA tiles,
//   separate gate/up scale_2 per expert, standard SwiGLU, fused shared-expert + 4-stream GR write.

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/hadamard.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/score_id_order.cuh"
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kHidden  = dims::kHidden;       // 2048
constexpr int kInter   = dims::kExpertInter;  // 512
constexpr int kExperts = dims::kExperts;      // 256
constexpr int kTopK    = dims::kTopK;         // 8

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src,
                                           int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
}

__device__ __forceinline__ float bf_lo(std::uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(std::uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ std::uint16_t f2bf_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    return std::uint32_t(f2bf_bits(lo)) | (std::uint32_t(f2bf_bits(hi)) << 16);
}

__device__ __forceinline__ float2 e4m3x2_to_float2(std::uint16_t u) {
    return float2_from_e4m3x2(u);
}

template <int Chunks>
__device__ __forceinline__ int swz(int row, int chunk) {
    return row * (Chunks * 8) + ((chunk ^ (row & (Chunks - 1))) << 3);
}

int moe_tile_rows(int T) {
    if (T <= 32) return 8;
    if (T <= 64) return 16;
    if (T <= 256) {
        static const int w4a8_min_t = [] {
            const char* en = std::getenv("QWENGINE_MOE_W4A8");
            if (en && std::atoi(en) == 0) return 1000000;
            const char* v = std::getenv("QWENGINE_MOE_W4A8_MIN_T");
            return (v && *v) ? std::atoi(v) : 257;
        }();
        if (!current_device_supports_nvfp4_mma() && T >= w4a8_min_t) return 64;
        static const int tm_batch = [] {
            const char* v = std::getenv("QWENGINE_MOE_TM_BATCH");
            if (!v) return 0;
            const int x = std::atoi(v);
            // The grouped kernels below have at most 4 chunks of 8 rows.
            // TM64 belongs to the large-prefill / W4A8 path, never to the f16acc batch override.
            return (x == 8 || x == 16 || x == 32) ? x : 0;
        }();
        if (tm_batch > 0) return tm_batch;
        return T > 96 ? 32 : 16;
    }
    if (T >= 1536 && !current_device_supports_nvfp4_mma()) return 128;
    return 64;
}

int moe_max_tiles_for(int T, int tr) {
    const int pairs = T * kTopK;
    return std::min(kExperts, pairs) + pairs / tr;
}

int moe_tiles_capacity(int max_T) {
    // A small-T override can request TM8 anywhere through T=256. Bound
    // both workspace sizing and carving independently of the environment.
    return std::max({moe_max_tiles_for(std::min(max_T, 256), 8),
                     moe_max_tiles_for(max_T, 64),
                     moe_max_tiles_for(max_T, 128)});
}

// ------------------------------------------------------------------------------------- router

__device__ __forceinline__ bool topk_better(float av, int ae, float bv, int be) {
    return (av > bv) || (av == bv && ae < be);
}

__device__ __forceinline__ void warp_topk8_256(const float* __restrict__ row, int t, int lane,
                                               int* __restrict__ idx, float* __restrict__ wts,
                                               int* __restrict__ counts) {
    float vals[8];
    float my_v = -INFINITY;
    int my_e   = kExperts;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        float v     = __ldg(row + e);
        if (isnan(v)) v = -INFINITY;
        vals[i] = v;
        if (topk_better(v, e, my_v, my_e)) {
            my_v = v;
            my_e = e;
        }
    }

    int my_sel_e   = 0;
    float my_sel_v = 0.0f;
    float vmax     = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float win_v = my_v;
        int win_e   = my_e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, win_v, o);
            const int oe   = __shfl_xor_sync(0xffffffffu, win_e, o);
            if (topk_better(ov, oe, win_v, win_e)) {
                win_v = ov;
                win_e = oe;
            }
        }
        if (k == 0) vmax = win_v;
        if (lane == k) {
            my_sel_e = win_e;
            my_sel_v = win_v;
        }
        if (my_e == win_e) {
            my_v = -INFINITY;
            my_e = kExperts;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = lane + i * 32;
                if (e == win_e) {
                    vals[i] = -INFINITY;
                } else if (topk_better(vals[i], e, my_v, my_e)) {
                    my_v = vals[i];
                    my_e = e;
                }
            }
        }
    }

    if (lane < kTopK) {
        const float w_raw = expf(my_sel_v - vmax);
        float wsum        = w_raw;
        wsum += __shfl_xor_sync(0xffu, wsum, 4);
        wsum += __shfl_xor_sync(0xffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffu, wsum, 1);
        const float inv_w                             = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
        idx[static_cast<std::size_t>(t) * kTopK + lane] = my_sel_e;
        wts[static_cast<std::size_t>(t) * kTopK + lane] = w_raw * inv_w;
        atomicAdd(counts + my_sel_e, 1);
    }
}

__global__ void __launch_bounds__(256)
prefill_topk_kernel(const float* __restrict__ logits, int ld, int T,
                    int* __restrict__ idx, float* __restrict__ wts,
                    int* __restrict__ counts) {
    const int t    = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T) return;
    warp_topk8_256(logits + static_cast<std::int64_t>(t) * ld, t, lane, idx, wts, counts);
}

// Parallel 8-warp exclusive prefix sum over kExperts (256) counts, tile table emit, and
// optional single-CTA scatter for small T (T <= 256). For T > 256, stores offs[e] into
// w.counts[e] and triggers prefill_route_scatter_kernel across multiple SMs via PDL.
template <bool ScatterHere>
__global__ void __launch_bounds__(256)
prefill_route_plan_kernel(const int* __restrict__ idx, int T, int TR, MoePrefillWorkspace w) {
    if constexpr (!ScatterHere) pdl_trigger();
    __shared__ int warp_c[8], warp_t[8], offs[kExperts], cursor[kExperts];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int c = w.counts[tid];
    const int t = (c + TR - 1) / TR;
    int ci = c, ti = t;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int nc = __shfl_up_sync(0xffffffffu, ci, d);
        const int nt = __shfl_up_sync(0xffffffffu, ti, d);
        if (lane >= d) {
            ci += nc;
            ti += nt;
        }
    }
    if (lane == 31) {
        warp_c[warp] = ci;
        warp_t[warp] = ti;
    }
    if constexpr (ScatterHere) cursor[tid] = 0;
    __syncthreads();

    int c_base = 0, t_base = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < warp) {
            c_base += warp_c[j];
            t_base += warp_t[j];
        }
    }
    const int my_off   = c_base + ci - c;
    const int my_tile0 = t_base + ti - t;
    if (tid == kExperts - 1) *w.tiles_n = my_tile0 + t;

    if constexpr (ScatterHere) {
        offs[tid] = my_off;
    } else {
        w.counts[tid] = my_off;
    }
    for (int i = 0; i * TR < c; ++i) {
        w.tiles[my_tile0 + i] = make_int4(tid, my_off + i * TR, min(TR, c - i * TR), 0);
    }

    if constexpr (ScatterHere) {
        __syncthreads();
        const int pairs = T * kTopK;
        for (int p = tid; p < pairs; p += 256) {
            const int e   = idx[p];
            const int pos = offs[e] + atomicAdd(&cursor[e], 1);
            w.pair_token[pos] = p / kTopK;
            w.pair_dst[pos]   = p;
        }
    }
}

__global__ void __launch_bounds__(256, 4)
prefill_route_scatter_kernel(const int* __restrict__ idx, int T, MoePrefillWorkspace w) {
    __shared__ int local_cnt[kExperts], local_off[kExperts];
    const int tid = static_cast<int>(threadIdx.x);
    local_cnt[tid] = 0;
    pdl_wait();
    const int* g_idx = pdl_coherent(idx);
    int* g_counts    = pdl_coherent(w.counts);
    __syncthreads();

    const int pairs   = T * kTopK;
    const int chunk   = (pairs + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int p_begin = static_cast<int>(blockIdx.x) * chunk;
    const int p_end   = min(pairs, p_begin + chunk);

    for (int p = p_begin + tid; p < p_end; p += 256) {
        atomicAdd(&local_cnt[g_idx[p]], 1);
    }
    __syncthreads();

    const int c    = local_cnt[tid];
    local_off[tid] = (c > 0) ? atomicAdd(&g_counts[tid], c) : 0;
    local_cnt[tid] = 0;
    __syncthreads();

    for (int p = p_begin + tid; p < p_end; p += 256) {
        const int e       = g_idx[p];
        const int pos     = local_off[e] + atomicAdd(&local_cnt[e], 1);
        w.pair_token[pos] = p / kTopK;
        w.pair_dst[pos]   = p;
    }
}

// ------------------------------------------------------------------------------------- grouped GEMM

enum class Mode { Up, Down };

constexpr int TN = 128, BK = 64, AS = 3, NT = 256, KCH = BK / 8;

template <int K, int TM>
struct Cfg {
    static constexpr int CODE_ROW = K / 2;
    static constexpr int SCALE_ROW = K / 16;
    static constexpr int WK = 128;
    static constexpr int R = WK / BK;   // 2
    static constexpr int KC = K / WK;   // 16 (Up) or 4 (Down)
    static constexpr bool SWIZZLE_W = (TM == 16);
    static constexpr int WS = (TM == 32) ? 6 : 3;
    static_assert(R * (WS - 1) >= AS);
    static constexpr int WCODE = WK / 2;                          // 64
    static constexpr int WSTRIDE = SWIZZLE_W ? WCODE : WCODE + 16;  // 64 (2 CTAs/SM) or 80
    static constexpr int W_BYTES = TN * WSTRIDE;
    static constexpr int A_BYTES = TM * BK * 2;
    static constexpr int SC_BYTES = TN * SCALE_ROW;
    static constexpr int OFF_W = AS * A_BYTES;
    static constexpr int OFF_SC = OFF_W + WS * W_BYTES;
    static constexpr int SMEM = (OFF_SC + SC_BYTES + 15) / 16 * 16;
    static_assert(K % WK == 0 && SMEM <= 101376);
};

struct GemmArgs {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    const float* factors0 = nullptr;  // gate_factor (Up) or w2_factor (Down)
    const float* factors1 = nullptr;  // up_factor (Up) or w2_factor (Down)
    const std::uint16_t* a = nullptr;
    MoePrefillWorkspace w;
    std::uint16_t* out = nullptr;
};

template <int MT, int TM, class After>
__device__ __forceinline__ void mma_step(float (&acc)[TM / 16][2][4], const std::uint16_t* A,
                                         const unsigned (&b)[BK / 16][2][2], int lane,
                                         After&& after) {
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            mma_bf16(acc[mt][0], a[mt], b[kk][0][0], b[kk][0][1]);
            mma_bf16(acc[mt][1], a[mt], b[kk][1][0], b[kk][1][1]);
        }
        after(kk);
    }
}

template <Mode MODE, int K, int TM>
__global__ void __launch_bounds__(NT, TM == 16 ? 2 : 1) wgemm_kernel(const GemmArgs g) {
    constexpr int KS = K / BK;
    constexpr int NE = MODE == Mode::Up ? 2 * kInter : kHidden;
    using C = Cfg<K, TM>;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::OFF_W;
    std::uint8_t* sc_smem = smem + C::OFF_SC;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;

    constexpr int NTILES_N = NE / TN;
    const int tile_idx = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) % NTILES_N) * TN;
    const std::uint8_t* code_tile = g.codes + (static_cast<std::int64_t>(e) * NE + n0) * C::CODE_ROW;
    const std::uint8_t* scale_tile =
        g.scales + (static_cast<std::int64_t>(e) * NE + n0) * C::SCALE_ROW;

    constexpr int kLoadA = (TM + 31) / 32;
    const std::uint16_t* arow[kLoadA];
#pragma unroll
    for (int i = 0; i < kLoadA; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (MODE == Mode::Up) {
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * K;
        } else {
            arow[i] = g.a + static_cast<std::size_t>(pb + rr) * K;
        }
    }

    auto load_a = [&](int ks) {
        std::uint16_t* A = reinterpret_cast<std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
#pragma unroll
        for (int i = 0; i < kLoadA; ++i) {
            const int r = (tid >> 3) + 32 * i, c = tid & 7;
            if (TM >= 32 || r < TM) {
                cp_async16(A + swz<KCH>(r, c), arow[i] + ks * BK + c * 8, r < n ? 16 : 0);
            }
        }
    };
    auto load_w = [&](int chunk) {
        unsigned char* ws = w_smem + (chunk % C::WS) * C::W_BYTES;
        constexpr int CPR = C::WCODE / 16;
#pragma unroll
        for (int i = 0; i < TN * CPR / NT; ++i) {
            const int id = tid + i * NT, row = id / CPR, ch = id % CPR;
            const int sw_ch = C::SWIZZLE_W ? (ch ^ (row & 3)) : ch;
            cp_async16(ws + row * C::WSTRIDE + sw_ch * 16,
                       code_tile + static_cast<std::int64_t>(row) * C::CODE_ROW + chunk * C::WCODE +
                           ch * 16);
        }
    };
    auto issue = [&](int j) {
        if (j < KS) load_a(j);
        cp_commit();
    };

    for (int id = tid; id < C::SC_BYTES / 4; id += NT) {
        cp_async4(sc_smem + id * 4,
                  scale_tile + (id * 4 / C::SCALE_ROW) * static_cast<std::int64_t>(C::SCALE_ROW) +
                      (id * 4) % C::SCALE_ROW);
    }
#pragma unroll
    for (int j = 0; j < C::WS - 1; ++j)
        if (j < C::KC) load_w(j);
#pragma unroll
    for (int j = 0; j < AS - 1; ++j) issue(j);

    const int c = lane & 3;
    const float f0 = __ldg(g.factors0 + e);
    const float f1 = MODE == Mode::Up ? __ldg(g.factors1 + e) : f0;
    const int mact = min((n + 15) / 16, TM / 16);
    float acc[TM / 16][2][4];
#pragma unroll
    for (int a = 0; a < TM / 16; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

    auto scales_of = [&](int ks, __nv_bfloat162 (&sc)[2][4]) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const std::uint32_t s4 =
                *reinterpret_cast<const std::uint32_t*>(sc_smem + row * C::SCALE_ROW + ks * 4);
            const float2 lo = e4m3x2_to_float2(std::uint16_t(s4 & 0xffff));
            const float2 hi = e4m3x2_to_float2(std::uint16_t(s4 >> 16));
            sc[nt][0] = __float2bfloat162_rn(lo.x);
            sc[nt][1] = __float2bfloat162_rn(lo.y);
            sc[nt][2] = __float2bfloat162_rn(hi.x);
            sc[nt][3] = __float2bfloat162_rn(hi.y);
        }
    };
    // Native Blackwell NVFP4 -> BF16x2 decode without global factor (hoisted to FP32 epilogue):
    // E2M1 (3 sig bits) x E4M3 (4 sig bits) = 7 sig bits, 100% exact in BF16 (8 sig bits).
    auto decode = [&](int ks, int kk, const __nv_bfloat162 (&sc)[2][4], unsigned (&b)[BK / 16][2][2]) {
        const unsigned char* ws = w_smem + ((ks / C::R) % C::WS) * C::W_BYTES;
        const int kc = (ks % C::R) * BK + kk * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const __nv_bfloat162 s = sc[nt][kk];
            const int w_off = C::SWIZZLE_W ? ((((kc >> 5) ^ (row & 3)) << 4) + ((kc >> 1) & 8))
                                           : (kc / 2);
            const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::WSTRIDE + w_off);
            std::uint32_t h0, h1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            h0 = bf16x2_from_e2m1x2((wd.x >> (8 * c)) & 0xffu);
            h1 = bf16x2_from_e2m1x2((wd.y >> (8 * c)) & 0xffu);
#else
            const std::uint32_t two_bytes = detail::prmt_b32(
                wd.x, wd.y, static_cast<std::uint32_t>(c) | (static_cast<std::uint32_t>(c + 4) << 4));
            bf16x2_from_e2m1x2_pair_sw(two_bytes, h0, h1);
#endif
            const __nv_bfloat162 p0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), s);
            const __nv_bfloat162 p1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), s);
            b[kk][nt][0] = *reinterpret_cast<const unsigned*>(&p0);
            b[kk][nt][1] = *reinterpret_cast<const unsigned*>(&p1);
            asm volatile("" : "+r"(b[kk][nt][0]), "+r"(b[kk][nt][1]));
        }
    };

    unsigned bcur[BK / 16][2][2], bnext[BK / 16][2][2];
#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        cp_wait<AS - 2>();
        __syncthreads();
        const int chunk = ks / C::R;
        if (ks % C::R == 0 && chunk + C::WS - 1 < C::KC) load_w(chunk + C::WS - 1);
        issue(ks + AS - 1);
        if (ks == 0) {
            __nv_bfloat162 sc0[2][4];
            scales_of(0, sc0);
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) decode(0, kk, sc0, bcur);
        }
        const std::uint16_t* A =
            reinterpret_cast<const std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
        const bool more = ks + 1 < KS;
        __nv_bfloat162 scn[2][4];
        if (more) scales_of(ks + 1, scn);
        auto after = [&](int kk) {
            if (more) decode(ks + 1, kk, scn, bnext);
        };
        switch (mact) {
        case 1: if constexpr (1 <= TM / 16) mma_step<1, TM>(acc, A, bcur, lane, after); break;
        case 2: if constexpr (2 <= TM / 16) mma_step<2, TM>(acc, A, bcur, lane, after); break;
        case 3: if constexpr (3 <= TM / 16) mma_step<3, TM>(acc, A, bcur, lane, after); break;
        case 4: if constexpr (4 <= TM / 16) mma_step<4, TM>(acc, A, bcur, lane, after); break;
        case 5: if constexpr (5 <= TM / 16) mma_step<5, TM>(acc, A, bcur, lane, after); break;
        case 6: if constexpr (6 <= TM / 16) mma_step<6, TM>(acc, A, bcur, lane, after); break;
        case 7: if constexpr (7 <= TM / 16) mma_step<7, TM>(acc, A, bcur, lane, after); break;
        default: mma_step<TM / 16, TM>(acc, A, bcur, lane, after); break;
        }
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                bcur[kk][nt][0] = bnext[kk][nt][0];
                bcur[kk][nt][1] = bnext[kk][nt][1];
            }
    }
    cp_wait<0>();

#pragma unroll
    for (int mt = 0; mt < TM / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half] * f0;
                const float c1 = acc[mt][nt][2 * half + 1] * f1;
                if constexpr (MODE == Mode::Up) {
                    const float v = (c0 / (1.f + expf(-c0))) * c1;
                    g.out[static_cast<std::size_t>(pb + row) * kInter + (n0 + cl) / 2] =
                        f2bf_bits(v);
                } else {
                    const int dst = g.w.pair_dst[pb + row];
                    *reinterpret_cast<std::uint32_t*>(
                        g.out + static_cast<std::size_t>(dst) * kHidden + n0 + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
}


// ------------------------------------------------------------------ SM86 full-rate FP16-acc wgemm
__device__ __forceinline__ float pow2_scale_max32(float amax) {
    if (amax <= 0.0f) return 1.0f;
    const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
    const int p = max(-120, min(120, e - 4));
    return __uint_as_float(static_cast<std::uint32_t>(p + 127) << 23);
}

__device__ __forceinline__ float pow2_scale_max16(float amax) {
    if (!(amax > 1.0e-7f)) return 1.0f;
    const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
    const int p = max(-120, min(120, e - 3));  // keep max(|x|/scale) in [8, 16)
    return __uint_as_float(static_cast<std::uint32_t>(p + 127) << 23);
}

__device__ __forceinline__ void decode_e4m3x4_div256_bcast(std::uint32_t s4, __half2 (&out)[4]) {
    const std::uint32_t ulo = detail::prmt_b32(s4, 0u, 0x1404u);
    const std::uint32_t uhi = detail::prmt_b32(s4, 0u, 0x3424u);
    const std::uint32_t lo  = (ulo & 0x80008000u) | ((ulo >> 1) & 0x3F803F80u);
    const std::uint32_t hi  = (uhi & 0x80008000u) | ((uhi >> 1) & 0x3F803F80u);
    const std::uint32_t b0  = detail::prmt_b32(lo, lo, 0x1010u);
    const std::uint32_t b1  = detail::prmt_b32(lo, lo, 0x3232u);
    const std::uint32_t b2  = detail::prmt_b32(hi, hi, 0x1010u);
    const std::uint32_t b3  = detail::prmt_b32(hi, hi, 0x3232u);
    out[0] = *reinterpret_cast<const __half2*>(&b0);
    out[1] = *reinterpret_cast<const __half2*>(&b1);
    out[2] = *reinterpret_cast<const __half2*>(&b2);
    out[3] = *reinterpret_cast<const __half2*>(&b3);
}

__global__ void __launch_bounds__(256)
quant_bf16_to_f16_pow2_k2048_kernel(const __nv_bfloat16* __restrict__ x,
                                    std::uint16_t* __restrict__ x_f16,
                                    float* __restrict__ x_scale) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* row = x + static_cast<std::size_t>(t) * kHidden;
    const uint4 v0 = *reinterpret_cast<const uint4*>(row + tid * 8);

    float f[8];
    const std::uint32_t w[4] = {v0.x, v0.y, v0.z, v0.w};
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        f[2 * i]     = p.x;
        f[2 * i + 1] = p.y;
        amax         = fmaxf(amax, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_max[8];
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        m       = fmaxf(m, fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7])));
        s_max[0]   = pow2_scale_max16(m);
        x_scale[t] = s_max[0];
    }
    __syncthreads();
    const float inv = 1.0f / s_max[0];
    std::uint32_t h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 p = __floats2half2_rn(f[2 * i] * inv, f[2 * i + 1] * inv);
        h[i] = *reinterpret_cast<const std::uint32_t*>(&p);
    }
    std::uint16_t* dst = x_f16 + static_cast<std::size_t>(t) * kHidden;
    *reinterpret_cast<uint4*>(dst + tid * 8) = make_uint4(h[0], h[1], h[2], h[3]);
}

// Fused top-8 routing + BF16->FP16 pow2 activation quantization for T <= 256 (grid = T, blk = 256).
// Spreads router top-8 across T CTAs (all 82 SMs) and hides x[t] quantization behind warp 0 routing.
__global__ void __launch_bounds__(256, 4)
prefill_topk_and_quant_k2048_kernel(const __nv_bfloat16* __restrict__ x,
                                    const float* __restrict__ logits, int ld,
                                    int* __restrict__ idx, float* __restrict__ wts,
                                    int* __restrict__ counts,
                                    std::uint16_t* __restrict__ x_f16,
                                    float* __restrict__ x_scale) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* row = x + static_cast<std::size_t>(t) * kHidden;
    const uint4 v0 = *reinterpret_cast<const uint4*>(row + tid * 8);

    float f[8];
    const std::uint32_t w[4] = {v0.x, v0.y, v0.z, v0.w};
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        f[2 * i]     = p.x;
        f[2 * i + 1] = p.y;
        amax         = fmaxf(amax, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float s_max[8];
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        m       = fmaxf(m, fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7])));
        s_max[0]   = pow2_scale_max16(m);
        x_scale[t] = s_max[0];
    }
    __syncthreads();
    const float inv = 1.0f / s_max[0];
    std::uint32_t h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 p = __floats2half2_rn(f[2 * i] * inv, f[2 * i + 1] * inv);
        h[i] = *reinterpret_cast<const std::uint32_t*>(&p);
    }
    std::uint16_t* dst = x_f16 + static_cast<std::size_t>(t) * kHidden;
    *reinterpret_cast<uint4*>(dst + tid * 8) = make_uint4(h[0], h[1], h[2], h[3]);

    // Warp 0 runs top-8 routing after quantize stores are issued (no extra __syncthreads needed).
    if (tid < 32) {
        warp_topk8_256(logits + static_cast<std::int64_t>(t) * ld, t, tid, idx, wts, counts);
    }
}

__device__ __forceinline__ std::uint32_t pack_s8x4_moe(float a, float b, float c, float d,
                                                       float inv) {
    return pack_s8x4_fast(a, b, c, d, inv);
}

// Per-64 symmetric INT8 activation quantization for W4A8 MoE prefill:
//   x BF16 [T][2048] -> x_i8 INT8 [T][2048] + x_scale_t FP32 [32][T].
// 128 threads = 32 blocks of 64 (4 threads/block, 16 elems/thread -> 1x uint4 write).
__global__ void __launch_bounds__(128)
quant_bf16_to_int8_blk64_k2048_kernel(const __nv_bfloat16* __restrict__ x,
                                      std::int8_t* __restrict__ x_i8,
                                      float* __restrict__ x_scale_t, int T) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 2;  // 0..31 (which 64-elem K-block)
    const int sub = tid & 3;   // 0..3  (16 elems each)
    const int col = grp * 64 + sub * 16;

    const __nv_bfloat16* rp = x + static_cast<std::size_t>(t) * kHidden + col;
    const uint4 v0 = *reinterpret_cast<const uint4*>(rp);
    const uint4 v1 = *reinterpret_cast<const uint4*>(rp + 8);
    const std::uint32_t raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float f[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[i]));
        f[2 * i]     = p.x;
        f[2 * i + 1] = p.y;
        amax         = fmaxf(amax, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float sc  = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;

    const uint4 packed = make_uint4(
        pack_s8x4_moe(f[0], f[1], f[2], f[3], inv),
        pack_s8x4_moe(f[4], f[5], f[6], f[7], inv),
        pack_s8x4_moe(f[8], f[9], f[10], f[11], inv),
        pack_s8x4_moe(f[12], f[13], f[14], f[15], inv));
    *reinterpret_cast<uint4*>(x_i8 + static_cast<std::size_t>(t) * kHidden + col) = packed;
    if (sub == 0) {
        x_scale_t[static_cast<std::size_t>(grp) * T + t] = sc;
    }
}

// Per-token symmetric INT8 activation quantization for W4A8 MoE Up:
//   x BF16 [T][2048] -> x_i8 INT8 [T][2048] + x_scale FP32 [T].
// 128 threads (4 warps), 16 elems/thread -> 1x uint4 write + 1 scale per token.
__global__ void __launch_bounds__(128)
quant_bf16_to_int8_tok_k2048_kernel(const __nv_bfloat16* __restrict__ x,
                                    std::int8_t* __restrict__ x_i8,
                                    float* __restrict__ x_scale, int T) {
    __shared__ float s_amax[4];
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 16;

    const __nv_bfloat16* rp = x + static_cast<std::size_t>(t) * kHidden + col;
    const uint4 v0 = *reinterpret_cast<const uint4*>(rp);
    const uint4 v1 = *reinterpret_cast<const uint4*>(rp + 8);
    const std::uint32_t raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float f[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[i]));
        f[2 * i]     = p.x;
        f[2 * i + 1] = p.y;
        amax         = fmaxf(amax, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) s_amax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = lane < 4 ? s_amax[lane] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        if (lane == 0) s_amax[0] = m;
    }
    __syncthreads();
    const float tmax = s_amax[0];
    const float sc   = tmax > 0.0f ? (tmax * (1.0f / 127.0f)) : 0.0f;
    const float inv  = tmax > 0.0f ? (127.0f / tmax) : 0.0f;

    const uint4 packed = make_uint4(
        pack_s8x4_moe(f[0], f[1], f[2], f[3], inv),
        pack_s8x4_moe(f[4], f[5], f[6], f[7], inv),
        pack_s8x4_moe(f[8], f[9], f[10], f[11], inv),
        pack_s8x4_moe(f[12], f[13], f[14], f[15], inv));
    *reinterpret_cast<uint4*>(x_i8 + static_cast<std::size_t>(t) * kHidden + col) = packed;
    if (tid == 0) x_scale[t] = sc;
}

// Fused top-8 routing + per-token symmetric INT8 activation quantization for W4A8 MoE prefill:
//   x BF16 [T][2048] -> x_i8 INT8 [T][2048] + x_scale FP32 [T] + top-8 (idx, wts, counts).
// Eliminates separate prefill_topk_kernel launch (40 launches/chunk) and hides warp 0 routing
// behind x[t] INT8 quantization stores. 100% bit-exact to unfused topk + quant_tok.
__global__ void __launch_bounds__(128)
prefill_topk_and_quant_i8_tok_k2048_kernel(const __nv_bfloat16* __restrict__ x,
                                           const float* __restrict__ logits, int ld,
                                           int* __restrict__ idx, float* __restrict__ wts,
                                           int* __restrict__ counts,
                                           std::int8_t* __restrict__ x_i8,
                                           float* __restrict__ x_scale) {
    __shared__ float s_amax[4];
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col  = tid * 16;

    const __nv_bfloat16* rp = x + static_cast<std::size_t>(t) * kHidden + col;
    const uint4 v0 = *reinterpret_cast<const uint4*>(rp);
    const uint4 v1 = *reinterpret_cast<const uint4*>(rp + 8);
    const std::uint32_t raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float f[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[i]));
        f[2 * i]     = p.x;
        f[2 * i + 1] = p.y;
        amax         = fmaxf(amax, fmaxf(fabsf(p.x), fabsf(p.y)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) s_amax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = lane < 4 ? s_amax[lane] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        if (lane == 0) {
            s_amax[0]  = m;
            x_scale[t] = m > 0.0f ? (m * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    const float m   = s_amax[0];
    const float inv = m > 0.0f ? (127.0f / m) : 0.0f;
    const uint4 packed = make_uint4(
        pack_s8x4_moe(f[0], f[1], f[2], f[3], inv),
        pack_s8x4_moe(f[4], f[5], f[6], f[7], inv),
        pack_s8x4_moe(f[8], f[9], f[10], f[11], inv),
        pack_s8x4_moe(f[12], f[13], f[14], f[15], inv));
    *reinterpret_cast<uint4*>(x_i8 + static_cast<std::size_t>(t) * kHidden + col) = packed;

    if (warp == 0) {
        warp_topk8_256(logits + static_cast<std::int64_t>(t) * ld, t, lane, idx, wts, counts);
    }
}

// SM86 FP16-acc MoE GEMM: TM=64, TN=128, BK=64, 8 warps (256 threads), AS=3, WS=2, per-chunk scales.
// SMEM = 43,008 B (42 KiB) -> 2 CTAs/SM (16 warps/SM) with Carveout=100, cp_wait<1>(),
// STACK:0, K=128 flush in Mode::Up, __expf, double-buffered per-kk B decode.
constexpr int TN_F16 = TN;   // 128
[[maybe_unused]] constexpr int BK_F16 = BK;   // 64

template <int K>
struct CfgF16 {
    static constexpr int TM        = 64;
    static constexpr int CODE_ROW  = K / 2;
    static constexpr int SCALE_ROW = K / 16;
    static constexpr int WK        = 128;
    static constexpr int KC        = K / WK;
    static constexpr int AS        = 3;
    static constexpr int WS        = 2;
    static constexpr int WCODE     = WK / 2;               // 64 B/row
    static constexpr int WSTRIDE   = WCODE;
    static constexpr int W_BYTES   = TN * WSTRIDE;         // 8192 B
    static constexpr int SC_CHUNK  = WK / 16;              // 8 B/row
    static constexpr int SC_BYTES  = TN * SC_CHUNK;        // 1024 B
    static constexpr int A_BYTES   = TM * BK * 2;          // 8192 B
    static constexpr int OFF_W     = AS * A_BYTES;         // 24576 B
    static constexpr int OFF_SC    = OFF_W + WS * W_BYTES; // 40960 B
    static constexpr int SMEM      = ((OFF_SC + WS * SC_BYTES + 15) / 16 * 16);  // 43008 B
    static_assert(K % WK == 0 && SMEM <= 45056 && SMEM >= 16384);
};

struct GemmF16Args {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* scales = nullptr;
    const float* factors0      = nullptr;
    const float* factors1      = nullptr;
    const std::uint16_t* a_f16 = nullptr;
    const float* x_scale       = nullptr;
    float* act_scales          = nullptr;
    MoePrefillWorkspace w;
    std::uint16_t* out         = nullptr;
    float* out_f32_atomic      = nullptr;
    int max_tiles              = 0;
};

template <Mode MODE, int K>
__global__ void __launch_bounds__(NT, 2) wgemm_f16acc_kernel(const GemmF16Args g) {
    constexpr int KS     = K / BK;
    constexpr int NE     = MODE == Mode::Up ? 2 * kInter : kHidden;
    constexpr int kActKs = kInter / 64;
    using C              = CfgF16<K>;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::OFF_W;
    std::uint8_t* sc_smem = smem + C::OFF_SC;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;

    constexpr int NTILES_N = NE / TN;
    const int tile_idx     = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) - tile_idx * NTILES_N) * TN;
    const std::uint8_t* code_tile = g.codes + (static_cast<std::int64_t>(e) * NE + n0) * C::CODE_ROW;
    const std::uint8_t* scale_tile =
        g.scales + (static_cast<std::int64_t>(e) * NE + n0) * C::SCALE_ROW;

    const std::uint16_t* arow[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r  = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (MODE == Mode::Up) {
            arow[i] = g.a_f16 + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * K;
        } else {
            arow[i] = g.a_f16 + static_cast<std::size_t>(pb + rr) * K;
        }
    }

    auto load_a = [&](int ks) {
        std::uint16_t* A = reinterpret_cast<std::uint16_t*>(a_smem + (ks % C::AS) * C::A_BYTES);
        const int c8 = tid & 7;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = (tid >> 3) + 32 * i;
            cp_async16(A + swz<KCH>(r, c8), arow[i] + ks * BK + c8 * 8, r < n ? 16 : 0);
        }
    };
    auto load_w_sc = [&](int chunk) {
        const int ws_idx  = chunk % C::WS;
        unsigned char* ws = w_smem + ws_idx * C::W_BYTES;
        constexpr int CPR = C::WCODE / 16;  // 4
#pragma unroll
        for (int i = 0; i < TN * CPR / NT; ++i) {
            const int id    = tid + i * NT;
            const int row   = id / CPR;
            const int ch    = id % CPR;
            const int sw_ch = ch ^ (row & 3);
            cp_async16(ws + row * C::WSTRIDE + sw_ch * 16,
                       code_tile + static_cast<std::int64_t>(row) * C::CODE_ROW + chunk * C::WCODE +
                           ch * 16);
        }
        // 128 rows x 8 B = 1024 B = 256 x 4B -> 1 cp_async4 per thread!
        const int sc_r = tid >> 1;
        const int sc_h = tid & 1;
        cp_async4(sc_smem + ws_idx * C::SC_BYTES + sc_r * C::SC_CHUNK + sc_h * 4,
                  scale_tile + static_cast<std::int64_t>(sc_r) * C::SCALE_ROW +
                      chunk * C::SC_CHUNK + sc_h * 4);
    };

    // Prime AS-1 = 2 stages of A and WS-1 = 1 stage of W+scales
    load_w_sc(0);
    load_a(0);
    cp_commit();
    if (1 < KS) load_a(1);
    cp_commit();

    const int c = lane & 3;
    const float f0 = __ldg(g.factors0 + e) * 256.0f;
    const float f1 = (MODE == Mode::Up ? __ldg(g.factors1 + e) : __ldg(g.factors0 + e)) * 256.0f;
    const int mact = min((n + 15) / 16, 4);
    float acc[4][2][4];
    unsigned d16[4][2][2];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
            d16[a][b][0] = d16[a][b][1] = 0u;
        }
    }

    auto scales_of = [&](int chunk, int hch, __half2 (&sc)[2][4]) {
        const std::uint8_t* scp = sc_smem + (chunk % C::WS) * C::SC_BYTES;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const std::uint32_t s4 =
                *reinterpret_cast<const std::uint32_t*>(scp + row * C::SC_CHUNK + hch * 4);
            decode_e4m3x4_div256_bcast(s4, sc[nt]);
        }
    };
    auto decode_kk = [&](int chunk, int hch, int kk, const __half2 (&sc)[2][4], unsigned (&bk)[2][2]) {
        const unsigned char* ws = w_smem + (chunk % C::WS) * C::W_BYTES;
        const int kc            = hch * BK + kk * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row   = warp * 16 + nt * 8 + (lane >> 2);
            const __half2 s = sc[nt][kk];
            const int w_off = (((kc >> 5) ^ (row & 3)) << 4) + ((kc >> 1) & 8);
            const uint2 wd  = *reinterpret_cast<const uint2*>(ws + row * C::WSTRIDE + w_off);
            const std::uint32_t two_bytes = detail::prmt_b32(
                wd.x, wd.y, static_cast<std::uint32_t>(c) | (static_cast<std::uint32_t>(c + 4) << 4));
            std::uint32_t h0, h1;
            f16x2_from_e2m1x2_pair_sw(two_bytes, h0, h1);
            const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), s);
            const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), s);
            bk[nt][0] = *reinterpret_cast<const unsigned*>(&p0);
            bk[nt][1] = *reinterpret_cast<const unsigned*>(&p1);
        }
    };

#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        cp_wait<1>();
        __syncthreads();
        const int chunk = ks >> 1;
        const int hch   = ks & 1;
        if (hch == 0 && chunk + 1 < C::KC) load_w_sc(chunk + 1);
        if (ks + 2 < KS) load_a(ks + 2);
        cp_commit();

        __half2 sc[2][4];
        scales_of(chunk, hch, sc);

        const std::uint16_t* A =
            reinterpret_cast<const std::uint16_t*>(a_smem + (ks % C::AS) * C::A_BYTES);
        unsigned bcur[2][2], bnext[2][2];
        decode_kk(chunk, hch, 0, sc, bcur);

        const bool reset_first = (MODE == Mode::Up) ? (hch == 0) : true;
        if (mact == 4) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                if (kk + 1 < 4) decode_kk(chunk, hch, kk + 1, sc, bnext);
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    unsigned a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
                    if (kk == 0 && reset_first) {
                        mma_f16_f16acc(d16[mt][0][0], d16[mt][0][1], a0, a1, a2, a3, bcur[0][0], bcur[0][1]);
                        mma_f16_f16acc(d16[mt][1][0], d16[mt][1][1], a0, a1, a2, a3, bcur[1][0], bcur[1][1]);
                    } else {
                        mma_f16_f16acc(d16[mt][0][0], d16[mt][0][1], a0, a1, a2, a3, bcur[0][0], bcur[0][1],
                                       d16[mt][0][0], d16[mt][0][1]);
                        mma_f16_f16acc(d16[mt][1][0], d16[mt][1][1], a0, a1, a2, a3, bcur[1][0], bcur[1][1],
                                       d16[mt][1][0], d16[mt][1][1]);
                    }
                }
                if (kk + 1 < 4) {
                    bcur[0][0] = bnext[0][0]; bcur[0][1] = bnext[0][1];
                    bcur[1][0] = bnext[1][0]; bcur[1][1] = bnext[1][1];
                }
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                if (kk + 1 < 4) decode_kk(chunk, hch, kk + 1, sc, bnext);
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt >= mact) break;
                    unsigned a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3,
                                smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
                    if (kk == 0 && reset_first) {
                        mma_f16_f16acc(d16[mt][0][0], d16[mt][0][1], a0, a1, a2, a3, bcur[0][0], bcur[0][1]);
                        mma_f16_f16acc(d16[mt][1][0], d16[mt][1][1], a0, a1, a2, a3, bcur[1][0], bcur[1][1]);
                    } else {
                        mma_f16_f16acc(d16[mt][0][0], d16[mt][0][1], a0, a1, a2, a3, bcur[0][0], bcur[0][1],
                                       d16[mt][0][0], d16[mt][0][1]);
                        mma_f16_f16acc(d16[mt][1][0], d16[mt][1][1], a0, a1, a2, a3, bcur[1][0], bcur[1][1],
                                       d16[mt][1][0], d16[mt][1][1]);
                    }
                }
                if (kk + 1 < 4) {
                    bcur[0][0] = bnext[0][0]; bcur[0][1] = bnext[0][1];
                    bcur[1][0] = bnext[1][0]; bcur[1][1] = bnext[1][1];
                }
            }
        }

        if constexpr (MODE == Mode::Up) {
            if (hch == 1) {
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt >= mact) break;
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&d16[mt][nt][0]));
                        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&d16[mt][nt][1]));
                        acc[mt][nt][0] += lo.x;
                        acc[mt][nt][1] += lo.y;
                        acc[mt][nt][2] += hi.x;
                        acc[mt][nt][3] += hi.y;
                    }
                }
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt >= mact) break;
                const int r0 = mt * 16 + (lane >> 2);
                const int r1 = r0 + 8;
                const float sc0 =
                    (r0 < n) ? __ldg(g.act_scales + static_cast<std::size_t>(pb + r0) * kActKs + ks)
                             : 0.0f;
                const float sc1 =
                    (r1 < n) ? __ldg(g.act_scales + static_cast<std::size_t>(pb + r1) * kActKs + ks)
                             : 0.0f;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&d16[mt][nt][0]));
                    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&d16[mt][nt][1]));
                    acc[mt][nt][0] = fmaf(lo.x, sc0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(lo.y, sc0, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(hi.x, sc1, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(hi.y, sc1, acc[mt][nt][3]);
                }
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    if constexpr (MODE == Mode::Up) {
        float* epi = reinterpret_cast<float*>(smem);  // [64][64] = 16 KiB <= SMEM
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt >= mact) break;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + (lane >> 2) + half * 8;
                if (row >= n) continue;
                const float xs = __ldg(g.x_scale + g.w.pair_token[pb + row]);
                const float s0 = f0 * xs;
                const float s1 = f1 * xs;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl   = warp * 16 + nt * 8 + c * 2;
                    const float c0 = acc[mt][nt][2 * half] * s0;
                    const float c1 = acc[mt][nt][2 * half + 1] * s1;
                    const float v  = (c0 / (1.f + __expf(-c0))) * c1;
                    epi[row * 64 + (cl >> 1)] = v;
                }
            }
        }
        __syncthreads();
        const int seg = tid & 3;
        const int row = tid >> 2;
        if (row < n) {
            float vals[16];
            float amax = 0.0f;
            const float* rp = epi + row * 64 + seg * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                vals[i] = rp[i];
                amax    = fmaxf(amax, fabsf(vals[i]));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc_out = pow2_scale_max32(amax);
            const float inv    = 1.0f / sc_out;
            std::uint32_t h[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half2 p = __floats2half2_rn(vals[2 * i] * inv, vals[2 * i + 1] * inv);
                h[i] = *reinterpret_cast<const std::uint32_t*>(&p);
            }
            std::uint16_t* dst =
                g.out + static_cast<std::size_t>(pb + row) * kInter + (n0 >> 1) + seg * 16;
            *reinterpret_cast<uint4*>(dst)     = make_uint4(h[0], h[1], h[2], h[3]);
            *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
            if (seg == 0) {
                g.act_scales[static_cast<std::size_t>(pb + row) * kActKs + (n0 >> 7)] = sc_out;
            }
        }
    } else {
        std::uint16_t* epi = reinterpret_cast<std::uint16_t*>(smem);  // [64][128] = 16 KiB <= SMEM
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt >= mact) break;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + (lane >> 2) + half * 8;
                if (row >= n) continue;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl   = warp * 16 + nt * 8 + c * 2;
                    const float c0 = acc[mt][nt][2 * half] * f0;
                    const float c1 = acc[mt][nt][2 * half + 1] * f0;
                    *reinterpret_cast<std::uint32_t*>(epi + row * 128 + cl) = pack_bf16x2(c0, c1);
                }
            }
        }
        __syncthreads();
        const int seg = tid & 3;
        const int row = tid >> 2;
        if (row < n) {
            const int dst_p  = g.w.pair_dst[pb + row];
            const uint4* src = reinterpret_cast<const uint4*>(epi + row * 128 + seg * 32);
            uint4* dst       = reinterpret_cast<uint4*>(
                g.out + static_cast<std::size_t>(dst_p) * kHidden + n0 + seg * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = src[i];
        }
    }
}

template <Mode MODE, int K>
void launch_wgemm_f16acc(const GemmF16Args& g, int grid, cudaStream_t stream) {
    constexpr int SMEM = CfgF16<K>::SMEM;
    static std::once_flag attr_once[16];
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    std::call_once(attr_once[cur_dev & 15], [] {
        const cudaError_t attr = cudaFuncSetAttribute(
            wgemm_f16acc_kernel<MODE, K>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        if (attr != cudaSuccess) throw std::runtime_error("moe_prefill: f16acc smem attr failed");
        (void)cudaFuncSetAttribute(
            wgemm_f16acc_kernel<MODE, K>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    wgemm_f16acc_kernel<MODE, K><<<grid, NT, SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

// SM86 FP16-acc MoE GEMM TM=128, TN=128, BK=64, 8 warps (2 M-warps x 4 N-warps), AS=2, WS=2, __ldg scales.
// SMEM = 48.0 KiB (32 KiB A + 16 KiB W) -> 2 CTAs/SM (16 warps/SM) with Carveout=100!
// Halves expert weight HBM traffic AND halves NVFP4 decode ALU per HMMA while keeping 16 warps/SM!
constexpr int TN_F16_128 = 128;
constexpr int NT_F16_128 = 256;

template <int K>
struct CfgF16_128 {
    static constexpr int TM        = 128;
    static constexpr int TN_L      = TN_F16_128;           // 128
    static constexpr int CODE_ROW  = K / 2;
    static constexpr int SCALE_ROW = K / 16;
    static constexpr int WK        = 128;
    static constexpr int KC        = K / WK;
    static constexpr int AS        = 2;
    static constexpr int WS        = 2;
    static constexpr int WCODE     = WK / 2;               // 64 B/row
    static constexpr int WSTRIDE   = WCODE;
    static constexpr int W_BYTES   = TN_L * WSTRIDE;       // 8192 B
    static constexpr int A_BYTES   = TM * BK * 2;          // 16384 B
    static constexpr int OFF_W     = AS * A_BYTES;         // 32768 B
    static constexpr int SMEM      = OFF_W + WS * W_BYTES; // 49152 B (48.0 KiB -> 2 CTAs/SM!)
    static_assert(K % WK == 0 && SMEM <= 49152 && SMEM >= 32768);
};

template <Mode MODE, int K>
__global__ void __launch_bounds__(NT_F16_128, 2) wgemm_f16acc_tm128_kernel(const GemmF16Args g) {
    constexpr int KS     = K / BK;
    constexpr int NE     = MODE == Mode::Up ? 2 * kInter : kHidden;
    constexpr int kActKs = kInter / 64;
    using C              = CfgF16_128<K>;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::OFF_W;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm  = warp >> 2;  // 0..1 (interleaved 16-row strips: (mt*2 + wm)*16)
    const int wn  = warp & 3;   // 0..3 (32 N-cols each -> nt=0..3)

    constexpr int NTILES_N = NE / C::TN_L;
    const int tile_idx     = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) - tile_idx * NTILES_N) * C::TN_L;
    const std::uint8_t* code_tile = g.codes + (static_cast<std::int64_t>(e) * NE + n0) * C::CODE_ROW;
    const std::uint8_t* scale_tile =
        g.scales + (static_cast<std::int64_t>(e) * NE + n0) * C::SCALE_ROW;

    const std::uint16_t* arow[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r  = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (MODE == Mode::Up) {
            arow[i] = g.a_f16 + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * K;
        } else {
            arow[i] = g.a_f16 + static_cast<std::size_t>(pb + rr) * K;
        }
    }

    const int n_pad16 = (n + 15) & ~15;
    auto load_a = [&](int ks) {
        auto* dst    = reinterpret_cast<std::uint16_t*>(a_smem + (ks & 1) * C::A_BYTES);
        const int ch = tid & 7;
        const int r0 = tid >> 3;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r0 + 32 * i;
            if (r < n_pad16) {
                cp_async16(dst + swz<KCH>(r, ch), arow[i] + ks * BK + ch * 8, r < n ? 16 : 0);
            }
        }
    };
    auto load_w = [&](int chunk) {
        const int ws_idx   = chunk & 1;
        unsigned char* wds = w_smem + ws_idx * C::W_BYTES;
        const int wc       = tid & 3;
        const int wr0      = tid >> 2;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = wr0 + 64 * i;
            cp_async16(wds + r * C::WSTRIDE + ((wc ^ (r & 3)) << 4),
                       code_tile + static_cast<std::int64_t>(r) * C::CODE_ROW + chunk * C::WCODE +
                           wc * 16,
                       16);
        }
    };

    load_w(0);
    load_a(0);
    cp_commit();

    const int c    = lane & 3;
    const int mact = max(0, min((n - wm * 16 + 31) / 32, 4));
    float acc[4][4][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b)
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

    auto scales_half = [&](int ks, int ng, __half2 (&sc)[2][4]) {
        const int sc_off = ks * 4;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = wn * 32 + (ng * 2 + nt) * 8 + (lane >> 2);
            const std::uint32_t s4 =
                __ldg(reinterpret_cast<const std::uint32_t*>(
                    scale_tile + static_cast<std::int64_t>(row) * C::SCALE_ROW + sc_off));
            decode_e4m3x4_div256_bcast(s4, sc[nt]);
        }
    };
    auto decode_half = [&](int chunk, int hch, int ng, int kk, const __half2 (&sc)[2][4],
                           unsigned (&bk)[2][2]) {
        const unsigned char* ws = w_smem + (chunk & 1) * C::W_BYTES;
        const int kc            = hch * BK + kk * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row   = wn * 32 + (ng * 2 + nt) * 8 + (lane >> 2);
            const __half2 s = sc[nt][kk];
            const int w_off = (((kc >> 5) ^ (row & 3)) << 4) + ((kc >> 1) & 8);
            const uint2 wd  = *reinterpret_cast<const uint2*>(ws + row * C::WSTRIDE + w_off);
            const std::uint32_t two_bytes = detail::prmt_b32(
                wd.x, wd.y,
                static_cast<std::uint32_t>(c) | (static_cast<std::uint32_t>(c + 4) << 4));
            std::uint32_t h0, h1;
            f16x2_from_e2m1x2_pair_sw(two_bytes, h0, h1);
            const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), s);
            const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), s);
            bk[nt][0] = *reinterpret_cast<const unsigned*>(&p0);
            bk[nt][1] = *reinterpret_cast<const unsigned*>(&p1);
        }
    };

#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        cp_wait<0>();
        __syncthreads();
        const int chunk = ks >> 1;
        const int hch   = ks & 1;
        if (ks + 1 < KS) {
            load_a(ks + 1);
            if (hch == 0 && chunk + 1 < C::KC) load_w(chunk + 1);
            cp_commit();
        }

        if (mact > 0) {
            const std::uint16_t* A =
                reinterpret_cast<const std::uint16_t*>(a_smem + (ks & 1) * C::A_BYTES);
#pragma unroll
            for (int ng = 0; ng < 2; ++ng) {
                __half2 sc[2][4];
                scales_half(ks, ng, sc);
                unsigned d16[4][2][2];
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    unsigned bk[2][2];
                    decode_half(chunk, hch, ng, kk, sc, bk);
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        if (mt >= mact) break;
                        const int mr = (mt * 2 + wm) * 16 + (lane & 15);
                        unsigned a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3,
                                    smem_addr(A + swz<KCH>(mr, kk * 2 + (lane >> 4))));
                        if (kk == 0) {
                            mma_f16_f16acc(d16[mt][0][0], d16[mt][0][1], a0, a1, a2, a3, bk[0][0], bk[0][1]);
                            mma_f16_f16acc(d16[mt][1][0], d16[mt][1][1], a0, a1, a2, a3, bk[1][0], bk[1][1]);
                        } else {
                            mma_f16_f16acc(d16[mt][0][0], d16[mt][0][1], a0, a1, a2, a3, bk[0][0], bk[0][1],
                                           d16[mt][0][0], d16[mt][0][1]);
                            mma_f16_f16acc(d16[mt][1][0], d16[mt][1][1], a0, a1, a2, a3, bk[1][0], bk[1][1],
                                           d16[mt][1][0], d16[mt][1][1]);
                        }
                    }
                }
                if constexpr (MODE == Mode::Up) {
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        if (mt >= mact) break;
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&d16[mt][nt][0]));
                            const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&d16[mt][nt][1]));
                            acc[mt][ng * 2 + nt][0] += lo.x;
                            acc[mt][ng * 2 + nt][1] += lo.y;
                            acc[mt][ng * 2 + nt][2] += hi.x;
                            acc[mt][ng * 2 + nt][3] += hi.y;
                        }
                    }
                } else {
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        if (mt >= mact) break;
                        const int r0    = (mt * 2 + wm) * 16 + (lane >> 2);
                        const int r1    = r0 + 8;
                        const float sc0 = (r0 < n) ? __ldg(g.act_scales + static_cast<std::size_t>(pb + r0) * kActKs + ks) : 0.f;
                        const float sc1 = (r1 < n) ? __ldg(g.act_scales + static_cast<std::size_t>(pb + r1) * kActKs + ks) : 0.f;
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&d16[mt][nt][0]));
                            const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&d16[mt][nt][1]));
                            acc[mt][ng * 2 + nt][0] = fmaf(lo.x, sc0, acc[mt][ng * 2 + nt][0]);
                            acc[mt][ng * 2 + nt][1] = fmaf(lo.y, sc0, acc[mt][ng * 2 + nt][1]);
                            acc[mt][ng * 2 + nt][2] = fmaf(hi.x, sc1, acc[mt][ng * 2 + nt][2]);
                            acc[mt][ng * 2 + nt][3] = fmaf(hi.y, sc1, acc[mt][ng * 2 + nt][3]);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if constexpr (MODE == Mode::Up) {
        const float f0 = __ldg(g.factors0 + e) * 256.0f;
        const float f1 = __ldg(g.factors1 + e) * 256.0f;
        float* epi = reinterpret_cast<float*>(smem);
        if (mact > 0) {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt >= mact) break;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int row = (mt * 2 + wm) * 16 + (lane >> 2) + half * 8;
                    if (row >= n) continue;
                    const float xs = __ldg(g.x_scale + g.w.pair_token[pb + row]);
                    const float s0 = f0 * xs;
                    const float s1 = f1 * xs;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int cl   = wn * 32 + nt * 8 + c * 2;
                        const float c0 = acc[mt][nt][2 * half] * s0;
                        const float c1 = acc[mt][nt][2 * half + 1] * s1;
                        const float v  = (c0 / (1.f + __expf(-c0))) * c1;
                        epi[row * 64 + (cl >> 1)] = v;
                    }
                }
            }
        }
        __syncthreads();
        const int seg = tid & 3;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int row = (tid >> 2) + pass * 64;
            if (row < n) {
                float vals[16];
                float amax = 0.0f;
                const float* rp = epi + row * 64 + seg * 16;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    vals[i] = rp[i];
                    amax    = fmaxf(amax, fabsf(vals[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const float sc_out = pow2_scale_max32(amax);
                const float inv    = 1.0f / sc_out;
                std::uint32_t h[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const __half2 p = __floats2half2_rn(vals[2 * i] * inv, vals[2 * i + 1] * inv);
                    h[i] = *reinterpret_cast<const std::uint32_t*>(&p);
                }
                std::uint16_t* dst =
                    g.out + static_cast<std::size_t>(pb + row) * kInter + (n0 >> 1) + seg * 16;
                *reinterpret_cast<uint4*>(dst)     = make_uint4(h[0], h[1], h[2], h[3]);
                *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h[4], h[5], h[6], h[7]);
                if (seg == 0) {
                    g.act_scales[static_cast<std::size_t>(pb + row) * kActKs + (n0 >> 7)] = sc_out;
                }
            }
        }
    } else {
        const float f0 = __ldg(g.factors0 + e) * 256.0f;
        std::uint16_t* epi = reinterpret_cast<std::uint16_t*>(smem);
        if (mact > 0) {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt >= mact) break;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int row = (mt * 2 + wm) * 16 + (lane >> 2) + half * 8;
                    if (row >= n) continue;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int cl   = wn * 32 + nt * 8 + c * 2;
                        const float c0 = acc[mt][nt][2 * half] * f0;
                        const float c1 = acc[mt][nt][2 * half + 1] * f0;
                        *reinterpret_cast<std::uint32_t*>(epi + row * 128 + cl) = pack_bf16x2(c0, c1);
                    }
                }
            }
        }
        __syncthreads();
        const int col16 = tid & 15;
        const int r0    = tid >> 4;
#pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int row = r0 + pass * 16;
            if (row < n) {
                const int dst_p = g.w.pair_dst[pb + row];
                const uint4 v   = *reinterpret_cast<const uint4*>(epi + row * 128 + col16 * 8);
                *reinterpret_cast<uint4*>(g.out + static_cast<std::size_t>(dst_p) * kHidden + n0 + col16 * 8) = v;
            }
        }
    }
}

template <Mode MODE, int K>
void launch_wgemm_f16acc_tm128(const GemmF16Args& g, int grid, cudaStream_t stream) {
    constexpr int SMEM = CfgF16_128<K>::SMEM;
    static std::once_flag attr_once[16];
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    std::call_once(attr_once[cur_dev & 15], [] {
        const cudaError_t attr = cudaFuncSetAttribute(
            wgemm_f16acc_tm128_kernel<MODE, K>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        if (attr != cudaSuccess)
            throw std::runtime_error("moe_prefill: f16acc tm128 smem attr failed");
        (void)cudaFuncSetAttribute(
            wgemm_f16acc_tm128_kernel<MODE, K>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    wgemm_f16acc_tm128_kernel<MODE, K><<<grid, NT_F16_128, SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------ SM86 W4A8 INT8 TC MoE Prefill
// Uses mma.m16n8k32.s8 (2048 OPs/SM/clk = 2x FP16 TC on SM86 RTX 3090!) with:
//   - Per-64 HFMA2-magic (1152.0h) E2M1->INT8 weight decode (zero F2I, zero gather PRMT)
//   - Per-64 symmetric INT8 activations (AS=3, WS=2, cp_wait<1>(), zero-bank-conflict swizzle)
//   - Fused per-64 INT8 SwiGLU epilogue in Mode::Up -> int8_t ws.act (halves ws.act traffic!)

struct GemmW4A8Args {
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    const float* factors0;
    const float* factors1;
    const std::int8_t* a_i8;
    const float* x_scale_t;   // [K/64][T] for Mode::Up, nullptr for Mode::Down
    float* act_scales;        // [T*kTopK][kInter/64] written by Mode::Up, read by Mode::Down
    MoePrefillWorkspace w;
    void* out;                // int8_t* ws.act (Up) or uint16_t* ws.down (Down)
    int T;
    int max_tiles;
};

// Zero-bank-conflict 64-byte row swizzle for SM86 ldmatrix.x4 + cp.async.16:
__device__ __forceinline__ std::uint32_t swz64_b(int row, int seg) {
    return static_cast<std::uint32_t>((row << 6) + ((seg ^ ((row >> 1) & 3)) << 4));
}

__device__ __forceinline__ std::uint32_t ring_step_u32(std::uint32_t cur, std::uint32_t stride,
                                                       std::uint32_t limit) {
    cur += stride;
    return cur == limit ? 0u : cur;
}

template <int K, int TM_>
struct CfgI8 {
    static constexpr int TM         = TM_;
    static constexpr int TN_L       = 128;
    static constexpr int BK_L       = 64;
    static constexpr int MT_MAX     = TM / 16;  // 8 (TM=128) or 4 (TM=64)
    static constexpr int AS         = 3;
    static constexpr int WS         = 3;
    static constexpr int CODE_ROW   = K / 2;
    static constexpr int SCALE_ROW  = K / 16;
    static constexpr int WSTRIDE    = 48;   // 32 B code + 4 B scale + 12 B pad (0-way bank conflict)
    static constexpr int A_BYTES    = TM * BK_L;
    static constexpr int W_BYTES    = TN_L * WSTRIDE;
    static constexpr int OFF_W      = AS * A_BYTES;
    static constexpr int OFF_ASC    = OFF_W + WS * W_BYTES;
    static constexpr int ASC_BYTES  = 2 * TM * 4;  // double-buffered asc_smem[2][TM]
    static constexpr int SMEM       = OFF_ASC + ASC_BYTES;
    static_assert(K % 64 == 0 && SMEM <= 49152);
};

// Unified SM86 W4A8 INT8 Tensor Core NVFP4 MoE Prefill kernel (mma.sync.m16n8k32.s8 = 284 TOPS):
//   - 1 M-warp x 8 N-warps (all 8 warps active even on tail tiles n <= 64, STACK:0 LOCAL:0)
//   - 4-lane-split k=20.0f E2M1->INT8 PRMT LUT decode (exact on dominant E4M3 block)
//   - Biased mma_s8_bias (0x4B400000) + 1-FADD unbias (zero I2F, zero IADD3)
//   - Double-buffered asc_smem[2][TM] + 3-stage AS/WS ring (zero SMEM races)
template <Mode MODE, int K, int TM, bool PerTok = false>
__global__ void __launch_bounds__(256, 2) wgemm_i8_kernel(const GemmW4A8Args g) {
    constexpr int KS     = K / 64;
    constexpr int NE     = MODE == Mode::Up ? 2 * kInter : kHidden;
    constexpr int kActKs = kInter / 64;
    using C              = CfgI8<K, TM>;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::OFF_W;
    float* asc_smem       = reinterpret_cast<float*>(smem + C::OFF_ASC);

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;  // 0..7 (each warp owns TM M-rows x 16 N-cols: nt=0..1)
    const int n_lane = lane >> 2; // 0..7
    const int c      = lane & 3;  // 0..3

    constexpr int NTILES_N = NE / C::TN_L;
    const int tile_idx     = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) - tile_idx * NTILES_N) * C::TN_L;
    const std::uint8_t* code_tile =
        g.codes + (static_cast<std::int64_t>(e) * NE + n0) * C::CODE_ROW;
    const std::uint8_t* scale_tile =
        g.scales + (static_cast<std::int64_t>(e) * NE + n0) * C::SCALE_ROW;

    // A loader setup
    const int a_seg_ld = tid & 3;
    const int a_r0     = tid >> 2;  // 0..63
    const int rr0      = a_r0 < n ? a_r0 : 0;
    const std::int8_t* arow0 =
        (MODE == Mode::Up)
            ? (g.a_i8 + static_cast<std::size_t>(g.w.pair_token[pb + rr0]) * K)
            : (g.a_i8 + static_cast<std::size_t>(pb + rr0) * K);
    const std::int8_t* arow1 = nullptr;
    if constexpr (TM == 128) {
        const int a_r1 = a_r0 + 64;
        const int rr1  = a_r1 < n ? a_r1 : 0;
        arow1 = (MODE == Mode::Up)
                    ? (g.a_i8 + static_cast<std::size_t>(g.w.pair_token[pb + rr1]) * K)
                    : (g.a_i8 + static_cast<std::size_t>(pb + rr1) * K);
    }

    // W + scale loader setup (256 threads: 128 rows x 2 16B code chunks + 128 x 4B scales)
    const int w_r   = tid >> 1;  // 0..127
    const int w_seg = tid & 1;   // 0..1
    const std::uint8_t* w_csrc = code_tile + static_cast<std::int64_t>(w_r) * C::CODE_ROW + w_seg * 16;
    const std::uint8_t* w_ssrc = scale_tile + static_cast<std::int64_t>(tid) * C::SCALE_ROW;
    const std::uint32_t w_cdst = static_cast<std::uint32_t>(w_r * C::WSTRIDE + w_seg * 16);
    const std::uint32_t w_sdst = static_cast<std::uint32_t>(tid * C::WSTRIDE + 32);

    const std::uint32_t a_dst0 = swz64_b(a_r0, a_seg_ld);
    const std::uint32_t a_dst1 = (TM == 128) ? swz64_b(a_r0 + 64, a_seg_ld) : 0u;
    const int a_bytes0 = (a_r0 < n) ? 16 : 0;
    const int a_bytes1 = (TM == 128 && (a_r0 + 64) < n) ? 16 : 0;

    auto load_a = [&](std::uint32_t stage_off, int ks) {
        unsigned char* dst = a_smem + stage_off;
        cp_async16(dst + a_dst0, arow0 + ks * 64 + a_seg_ld * 16, a_bytes0);
        if constexpr (TM == 128) {
            cp_async16(dst + a_dst1, arow1 + ks * 64 + a_seg_ld * 16, a_bytes1);
        }
    };
    auto load_w = [&](std::uint32_t stage_off, int ks) {
        unsigned char* dst = w_smem + stage_off;
        cp_async16(dst + w_cdst, w_csrc + ks * 32, 16);
        if (tid < 128) {
            cp_async4(dst + w_sdst, w_ssrc + ks * 4);
        }
    };

    // Pre-cache token index for asc_smem loads (avoids extra global pair_token load in K-loop)
    const int asc_tok =
        (MODE == Mode::Up && tid < TM && tid < n) ? g.w.pair_token[pb + tid] : 0;

    // Prologue: stage ks=0 and ks=1
    load_a(0u, 0);
    load_w(0u, 0);
    cp_commit();
    if constexpr (KS > 1) {
        load_a(static_cast<std::uint32_t>(C::A_BYTES), 1);
        load_w(static_cast<std::uint32_t>(C::W_BYTES), 1);
        cp_commit();
    }

    const std::uint32_t a_smem_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(a_smem));
    const std::uint32_t a_off0 = swz64_b(lane & 15, lane >> 4);
    const std::uint32_t a_off1 = swz64_b(lane & 15, 2 + (lane >> 4));
    const int w_row0_off = (warp * 16 + n_lane) * C::WSTRIDE;
    const int w_row1_off = (warp * 16 + 8 + n_lane) * C::WSTRIDE;
    const int mact = (n + 15) >> 4;

    float acc[C::MT_MAX][2][4];
#pragma unroll
    for (int mt = 0; mt < C::MT_MAX; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc[mt][nt][0] = 0.0f;
            acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f;
            acc[mt][nt][3] = 0.0f;
        }
    }

    std::uint32_t a_rd = 0u;
    std::uint32_t w_rd = 0u;
    std::uint32_t a_wr = static_cast<std::uint32_t>(2 * C::A_BYTES);
    std::uint32_t w_wr = static_cast<std::uint32_t>(2 * C::W_BYTES);
    constexpr std::uint32_t kALim = static_cast<std::uint32_t>(C::AS * C::A_BYTES);
    constexpr std::uint32_t kWLim = static_cast<std::uint32_t>(C::WS * C::W_BYTES);

    const int quad_base = lane & ~3;
    const int sm0_e_src = c * 8;
    const int sm0_o_src = c * 8 + 4;
    const int sm1_e_src = c * 8 + 2;
    const int sm1_o_src = c * 8 + 6;

#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        float* asc_cur = asc_smem + (ks & 1) * TM;
        if constexpr (!PerTok) {
            if (tid < TM) {
                if (tid < n) {
                    if constexpr (MODE == Mode::Up) {
                        asc_cur[tid] = __ldg(g.x_scale_t + static_cast<std::size_t>(ks) * g.T + asc_tok);
                    } else {
                        asc_cur[tid] = __ldg(g.act_scales + static_cast<std::size_t>(pb + tid) * kActKs + ks);
                    }
                } else {
                    asc_cur[tid] = 0.0f;
                }
            }
        }
        cp_wait<1>();
        __syncthreads();

        if (ks + 2 < KS) {
            load_a(a_wr, ks + 2);
            load_w(w_wr, ks + 2);
            a_wr = ring_step_u32(a_wr, static_cast<std::uint32_t>(C::A_BYTES), kALim);
            w_wr = ring_step_u32(w_wr, static_cast<std::uint32_t>(C::W_BYTES), kWLim);
        }
        cp_commit();

        const unsigned char* w_stage = w_smem + w_rd;
        const unsigned char* wr0     = w_stage + w_row0_off;
        const unsigned char* wr1     = w_stage + w_row1_off;
        // Clear any 0x7F E4M3FN NaN byte branchlessly so float2_from_e4m3x2 is 100% finite.
        auto clean_e4m3x4 = [](std::uint32_t w) -> std::uint32_t {
            w &= 0x7F7F7F7Fu;
            // Byte b == 0x7F iff ((b + 1) & 0x80) != 0 since MSB is already 0.
            const std::uint32_t nan_msb = (w + 0x01010101u) & 0x80808080u;
            const std::uint32_t nan_msk = nan_msb - (nan_msb >> 7);
            return w & ~nan_msk;
        };
        const std::uint32_t sc0 = clean_e4m3x4(*reinterpret_cast<const std::uint32_t*>(wr0 + 32));
        const std::uint32_t sc1 = clean_e4m3x4(*reinterpret_cast<const std::uint32_t*>(wr1 + 32));

        // 4-lane split: c=0,1 compute smax & inv for nt=0; c=2,3 compute for nt=1.
        const std::uint32_t my_sc   = (c < 2) ? sc0 : sc1;
        const float my_smax         = float2_from_e4m3x2(static_cast<std::uint16_t>(max_u8x4(my_sc))).x;
        const float my_inv          = my_smax > 0.0f ? (20.0f * __frcp_rn(my_smax)) : 0.0f;
        const float sm0_e           = __shfl_sync(0xffffffffu, my_smax, sm0_e_src);
        const float sm0_o           = __shfl_sync(0xffffffffu, my_smax, sm0_o_src);
        const float sm1_e           = __shfl_sync(0xffffffffu, my_smax, sm1_e_src);
        const float sm1_o           = __shfl_sync(0xffffffffu, my_smax, sm1_o_src);
        const float inv0            = __shfl_sync(0xffffffffu, my_inv, quad_base | 0);
        const float inv1            = __shfl_sync(0xffffffffu, my_inv, quad_base | 2);

        // Decode B fragments b0[lkk][nt], b1[lkk][nt] once for all mt=0..MT_MAX-1
        std::uint32_t b0[2][2], b1[2][2];
        const float m_lo0 = (c & 1) ? 2.0f : 0.0f;
        const float m_lo1 = (c & 1) ? 3.0f : 0.5f;
        const float m_lo2 = (c & 1) ? 4.0f : 1.0f;
        const float m_lo3 = (c & 1) ? 6.0f : 1.5f;
        const std::uint32_t pair_sel = (c < 2) ? 0x4420u : 0x4431u;

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const std::uint32_t sc_nt = (nt == 0) ? sc0 : sc1;
            const float inv_nt        = (nt == 0) ? inv0 : inv1;
            const unsigned char* wr   = (nt == 0) ? wr0 : wr1;
            const std::uint32_t sc_pair = detail::prmt_b32(sc_nt, 0u, pair_sel);
            const float2 sc_f2          = float2_from_e4m3x2(static_cast<std::uint16_t>(sc_pair));
#pragma unroll
            for (int lkk = 0; lkk < 2; ++lkk) {
                const float r = ((lkk == 0) ? sc_f2.x : sc_f2.y) * inv_nt;
                const std::uint32_t lut = e2m1_lut_u8x4(m_lo0, m_lo1, m_lo2, m_lo3, r);
                const std::uint32_t l0_lo = __shfl_sync(0xffffffffu, lut, quad_base | 0);
                const std::uint32_t l0_hi = __shfl_sync(0xffffffffu, lut, quad_base | 1);
                const std::uint32_t l1_lo = __shfl_sync(0xffffffffu, lut, quad_base | 2);
                const std::uint32_t l1_hi = __shfl_sync(0xffffffffu, lut, quad_base | 3);
                const std::uint32_t u0 =
                    *reinterpret_cast<const std::uint16_t*>(wr + lkk * 16 + c * 2);
                const std::uint32_t u1 =
                    *reinterpret_cast<const std::uint16_t*>(wr + lkk * 16 + 8 + c * 2);
                b0[lkk][nt] = e2m1x4_lut_s8x4(u0, l0_lo, l0_hi);
                b1[lkk][nt] = e2m1x4_lut_s8x4(u1, l1_lo, l1_hi);
            }
        }

        // Stream mt = 0..MT_MAX-1 with double-buffered A fragments and biased MMA
        const std::uint32_t a_kk0 = a_smem_base + a_rd + a_off0;
        const std::uint32_t a_kk1 = a_smem_base + a_rd + a_off1;
        std::uint32_t af0[4], af1[4];
        if (mact > 0) {
            ldmatrix_x4(af0[0], af0[1], af0[2], af0[3], a_kk0);
        }
#pragma unroll
        for (int mt = 0; mt < C::MT_MAX; ++mt) {
            if (mt < mact) {
                ldmatrix_x4(af1[0], af1[1], af1[2], af1[3], a_kk1 + static_cast<std::uint32_t>(mt * 1024));
                int t0[4], t1[4];
                mma_s8_bias(t0[0], t0[1], t0[2], t0[3], af0[0], af0[1], af0[2], af0[3], b0[0][0], b1[0][0]);
                mma_s8_bias(t1[0], t1[1], t1[2], t1[3], af0[0], af0[1], af0[2], af0[3], b0[0][1], b1[0][1]);
                if (mt + 1 < mact) {
                    ldmatrix_x4(af0[0], af0[1], af0[2], af0[3],
                                a_kk0 + static_cast<std::uint32_t>((mt + 1) * 1024));
                }
                mma_s8(t0[0], t0[1], t0[2], t0[3], af1[0], af1[1], af1[2], af1[3], b0[1][0], b1[1][0]);
                mma_s8(t1[0], t1[1], t1[2], t1[3], af1[0], af1[1], af1[2], af1[3], b0[1][1], b1[1][1]);
                float f0v[4], f1v[4];
                unbias_s32x4(t0, f0v);
                unbias_s32x4(t1, f1v);
                if constexpr (PerTok) {
                    acc[mt][0][0] = fmaf(f0v[0], sm0_e, acc[mt][0][0]);
                    acc[mt][0][1] = fmaf(f0v[1], sm0_o, acc[mt][0][1]);
                    acc[mt][0][2] = fmaf(f0v[2], sm0_e, acc[mt][0][2]);
                    acc[mt][0][3] = fmaf(f0v[3], sm0_o, acc[mt][0][3]);
                    acc[mt][1][0] = fmaf(f1v[0], sm1_e, acc[mt][1][0]);
                    acc[mt][1][1] = fmaf(f1v[1], sm1_o, acc[mt][1][1]);
                    acc[mt][1][2] = fmaf(f1v[2], sm1_e, acc[mt][1][2]);
                    acc[mt][1][3] = fmaf(f1v[3], sm1_o, acc[mt][1][3]);
                } else {
                    const float asl = asc_cur[mt * 16 + n_lane];
                    const float ash = asc_cur[mt * 16 + n_lane + 8];
                    acc[mt][0][0] = fmaf(f0v[0], asl * sm0_e, acc[mt][0][0]);
                    acc[mt][0][1] = fmaf(f0v[1], asl * sm0_o, acc[mt][0][1]);
                    acc[mt][0][2] = fmaf(f0v[2], ash * sm0_e, acc[mt][0][2]);
                    acc[mt][0][3] = fmaf(f0v[3], ash * sm0_o, acc[mt][0][3]);
                    acc[mt][1][0] = fmaf(f1v[0], asl * sm1_e, acc[mt][1][0]);
                    acc[mt][1][1] = fmaf(f1v[1], asl * sm1_o, acc[mt][1][1]);
                    acc[mt][1][2] = fmaf(f1v[2], ash * sm1_e, acc[mt][1][2]);
                    acc[mt][1][3] = fmaf(f1v[3], ash * sm1_o, acc[mt][1][3]);
                }
                asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
            }
        }
        a_rd = ring_step_u32(a_rd, static_cast<std::uint32_t>(C::A_BYTES), kALim);
        w_rd = ring_step_u32(w_rd, static_cast<std::uint32_t>(C::W_BYTES), kWLim);
    }
    cp_wait<0>();
    __syncthreads();

    // Scale by 1/20.0f to undo k_e2m1_int_scale=20.0f
    const float f0 = __ldg(g.factors0 + e) * (1.0f / 20.0f);
    const float f1 = __ldg(g.factors1 + e) * (1.0f / 20.0f);

    if constexpr (MODE == Mode::Up) {
        constexpr int kEpiStride = 68;  // 0-way bank conflict; 128*68*4 = 34,816 B <= SMEM
        float* epi = reinterpret_cast<float*>(smem);
        if constexpr (PerTok) {
            if (tid < TM) {
                asc_smem[tid] = (tid < n) ? __ldg(g.x_scale_t + asc_tok) : 0.0f;
            }
            __syncthreads();
        }
#pragma unroll
        for (int mt = 0; mt < C::MT_MAX; ++mt) {
            if (mt >= mact) break;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + n_lane + half * 8;
                if (row >= n) continue;
                const float rsc = PerTok ? asc_smem[row] : 1.0f;
                const float rf0 = f0 * rsc;
                const float rf1 = f1 * rsc;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl   = warp * 16 + nt * 8 + c * 2;
                    const float c0 = acc[mt][nt][2 * half] * rf0;
                    const float c1 = acc[mt][nt][2 * half + 1] * rf1;
                    const float v  = (c0 / (1.0f + __expf(-c0))) * c1;
                    epi[row * kEpiStride + (cl >> 1)] = v;
                }
            }
        }
        __syncthreads();
        const int seg = tid & 3;
        auto* out_i8  = static_cast<std::int8_t*>(g.out);
        constexpr int kPasses = TM / 64;
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            const int row = (tid >> 2) + pass * 64;
            if (row < n) {
                float vals[16];
                float amax = 0.0f;
                const float* rp = epi + row * kEpiStride + seg * 16;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    vals[i] = rp[i];
                    amax    = fmaxf(amax, fabsf(vals[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const float sc_out = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv    = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const uint4 packed = make_uint4(
                    pack_s8x4_moe(vals[0], vals[1], vals[2], vals[3], inv),
                    pack_s8x4_moe(vals[4], vals[5], vals[6], vals[7], inv),
                    pack_s8x4_moe(vals[8], vals[9], vals[10], vals[11], inv),
                    pack_s8x4_moe(vals[12], vals[13], vals[14], vals[15], inv));
                std::int8_t* dst =
                    out_i8 + static_cast<std::size_t>(pb + row) * kInter + (n0 >> 1) + seg * 16;
                *reinterpret_cast<uint4*>(dst) = packed;
                if (seg == 0) {
                    g.act_scales[static_cast<std::size_t>(pb + row) * kActKs + (n0 >> 7)] = sc_out;
                }
            }
        }
    } else {
        constexpr int kEpiStride = 136;  // 0-way bank conflict + 16B aligned uint4; 128*136*2 = 34,816 B
        std::uint16_t* epi = reinterpret_cast<std::uint16_t*>(smem);
#pragma unroll
        for (int mt = 0; mt < C::MT_MAX; ++mt) {
            if (mt >= mact) break;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + n_lane + half * 8;
                if (row >= n) continue;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int cl   = warp * 16 + nt * 8 + c * 2;
                    const float c0 = acc[mt][nt][2 * half] * f0;
                    const float c1 = acc[mt][nt][2 * half + 1] * f0;
                    *reinterpret_cast<std::uint32_t*>(epi + row * kEpiStride + cl) = pack_bf16x2(c0, c1);
                }
            }
        }
        __syncthreads();
        const int seg = tid & 3;
        auto* out_bf  = static_cast<std::uint16_t*>(g.out);
        constexpr int kPasses = TM / 64;
#pragma unroll
        for (int pass = 0; pass < kPasses; ++pass) {
            const int row = (tid >> 2) + pass * 64;
            if (row < n) {
                const int dst_p  = g.w.pair_dst[pb + row];
                const uint4* src = reinterpret_cast<const uint4*>(epi + row * kEpiStride + seg * 32);
                uint4* dst       = reinterpret_cast<uint4*>(
                    out_bf + static_cast<std::size_t>(dst_p) * kHidden + n0 + seg * 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = src[i];
            }
        }
    }
}

template <Mode MODE, int K, int TM, bool PerTok = false>
void launch_wgemm_i8(const GemmW4A8Args& g, int grid, cudaStream_t stream) {
    using C = CfgI8<K, TM>;
    static std::once_flag once[16];
    int dev = 0;
    (void)cudaGetDevice(&dev);
    std::call_once(once[dev & 15], [] {
        CUDA_CHECK(cudaFuncSetAttribute(wgemm_i8_kernel<MODE, K, TM, PerTok>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
        CUDA_CHECK(cudaFuncSetAttribute(wgemm_i8_kernel<MODE, K, TM, PerTok>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    });
    wgemm_i8_kernel<MODE, K, TM, PerTok><<<grid, 256, C::SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

template <Mode MODE, int K, bool PerTok = false>
void launch_wgemm_w4a8_tm128(const GemmW4A8Args& g, int grid, cudaStream_t stream) {
    launch_wgemm_i8<MODE, K, 128, PerTok>(g, grid, stream);
}


// Wave C+ (Single-read activation W4A8 Down, concept adapted from bpx03/QEngine k_moe_dn_q2, MIT):
// Keeps full TM (128 or 64) per CTA so w2 weights are NEVER duplicated (1x weight reads!),
// loads all KS=kInter/64 slices of ws.act into SMEM ONCE (32 KiB for TM=128, TP2 kInter=256),
// and splits N=2048 across N_SPLITS=2 CTAs (8 x 128 output cols/CTA -> 8x fewer ws.act HBM reads,
// 2x SM load balance on hot experts, STACK:0 LOCAL:0, 46.5 KiB SMEM -> 2 CTAs/SM on sm_86).
template <int TM_, int N_SPLITS_>
struct CfgI8DnSingle {
    static constexpr int TM         = TM_;
    static constexpr int N_SPLITS   = N_SPLITS_;
    static constexpr int TN_L       = 128;
    static constexpr int BK_L       = 64;
    static constexpr int KS         = kInter / BK_L;               // 4 in TP2, 8 in TP1
    static constexpr int NSTEPS     = (kHidden / TN_L) / N_SPLITS; // 8 when N_SPLITS=2
    static constexpr int CODE_ROW   = kInter / 2;
    static constexpr int SCALE_ROW  = kInter / 16;
    static constexpr int WSTRIDE    = 48;
    static constexpr int A_SLICE    = TM * BK_L;
    static constexpr int A_BYTES    = KS * A_SLICE;                // 32,768 B for TM=128 TP2
    static constexpr int W_BYTES    = TN_L * WSTRIDE;              // 6,144 B
    static constexpr int OFF_W      = A_BYTES;
    static constexpr int OFF_ASC    = OFF_W + 2 * W_BYTES;
    static constexpr int OFF_DSTP   = OFF_ASC + KS * TM * 4;
    static constexpr int SMEM       = OFF_DSTP + TM * 4;           // 47,616 B (46.5 KiB) for TM=128 TP2
    static_assert((kInter % 64) == 0 && kHidden == 2048 && (16 % N_SPLITS) == 0);
};

template <int TM, int N_SPLITS, int MTT>
__device__ __forceinline__ void dn_single_act_body(
    const GemmW4A8Args& g, int e, int n, int step0,
    unsigned char* a_smem, unsigned char* w_smem, const float* asc_smem, const int* dst_p_smem,
    const std::uint8_t* code_e, const std::uint8_t* scale_e) {
    using C = CfgI8DnSingle<TM, N_SPLITS>;
    const int tid       = static_cast<int>(threadIdx.x);
    const int lane      = tid & 31;
    const int warp      = tid >> 5;
    const int n_lane    = lane >> 2;
    const int c         = lane & 3;
    const std::uint32_t a_smem_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(a_smem));

    auto load_w = [&](std::uint32_t stage_off, int step, int ks) {
        unsigned char* dst = w_smem + stage_off;
        const int n0   = (step0 + step) * C::TN_L;
        const int w_r  = tid >> 1;
        const int w_sg = tid & 1;
        cp_async16(dst + static_cast<std::uint32_t>(w_r * C::WSTRIDE + w_sg * 16),
                   code_e + static_cast<std::int64_t>(n0 + w_r) * C::CODE_ROW + ks * 32 + w_sg * 16, 16);
        if (tid < 128) {
            cp_async4(dst + static_cast<std::uint32_t>(tid * C::WSTRIDE + 32),
                      scale_e + static_cast<std::int64_t>(n0 + tid) * C::SCALE_ROW + ks * 4);
        }
    };

    auto clean_e4m3x4 = [](std::uint32_t w) -> std::uint32_t {
        w &= 0x7F7F7F7Fu;
        const std::uint32_t nan_msb = (w + 0x01010101u) & 0x80808080u;
        const std::uint32_t nan_msk = nan_msb - (nan_msb >> 7);
        return w & ~nan_msk;
    };

#pragma unroll 1
    for (int step = 0; step < C::NSTEPS; ++step) {
        float acc[MTT][2][4];
#pragma unroll
        for (int mt = 0; mt < MTT; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc[mt][nt][0] = 0.0f;
                acc[mt][nt][1] = 0.0f;
                acc[mt][nt][2] = 0.0f;
                acc[mt][nt][3] = 0.0f;
            }
        }
#pragma unroll 1
        for (int ks = 0; ks < C::KS; ++ks) {
            const int gstep = step * C::KS + ks;
            const std::uint32_t cur_off = (gstep & 1) ? static_cast<std::uint32_t>(C::W_BYTES) : 0u;
            const std::uint32_t nxt_off = (gstep & 1) ? 0u : static_cast<std::uint32_t>(C::W_BYTES);
            if (gstep + 1 < C::NSTEPS * C::KS) {
                const int ng = gstep + 1;
                load_w(nxt_off, ng / C::KS, ng % C::KS);
                cp_commit();
            }

            const unsigned char* w_stage = w_smem + cur_off;
            const unsigned char* wr0     = w_stage + (warp * 16 + n_lane) * C::WSTRIDE;
            const unsigned char* wr1     = wr0 + 8 * C::WSTRIDE;
            const std::uint32_t sc0 = clean_e4m3x4(*reinterpret_cast<const std::uint32_t*>(wr0 + 32));
            const std::uint32_t sc1 = clean_e4m3x4(*reinterpret_cast<const std::uint32_t*>(wr1 + 32));

            const int quad_base       = lane & ~3;
            const std::uint32_t my_sc = (c < 2) ? sc0 : sc1;
            const float my_smax       = float2_from_e4m3x2(static_cast<std::uint16_t>(max_u8x4(my_sc))).x;
            const float my_inv        = my_smax > 0.0f ? (20.0f * __frcp_rn(my_smax)) : 0.0f;
            const float sm0_e         = __shfl_sync(0xffffffffu, my_smax, c * 8);
            const float sm0_o         = __shfl_sync(0xffffffffu, my_smax, c * 8 + 4);
            const float sm1_e         = __shfl_sync(0xffffffffu, my_smax, c * 8 + 2);
            const float sm1_o         = __shfl_sync(0xffffffffu, my_smax, c * 8 + 6);
            const float inv0          = __shfl_sync(0xffffffffu, my_inv, quad_base | 0);
            const float inv1          = __shfl_sync(0xffffffffu, my_inv, quad_base | 2);

            const float m_lo0 = (c & 1) ? 2.0f : 0.0f;
            const float m_lo1 = (c & 1) ? 3.0f : 0.5f;
            const float m_lo2 = (c & 1) ? 4.0f : 1.0f;
            const float m_lo3 = (c & 1) ? 6.0f : 1.5f;
            const std::uint32_t pair_sel = (c < 2) ? 0x4420u : 0x4431u;
            std::uint32_t b0[2][2], b1[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const std::uint32_t sc_nt   = (nt == 0) ? sc0 : sc1;
                const float inv_nt          = (nt == 0) ? inv0 : inv1;
                const unsigned char* wr     = (nt == 0) ? wr0 : wr1;
                const std::uint32_t sc_pair = detail::prmt_b32(sc_nt, 0u, pair_sel);
                const float2 sc_f2          = float2_from_e4m3x2(static_cast<std::uint16_t>(sc_pair));
#pragma unroll
                for (int lkk = 0; lkk < 2; ++lkk) {
                    const float r = ((lkk == 0) ? sc_f2.x : sc_f2.y) * inv_nt;
                    const std::uint32_t lut   = e2m1_lut_u8x4(m_lo0, m_lo1, m_lo2, m_lo3, r);
                    const std::uint32_t l0_lo = __shfl_sync(0xffffffffu, lut, quad_base | 0);
                    const std::uint32_t l0_hi = __shfl_sync(0xffffffffu, lut, quad_base | 1);
                    const std::uint32_t l1_lo = __shfl_sync(0xffffffffu, lut, quad_base | 2);
                    const std::uint32_t l1_hi = __shfl_sync(0xffffffffu, lut, quad_base | 3);
                    const std::uint32_t u0    = *reinterpret_cast<const std::uint16_t*>(wr + lkk * 16 + c * 2);
                    const std::uint32_t u1    = *reinterpret_cast<const std::uint16_t*>(wr + lkk * 16 + 8 + c * 2);
                    b0[lkk][nt] = e2m1x4_lut_s8x4(u0, l0_lo, l0_hi);
                    b1[lkk][nt] = e2m1x4_lut_s8x4(u1, l1_lo, l1_hi);
                }
            }

            const std::uint32_t a_kk0 = a_smem_base + static_cast<std::uint32_t>(ks * C::A_SLICE) + swz64_b(lane & 15, lane >> 4);
            const std::uint32_t a_kk1 = a_smem_base + static_cast<std::uint32_t>(ks * C::A_SLICE) + swz64_b(lane & 15, 2 + (lane >> 4));
            const float* asc_cur      = asc_smem + ks * C::TM;
            std::uint32_t af0[4], af1[4];
            ldmatrix_x4(af0[0], af0[1], af0[2], af0[3], a_kk0);
#pragma unroll
            for (int mt = 0; mt < MTT; ++mt) {
                ldmatrix_x4(af1[0], af1[1], af1[2], af1[3], a_kk1 + static_cast<std::uint32_t>(mt * 1024));
                int t0[4], t1[4];
                mma_s8_bias(t0[0], t0[1], t0[2], t0[3], af0[0], af0[1], af0[2], af0[3], b0[0][0], b1[0][0]);
                mma_s8_bias(t1[0], t1[1], t1[2], t1[3], af0[0], af0[1], af0[2], af0[3], b0[0][1], b1[0][1]);
                if (mt + 1 < MTT) {
                    ldmatrix_x4(af0[0], af0[1], af0[2], af0[3],
                                a_kk0 + static_cast<std::uint32_t>((mt + 1) * 1024));
                }
                mma_s8(t0[0], t0[1], t0[2], t0[3], af1[0], af1[1], af1[2], af1[3], b0[1][0], b1[1][0]);
                mma_s8(t1[0], t1[1], t1[2], t1[3], af1[0], af1[1], af1[2], af1[3], b0[1][1], b1[1][1]);
                float f0v[4], f1v[4];
                unbias_s32x4(t0, f0v);
                unbias_s32x4(t1, f1v);
                const float asl = asc_cur[mt * 16 + n_lane];
                const float ash = asc_cur[mt * 16 + n_lane + 8];
                acc[mt][0][0] = fmaf(f0v[0], asl * sm0_e, acc[mt][0][0]);
                acc[mt][0][1] = fmaf(f0v[1], asl * sm0_o, acc[mt][0][1]);
                acc[mt][0][2] = fmaf(f0v[2], ash * sm0_e, acc[mt][0][2]);
                acc[mt][0][3] = fmaf(f0v[3], ash * sm0_o, acc[mt][0][3]);
                acc[mt][1][0] = fmaf(f1v[0], asl * sm1_e, acc[mt][1][0]);
                acc[mt][1][1] = fmaf(f1v[1], asl * sm1_o, acc[mt][1][1]);
                acc[mt][1][2] = fmaf(f1v[2], ash * sm1_e, acc[mt][1][2]);
                acc[mt][1][3] = fmaf(f1v[3], ash * sm1_o, acc[mt][1][3]);
                asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
            }

            if (gstep + 1 < C::NSTEPS * C::KS) {
                cp_wait<0>();
                __syncthreads();
            }
        }

        const float f0     = __ldg(g.factors0 + e) * (1.0f / 20.0f);
        auto* out_bf       = static_cast<std::uint16_t*>(g.out);
        const int col_base = (step0 + step) * C::TN_L + warp * 16 + c * 2;
#pragma unroll
        for (int mt = 0; mt < MTT; ++mt) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + n_lane + half * 8;
                if (row < n) {
                    const int dst_p = dst_p_smem[row];
                    std::uint16_t* dst = out_bf + static_cast<std::size_t>(dst_p) * kHidden + col_base;
                    *reinterpret_cast<std::uint32_t*>(dst) =
                        pack_bf16x2(acc[mt][0][2 * half] * f0, acc[mt][0][2 * half + 1] * f0);
                    *reinterpret_cast<std::uint32_t*>(dst + 8) =
                        pack_bf16x2(acc[mt][1][2 * half] * f0, acc[mt][1][2 * half + 1] * f0);
                }
            }
        }
    }
}

template <int TM, int N_SPLITS>
__global__ void __launch_bounds__(256, 2) wgemm_i8_down_single_act_kernel(const GemmW4A8Args g) {
    using C = CfgI8DnSingle<TM, N_SPLITS>;
    const int tile_idx = static_cast<int>(blockIdx.x) / N_SPLITS;
    if (tile_idx >= *g.w.tiles_n) return;
    const int split_id = static_cast<int>(blockIdx.x) - tile_idx * N_SPLITS;
    const int step0    = split_id * C::NSTEPS;
    const int4 tile    = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    if (n <= 0) return;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::OFF_W;
    float* asc_smem       = reinterpret_cast<float*>(smem + C::OFF_ASC);
    int* dst_p_smem       = reinterpret_cast<int*>(smem + C::OFF_DSTP);

    const int tid      = static_cast<int>(threadIdx.x);
    const int a_r0     = tid >> 2;
    const int a_seg_ld = tid & 3;
    const int a_bytes0 = (a_r0 < n) ? 16 : 0;
    const std::int8_t* arow0 = g.a_i8 + static_cast<std::size_t>(pb + (a_r0 < n ? a_r0 : 0)) * kInter;
    const std::int8_t* arow1 = nullptr;
    int a_bytes1 = 0;
    if constexpr (TM == 128) {
        const int a_r1 = a_r0 + 64;
        a_bytes1       = (a_r1 < n) ? 16 : 0;
        arow1          = g.a_i8 + static_cast<std::size_t>(pb + (a_r1 < n ? a_r1 : 0)) * kInter;
    }

#pragma unroll
    for (int ks = 0; ks < C::KS; ++ks) {
        cp_async16(a_smem + ks * C::A_SLICE + swz64_b(a_r0, a_seg_ld),
                   arow0 + ks * C::BK_L + a_seg_ld * 16, a_bytes0);
        if constexpr (TM == 128) {
            cp_async16(a_smem + ks * C::A_SLICE + swz64_b(a_r0 + 64, a_seg_ld),
                       arow1 + ks * C::BK_L + a_seg_ld * 16, a_bytes1);
        }
    }

    const std::uint8_t* code_e =
        g.codes + static_cast<std::int64_t>(e) * kHidden * C::CODE_ROW;
    const std::uint8_t* scale_e =
        g.scales + static_cast<std::int64_t>(e) * kHidden * C::SCALE_ROW;
    const int w_r   = tid >> 1;
    const int w_seg = tid & 1;
    const int n0_init = step0 * C::TN_L;
    cp_async16(w_smem + w_r * C::WSTRIDE + w_seg * 16,
               code_e + static_cast<std::int64_t>(n0_init + w_r) * C::CODE_ROW + w_seg * 16, 16);
    if (tid < 128) {
        cp_async4(w_smem + tid * C::WSTRIDE + 32,
                  scale_e + static_cast<std::int64_t>(n0_init + tid) * C::SCALE_ROW);
    }
    cp_commit();

    constexpr int kAscTotal = C::TM * C::KS;
#pragma unroll
    for (int idx = tid; idx < kAscTotal; idx += 256) {
        const int r  = idx / C::KS;
        const int ks = idx % C::KS;
        asc_smem[ks * C::TM + r] =
            (r < n) ? __ldg(g.act_scales + static_cast<std::size_t>(pb + r) * C::KS + ks) : 0.0f;
    }
    if (tid < C::TM) {
        dst_p_smem[tid] = (tid < n) ? __ldg(g.w.pair_dst + pb + tid) : 0;
    }

    cp_wait<0>();
    __syncthreads();

    const int mact = (n + 15) >> 4;
    if constexpr (TM == 128) {
        switch (mact) {
            case 1: dn_single_act_body<TM, N_SPLITS, 1>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
            case 2: dn_single_act_body<TM, N_SPLITS, 2>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
            case 3: dn_single_act_body<TM, N_SPLITS, 3>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
            case 4: dn_single_act_body<TM, N_SPLITS, 4>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
            case 5: dn_single_act_body<TM, N_SPLITS, 5>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
            case 6: dn_single_act_body<TM, N_SPLITS, 6>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
            case 7: dn_single_act_body<TM, N_SPLITS, 7>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
            default: dn_single_act_body<TM, N_SPLITS, 8>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
        }
    } else {
        switch (mact) {
            case 1: dn_single_act_body<TM, N_SPLITS, 1>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
            case 2: dn_single_act_body<TM, N_SPLITS, 2>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
            case 3: dn_single_act_body<TM, N_SPLITS, 3>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
            default: dn_single_act_body<TM, N_SPLITS, 4>(g, e, n, step0, a_smem, w_smem, asc_smem, dst_p_smem, code_e, scale_e); break;
        }
    }
}

template <int TM, int N_SPLITS>
void launch_wgemm_i8_down_single(const GemmW4A8Args& g, int max_tiles, cudaStream_t stream) {
    using C = CfgI8DnSingle<TM, N_SPLITS>;
    static_assert(C::SMEM <= 49152);
    static std::once_flag once[16];
    int dev = 0;
    (void)cudaGetDevice(&dev);
    std::call_once(once[dev & 15], [] {
        CUDA_CHECK(cudaFuncSetAttribute(wgemm_i8_down_single_act_kernel<TM, N_SPLITS>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM));
        CUDA_CHECK(cudaFuncSetAttribute(wgemm_i8_down_single_act_kernel<TM, N_SPLITS>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    });
    wgemm_i8_down_single_act_kernel<TM, N_SPLITS><<<max_tiles * N_SPLITS, 256, C::SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

template <Mode MODE, int K, bool PerTok = false>
void launch_wgemm_w4a8_tm64(const GemmW4A8Args& g, int grid, cudaStream_t stream) {
    launch_wgemm_i8<MODE, K, 64, PerTok>(g, grid, stream);
}

template <Mode MODE, int K, int TM>
void launch_wgemm(const GemmArgs& g, int grid, cudaStream_t stream) {
    constexpr int SMEM = Cfg<K, TM>::SMEM;
    static std::once_flag attr_once[16];
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    std::call_once(attr_once[cur_dev & 15], [] {
        const cudaError_t attr = cudaFuncSetAttribute(
            wgemm_kernel<MODE, K, TM>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        if (attr != cudaSuccess) throw std::runtime_error("moe_prefill: shared memory attribute failed");
    });
    wgemm_kernel<MODE, K, TM><<<grid, NT, SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------ grouped TM=8 register-direct
// For batched decode/verify (T <= 64), >99.9% of active experts have <= 8 tokens.
// Direct-to-register NVFP4 decode + mma.m16n8k16 with Evict::first L2 streaming + 6 CTAs/SM
// matches moe_decode's HBM efficiency without SMEM weight staging or L2 cache thrashing.

__device__ __forceinline__ uint4 g8_ld_stream_u4(const void* p, std::uint64_t pol) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ std::uint16_t g8_ld_scale2(const void* p, std::uint64_t pol) {
    std::uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void g8_decode_nvfp4(uint4 q, std::uint16_t s, std::uint32_t (&o)[16]) {
    const std::uint32_t s_raw = f16x2_from_e4m3x2(s);
    const float2 sf           = __half22float2(*reinterpret_cast<const __half2*>(&s_raw));
    const __nv_bfloat162 slo  = __float2bfloat162_rn(sf.x);
    const __nv_bfloat162 shi  = __float2bfloat162_rn(sf.y);
    const std::uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const __nv_bfloat162 sc = w < 2 ? slo : shi;
        std::uint32_t h0, h1, h2, h3;
        bf16x2_from_e2m1x2_lo16(words[w], h0, h1);
        bf16x2_from_e2m1x2_lo16(words[w] >> 16, h2, h3);
        const __nv_bfloat162 p0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), sc);
        const __nv_bfloat162 p1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), sc);
        const __nv_bfloat162 p2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h2), sc);
        const __nv_bfloat162 p3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h3), sc);
        o[4 * w + 0] = *reinterpret_cast<const std::uint32_t*>(&p0);
        o[4 * w + 1] = *reinterpret_cast<const std::uint32_t*>(&p1);
        o[4 * w + 2] = *reinterpret_cast<const std::uint32_t*>(&p2);
        o[4 * w + 3] = *reinterpret_cast<const std::uint32_t*>(&p3);
    }
}

__device__ __forceinline__ void g8_mma_bf16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                            std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                            std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct G8WFrag {
    uint4 q0, q1;
    std::uint16_t s0, s1;
};

template <int K>
__device__ __forceinline__ void g8_load_w(G8WFrag& f, const std::uint8_t* codes,
                                          const std::uint8_t* scales, int c, std::uint64_t pol) {
    constexpr int CB = K / 2;
    constexpr int SB = K / 16;
    f.q0             = g8_ld_stream_u4(codes + 16 * c, pol);
    f.s0             = g8_ld_scale2(scales + 2 * c, pol);
    f.q1             = g8_ld_stream_u4(codes + 8 * CB + 16 * c, pol);
    f.s1             = g8_ld_scale2(scales + 8 * SB + 2 * c, pol);
}

__device__ __forceinline__ void g8_load_x(const __nv_bfloat16* xrow, int c, std::uint32_t (&xv)[16]) {
    if (xrow) {
        const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 xq = *reinterpret_cast<const uint4*>(xp + 16 * v);
            xv[4 * v + 0]  = xq.x;
            xv[4 * v + 1]  = xq.y;
            xv[4 * v + 2]  = xq.z;
            xv[4 * v + 3]  = xq.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) xv[v] = 0u;
    }
}

template <int kChunks>
__global__ void __launch_bounds__(128, kChunks <= 2 ? 6 : 4)
moe_grouped_up_kernel(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w13,
                      const std::uint8_t* __restrict__ w13_scale,
                      const float* __restrict__ gate_factor, const float* __restrict__ up_factor,
                      MoePrefillWorkspace ws) {
    constexpr int K      = kHidden;     // 2048
    constexpr int R      = 2 * kInter;  // 1024
    constexpr int CB     = K / 2;
    constexpr int SB     = K / 16;
    constexpr int kWarps = 4;
    constexpr int kIters = (K / 128) / kWarps;  // 4
    __shared__ float red[kWarps][32][4];

    pdl_wait();
    pdl_trigger();
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *pdl_coherent(ws.tiles_n)) return;
    const int4 tile = pdl_coherent(ws.tiles)[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int tile_n = static_cast<int>(blockIdx.x);

    const std::size_t row = static_cast<std::size_t>(e) * R + tile_n * 16 + g;
    const __nv_bfloat16* xrows[kChunks];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int r = ch * 8 + g;
        xrows[ch] =
            (r < n) ? (x + static_cast<std::size_t>(pdl_coherent(ws.pair_token)[pb + r]) * K)
                    : nullptr;
    }
    const std::uint64_t wpol  = l2::policy<l2::Evict::first>();
    const std::uint8_t* wrow  = w13 + row * CB;
    const std::uint8_t* wsrow = w13_scale + row * SB;

    G8WFrag nxt;
    g8_load_w<K>(nxt, wrow, wsrow, 4 * warp + t, wpol);
    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.f;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int c      = 4 * (warp + it * kWarps) + t;
        const G8WFrag cw = nxt;
        if (it + 1 < kIters) {
            g8_load_w<K>(nxt, wrow, wsrow, 4 * (warp + (it + 1) * kWarps) + t, wpol);
        }
        std::uint32_t a[16], b[16];
        g8_decode_nvfp4(cw.q0, cw.s0, a);
        g8_decode_nvfp4(cw.q1, cw.s1, b);
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            if (ch == 0 || ch * 8 < n) {
                std::uint32_t xv[16];
                g8_load_x(xrows[ch], c, xv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    g8_mma_bf16(d[ch], a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i],
                                xv[2 * i + 1]);
                }
            }
        }
    }

    const float factor = (g & 1) ? up_factor[e] : gate_factor[e];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0 && ch * 8 >= n) break;
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[ch][v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ww = 0; ww < kWarps; ++ww)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] *= factor;
            const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
            const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
            const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
            const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
            if ((g & 1) == 0) {
                const int p0 = tile_n * 8 + (g >> 1);
                const int p1 = p0 + 4;
                const int n0 = ch * 8 + 2 * t;
                const int n1 = n0 + 1;
                if (n0 < n) {
                    ws.act[static_cast<std::size_t>(pb + n0) * kInter + p0] =
                        __float2bfloat16_rn((s[0] / (1.f + expf(-s[0]))) * u0);
                    ws.act[static_cast<std::size_t>(pb + n0) * kInter + p1] =
                        __float2bfloat16_rn((s[2] / (1.f + expf(-s[2]))) * u2);
                }
                if (n1 < n) {
                    ws.act[static_cast<std::size_t>(pb + n1) * kInter + p0] =
                        __float2bfloat16_rn((s[1] / (1.f + expf(-s[1]))) * u1);
                    ws.act[static_cast<std::size_t>(pb + n1) * kInter + p1] =
                        __float2bfloat16_rn((s[3] / (1.f + expf(-s[3]))) * u3);
                }
            }
        }
    }
}

template <int kChunks>
__global__ void __launch_bounds__(128, kChunks <= 2 ? 6 : 4)
moe_grouped_down_kernel(const std::uint8_t* __restrict__ w2,
                        const std::uint8_t* __restrict__ w2_scale,
                        const float* __restrict__ w2_factor, MoePrefillWorkspace ws) {
    constexpr int K      = kInter;   // 512
    constexpr int R      = kHidden;  // 2048
    constexpr int CB     = K / 2;    // 256
    constexpr int SB     = K / 16;   // 32
    constexpr int kKW    = 2;
    constexpr int kIters = (K / 128) / kKW;  // 2
    __shared__ float red[2][kKW][32][4];

    pdl_wait();
    pdl_trigger();
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *pdl_coherent(ws.tiles_n)) return;
    const int4 tile = pdl_coherent(ws.tiles)[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int rg     = warp >> 1;  // 0 or 1 (16 rows each -> 32 rows/CTA)
    const int kw     = warp & 1;   // 0 or 1 (2 K-warps x 2 iters = 512 K)
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int r0_out = static_cast<int>(blockIdx.x) * 32 + rg * 16 + g;
    const int r1_out = r0_out + 8;

    const std::size_t row = static_cast<std::size_t>(e) * R + r0_out;
    const __nv_bfloat16* xrows[kChunks];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int r = ch * 8 + g;
        xrows[ch] =
            (r < n) ? (pdl_coherent(ws.act) + static_cast<std::size_t>(pb + r) * K) : nullptr;
    }
    const std::uint64_t wpol  = l2::policy<l2::Evict::first>();
    const std::uint8_t* wrow  = w2 + row * CB;
    const std::uint8_t* wsrow = w2_scale + row * SB;

    G8WFrag nxt;
    g8_load_w<K>(nxt, wrow, wsrow, 4 * kw + t, wpol);
    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.f;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int c      = 4 * (kw + it * kKW) + t;
        const G8WFrag cw = nxt;
        if (it + 1 < kIters) {
            g8_load_w<K>(nxt, wrow, wsrow, 4 * (kw + (it + 1) * kKW) + t, wpol);
        }
        std::uint32_t a[16], b[16];
        g8_decode_nvfp4(cw.q0, cw.s0, a);
        g8_decode_nvfp4(cw.q1, cw.s1, b);
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            if (ch == 0 || ch * 8 < n) {
                std::uint32_t xv[16];
                g8_load_x(xrows[ch], c, xv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    g8_mma_bf16(d[ch], a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i],
                                xv[2 * i + 1]);
                }
            }
        }
    }

    const float wf = w2_factor[e];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0 && ch * 8 >= n) break;
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[rg][kw][lane][v] = d[ch][v];
        __syncthreads();
        if (kw == 0) {
            const float s0 = (red[rg][0][lane][0] + red[rg][1][lane][0]) * wf;
            const float s1 = (red[rg][0][lane][1] + red[rg][1][lane][1]) * wf;
            const float s2 = (red[rg][0][lane][2] + red[rg][1][lane][2]) * wf;
            const float s3 = (red[rg][0][lane][3] + red[rg][1][lane][3]) * wf;
            const int n0   = ch * 8 + 2 * t;
            const int n1   = n0 + 1;
            if (n0 < n) {
                const int dst = pdl_coherent(ws.pair_dst)[pb + n0];
                ws.down[static_cast<std::size_t>(dst) * kHidden + r0_out] = __float2bfloat16_rn(s0);
                ws.down[static_cast<std::size_t>(dst) * kHidden + r1_out] = __float2bfloat16_rn(s2);
            }
            if (n1 < n) {
                const int dst = pdl_coherent(ws.pair_dst)[pb + n1];
                ws.down[static_cast<std::size_t>(dst) * kHidden + r0_out] = __float2bfloat16_rn(s1);
                ws.down[static_cast<std::size_t>(dst) * kHidden + r1_out] = __float2bfloat16_rn(s3);
            }
        }
    }
}

// ------------------------------------------------------------------ SM86 FP16-acc grouped TM=8/16/32
// 2x Tensor Core rate (128 TFLOPS FP16-acc) + 3x less NVFP4 decode ALU (direct FP16, no BF16 cvt)
// for batched verify/decode (T <= 256) on SM86.

template <int Half>
__device__ __forceinline__ void g8_decode_nvfp4_f16_half(uint4 q, std::uint16_t s,
                                                         std::uint32_t (&o)[8]) {
    const std::uint32_t ulo = detail::prmt_b32(static_cast<std::uint32_t>(s), 0u, 0x1404u);
    const std::uint32_t lo  = (ulo & 0x80008000u) | ((ulo >> 1) & 0x3F803F80u);
    const std::uint32_t sc_b =
        (Half == 0) ? detail::prmt_b32(lo, lo, 0x1010u) : detail::prmt_b32(lo, lo, 0x3232u);
    const __half2 sc             = *reinterpret_cast<const __half2*>(&sc_b);
    const std::uint32_t words[2] = {(Half == 0) ? q.x : q.z, (Half == 0) ? q.y : q.w};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        std::uint32_t h0, h1, h2, h3;
        f16x2_from_e2m1x2_pair_sw(words[w], h0, h1);
        f16x2_from_e2m1x2_pair_sw(words[w] >> 16, h2, h3);
        const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), sc);
        const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), sc);
        const __half2 p2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), sc);
        const __half2 p3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), sc);
        o[4 * w + 0] = *reinterpret_cast<const std::uint32_t*>(&p0);
        o[4 * w + 1] = *reinterpret_cast<const std::uint32_t*>(&p1);
        o[4 * w + 2] = *reinterpret_cast<const std::uint32_t*>(&p2);
        o[4 * w + 3] = *reinterpret_cast<const std::uint32_t*>(&p3);
    }
}

__device__ __forceinline__ void g8_mma_f16(std::uint32_t (&d16)[2], std::uint32_t a0,
                                           std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                                           std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, "
        "{%0,%1};"
        : "+r"(d16[0]), "+r"(d16[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int Half>
__device__ __forceinline__ void g8_load_x_u16_half(const std::uint16_t* xrow, int c,
                                                   std::uint32_t (&xv)[8]) {
    if (xrow != nullptr) {
        const uint4* xp = reinterpret_cast<const uint4*>(xrow + 32 * c);
        const uint4 v0  = xp[Half * 2 + 0];
        const uint4 v1  = xp[Half * 2 + 1];
        xv[0] = v0.x; xv[1] = v0.y; xv[2] = v0.z; xv[3] = v0.w;
        xv[4] = v1.x; xv[5] = v1.y; xv[6] = v1.z; xv[7] = v1.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = 0u;
    }
}

__global__ void __launch_bounds__(128)
quant_bf16_to_f16_pow2_k512_inplace_kernel(__nv_bfloat16* __restrict__ act, int pairs,
                                           float* __restrict__ act_scales) {
    // 4 warps per block -> 4 rows per block (1 warp = 32 threads * (kInter/32) elems = kInter cols)
    static_assert(kInter % 256 == 0, "kInter must be multiple of 256");
    constexpr int kVecs  = kInter / 256;       // 1 for TP2 (kInter=256), 2 for TP1 (kInter=512)
    constexpr int kElems = kVecs * 8;          // 8 or 16 elems per lane
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= pairs) return;
    __nv_bfloat16* rp = act + static_cast<std::size_t>(row) * kInter + lane * kElems;
    float fv[kElems];
    float amax = 0.0f;
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const uint4 u = *reinterpret_cast<const uint4*>(rp + v * 8);
        const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
            fv[v * 8 + 2 * i]     = p.x;
            fv[v * 8 + 2 * i + 1] = p.y;
            amax                  = fmaxf(amax, fmaxf(fabsf(p.x), fabsf(p.y)));
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float sc  = pow2_scale_max16(amax);
    const float inv = 1.0f / sc;
    if (lane == 0) act_scales[row] = sc;
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        std::uint32_t out_w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h = __floats2half2_rn(fv[v * 8 + 2 * i] * inv, fv[v * 8 + 2 * i + 1] * inv);
            out_w[i]        = *reinterpret_cast<const std::uint32_t*>(&h);
        }
        *reinterpret_cast<uint4*>(rp + v * 8) = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
    }
}

template <int kChunks>
__global__ void __launch_bounds__(128, 6)
moe_grouped_up_f16acc_kernel(const std::uint16_t* __restrict__ x_f16,
                             const float* __restrict__ x_scale,
                             const std::uint8_t* __restrict__ w13,
                             const std::uint8_t* __restrict__ w13_scale,
                             const float* __restrict__ gate_factor,
                             const float* __restrict__ up_factor, MoePrefillWorkspace ws) {
    constexpr int K      = kHidden;     // 2048
    constexpr int R      = 2 * kInter;  // 512 (TP2) / 1024 (TP1)
    constexpr int CB     = K / 2;
    constexpr int SB     = K / 16;
    constexpr int kWarps = 4;
    constexpr int kIters = (K / 128) / kWarps;  // 4 (keeps hot-expert straggler latency halved)
    __shared__ float red[kWarps][32][4];

    pdl_wait();
    pdl_trigger();
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *pdl_coherent(ws.tiles_n)) return;
    const int4 tile = pdl_coherent(ws.tiles)[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int tile_n = static_cast<int>(blockIdx.x);

    const std::size_t row = static_cast<std::size_t>(e) * R + tile_n * 16 + g;
    const std::uint16_t* xrows[kChunks];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int r = ch * 8 + g;
        xrows[ch] =
            (r < n) ? (x_f16 + static_cast<std::size_t>(pdl_coherent(ws.pair_token)[pb + r]) * K)
                    : nullptr;
    }
    const std::uint64_t wpol  = l2::policy<l2::Evict::first>();
    const std::uint8_t* wrow  = w13 + row * CB;
    const std::uint8_t* wsrow = w13_scale + row * SB;

    G8WFrag nxt;
    g8_load_w<K>(nxt, wrow, wsrow, 4 * warp + t, wpol);
    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.f;
#pragma unroll 1
    for (int it = 0; it < kIters; ++it) {
        const int c      = 4 * (warp + it * kWarps) + t;
        const G8WFrag cw = nxt;
        if (it + 1 < kIters) {
            g8_load_w<K>(nxt, wrow, wsrow, 4 * (warp + (it + 1) * kWarps) + t, wpol);
        }
        {
            std::uint32_t xv0[8];
            g8_load_x_u16_half<0>(xrows[0], c, xv0);
            std::uint32_t a[8], b[8];
            g8_decode_nvfp4_f16_half<0>(cw.q0, cw.s0, a);
            g8_decode_nvfp4_f16_half<0>(cw.q1, cw.s1, b);
#pragma unroll
            for (int ch = 0; ch < kChunks; ++ch) {
                if (ch == 0 || ch * 8 < n) {
                    std::uint32_t xv[8];
                    if (ch == 0) {
#pragma unroll
                        for (int u = 0; u < 8; ++u) xv[u] = xv0[u];
                    } else {
                        g8_load_x_u16_half<0>(xrows[ch], c, xv);
                    }
                    std::uint32_t d16[2] = {0u, 0u};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        g8_mma_f16(d16, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i],
                                   xv[2 * i + 1]);
                    }
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d16[0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d16[1]));
                    d[ch][0] += f0.x;
                    d[ch][1] += f0.y;
                    d[ch][2] += f1.x;
                    d[ch][3] += f1.y;
                }
            }
        }
        {
            std::uint32_t xv0[8];
            g8_load_x_u16_half<1>(xrows[0], c, xv0);
            std::uint32_t a[8], b[8];
            g8_decode_nvfp4_f16_half<1>(cw.q0, cw.s0, a);
            g8_decode_nvfp4_f16_half<1>(cw.q1, cw.s1, b);
#pragma unroll
            for (int ch = 0; ch < kChunks; ++ch) {
                if (ch == 0 || ch * 8 < n) {
                    std::uint32_t xv[8];
                    if (ch == 0) {
#pragma unroll
                        for (int u = 0; u < 8; ++u) xv[u] = xv0[u];
                    } else {
                        g8_load_x_u16_half<1>(xrows[ch], c, xv);
                    }
                    std::uint32_t d16[2] = {0u, 0u};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        g8_mma_f16(d16, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i],
                                   xv[2 * i + 1]);
                    }
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d16[0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d16[1]));
                    d[ch][0] += f0.x;
                    d[ch][1] += f0.y;
                    d[ch][2] += f1.x;
                    d[ch][3] += f1.y;
                }
            }
        }
    }

    const float factor = ((g & 1) ? up_factor[e] : gate_factor[e]) * 256.0f;
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0 && ch * 8 >= n) break;
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[ch][v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ww = 0; ww < kWarps; ++ww)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
            const int n0   = ch * 8 + 2 * t;
            const int n1   = n0 + 1;
            const float s0 = factor * ((n0 < n) ? __ldg(x_scale + pdl_coherent(ws.pair_token)[pb + n0]) : 0.f);
            const float s1 = factor * ((n1 < n) ? __ldg(x_scale + pdl_coherent(ws.pair_token)[pb + n1]) : 0.f);
            s[0] *= s0;
            s[2] *= s0;
            s[1] *= s1;
            s[3] *= s1;
            const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
            const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
            const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
            const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
            if ((g & 1) == 0) {
                const int p0 = tile_n * 8 + (g >> 1);
                const int p1 = p0 + 4;
                if (n0 < n) {
                    ws.act[static_cast<std::size_t>(pb + n0) * kInter + p0] =
                        __float2bfloat16_rn((s[0] / (1.f + __expf(-s[0]))) * u0);
                    ws.act[static_cast<std::size_t>(pb + n0) * kInter + p1] =
                        __float2bfloat16_rn((s[2] / (1.f + __expf(-s[2]))) * u2);
                }
                if (n1 < n) {
                    ws.act[static_cast<std::size_t>(pb + n1) * kInter + p0] =
                        __float2bfloat16_rn((s[1] / (1.f + __expf(-s[1]))) * u1);
                    ws.act[static_cast<std::size_t>(pb + n1) * kInter + p1] =
                        __float2bfloat16_rn((s[3] / (1.f + __expf(-s[3]))) * u3);
                }
            }
        }
    }
}

template <int kChunks>
__global__ void __launch_bounds__(128, kChunks <= 2 ? 8 : 6)
moe_grouped_down_f16acc_kernel(const float* __restrict__ act_scales,
                               const std::uint8_t* __restrict__ w2,
                               const std::uint8_t* __restrict__ w2_scale,
                               const float* __restrict__ w2_factor, MoePrefillWorkspace ws) {
    constexpr int K      = kInter;   // 512
    constexpr int R      = kHidden;  // 2048
    constexpr int CB     = K / 2;    // 256
    constexpr int SB     = K / 16;   // 32
    constexpr int kKW    = 2;
    constexpr int kIters = (K / 128) / kKW;  // 2
    __shared__ float red[2][kKW][32][4];

    pdl_wait();
    pdl_trigger();
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *pdl_coherent(ws.tiles_n)) return;
    const int4 tile = pdl_coherent(ws.tiles)[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int rg     = warp >> 1;  // 0 or 1 (16 rows each -> 32 rows/CTA)
    const int kw     = warp & 1;   // 0 or 1 (2 K-warps x 2 iters = 512 K)
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int r0_out = static_cast<int>(blockIdx.x) * 32 + rg * 16 + g;
    const int r1_out = r0_out + 8;

    const std::size_t row = static_cast<std::size_t>(e) * R + r0_out;
    const std::uint16_t* act_u16 = reinterpret_cast<const std::uint16_t*>(pdl_coherent(ws.act));
    const std::uint16_t* xrows[kChunks];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int r = ch * 8 + g;
        xrows[ch] = (r < n) ? (act_u16 + static_cast<std::size_t>(pb + r) * K) : nullptr;
    }
    const std::uint64_t wpol  = l2::policy<l2::Evict::first>();
    const std::uint8_t* wrow  = w2 + row * CB;
    const std::uint8_t* wsrow = w2_scale + row * SB;

    G8WFrag nxt;
    g8_load_w<K>(nxt, wrow, wsrow, 4 * kw + t, wpol);
    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.f;
#pragma unroll 1
    for (int it = 0; it < kIters; ++it) {
        const int c      = 4 * (kw + it * kKW) + t;
        const G8WFrag cw = nxt;
        if (it + 1 < kIters) {
            g8_load_w<K>(nxt, wrow, wsrow, 4 * (kw + (it + 1) * kKW) + t, wpol);
        }
        {
            std::uint32_t a[8], b[8];
            g8_decode_nvfp4_f16_half<0>(cw.q0, cw.s0, a);
            g8_decode_nvfp4_f16_half<0>(cw.q1, cw.s1, b);
#pragma unroll
            for (int ch = 0; ch < kChunks; ++ch) {
                if (ch == 0 || ch * 8 < n) {
                    std::uint32_t xv[8];
                    g8_load_x_u16_half<0>(xrows[ch], c, xv);
                    std::uint32_t d16[2] = {0u, 0u};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        g8_mma_f16(d16, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i],
                                   xv[2 * i + 1]);
                    }
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d16[0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d16[1]));
                    d[ch][0] += f0.x;
                    d[ch][1] += f0.y;
                    d[ch][2] += f1.x;
                    d[ch][3] += f1.y;
                }
            }
        }
        {
            std::uint32_t a[8], b[8];
            g8_decode_nvfp4_f16_half<1>(cw.q0, cw.s0, a);
            g8_decode_nvfp4_f16_half<1>(cw.q1, cw.s1, b);
#pragma unroll
            for (int ch = 0; ch < kChunks; ++ch) {
                if (ch == 0 || ch * 8 < n) {
                    std::uint32_t xv[8];
                    g8_load_x_u16_half<1>(xrows[ch], c, xv);
                    std::uint32_t d16[2] = {0u, 0u};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        g8_mma_f16(d16, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i],
                                   xv[2 * i + 1]);
                    }
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d16[0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d16[1]));
                    d[ch][0] += f0.x;
                    d[ch][1] += f0.y;
                    d[ch][2] += f1.x;
                    d[ch][3] += f1.y;
                }
            }
        }
    }

    const float wf = w2_factor[e] * 256.0f;
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0 && ch * 8 >= n) break;
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[rg][kw][lane][v] = d[ch][v];
        __syncthreads();
        if (kw == 0) {
            const int n0   = ch * 8 + 2 * t;
            const int n1   = n0 + 1;
            const float f0 = wf * ((n0 < n) ? __ldg(act_scales + pb + n0) : 0.f);
            const float f1 = wf * ((n1 < n) ? __ldg(act_scales + pb + n1) : 0.f);
            const float s0 = (red[rg][0][lane][0] + red[rg][1][lane][0]) * f0;
            const float s1 = (red[rg][0][lane][1] + red[rg][1][lane][1]) * f1;
            const float s2 = (red[rg][0][lane][2] + red[rg][1][lane][2]) * f0;
            const float s3 = (red[rg][0][lane][3] + red[rg][1][lane][3]) * f1;
            if (n0 < n) {
                const int dst = pdl_coherent(ws.pair_dst)[pb + n0];
                ws.down[static_cast<std::size_t>(dst) * kHidden + r0_out] = __float2bfloat16_rn(s0);
                ws.down[static_cast<std::size_t>(dst) * kHidden + r1_out] = __float2bfloat16_rn(s2);
            }
            if (n1 < n) {
                const int dst = pdl_coherent(ws.pair_dst)[pb + n1];
                ws.down[static_cast<std::size_t>(dst) * kHidden + r0_out] = __float2bfloat16_rn(s1);
                ws.down[static_cast<std::size_t>(dst) * kHidden + r1_out] = __float2bfloat16_rn(s3);
            }
        }
    }
}

// ----------------------------------------------------------------- 2-term residual NVFP4 (W4A8-eq)
// Blackwell sm_120a block-scaled m16n8k64 NVFP4 grouped GEMM using 2-term residual activation
// decomposition: x ~= A_hi + A_lo, where A_hi = nvfp4(x) and A_lo = nvfp4(x - dequant(A_hi)).
// Sharing each row's FP32 scale_2 lets both terms accumulate directly into the same FP32 registers
// with weights fetched once and zero software weight dequantization (838 TFLOPS effective peak,
// ~0.9% activation RMS error — ~2.5x tighter than single E4M3 and ~11x tighter than 1-term E2M1).

__device__ __forceinline__ std::uint8_t cvt_e2m1_pair(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    std::uint32_t packed;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
        "cvt.u32.u8 %0, b;\n"
        "}"
        : "=r"(packed)
        : "f"(lo), "f"(hi));
    return static_cast<std::uint8_t>(packed & 0xffu);
#else
    (void)lo;
    (void)hi;
    return 0u;
#endif
}

__device__ __forceinline__ float ue4m3_to_float(std::uint8_t u) {
    __nv_fp8_e4m3 f;
    f.__x = u;
    return static_cast<float>(f);
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src, int src_bytes = 8) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ int swz64(int row, int seg16) {
    return row * 64 + ((seg16 ^ (row & 3)) << 4);
}

__device__ __forceinline__ void quant_block16_2term(
    const float (&v)[16], float bmax, float s2,
    std::uint8_t* dst_c_hi, std::uint8_t* dst_c_lo,
    std::uint8_t* dst_s_hi, std::uint8_t* dst_s_lo) {
    const float raw_hi     = (s2 > 0.0f) ? (bmax / (6.0f * s2)) : 0.0f;
    const std::uint8_t sh  = __nv_cvt_float_to_fp8(raw_hi, __NV_SATFINITE, __NV_E4M3);
    *dst_s_hi              = sh;
    const float eff_hi     = ue4m3_to_float(sh) * s2;
    const float inv_hi     = eff_hi > 0.0f ? (1.0f / eff_hi) : 0.0f;

    std::uint8_t bhi[8];
    float rem[16];
    float rmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint8_t pb = cvt_e2m1_pair(v[2 * i] * inv_hi, v[2 * i + 1] * inv_hi);
        bhi[i]                = pb;
        const std::uint32_t d = bf16x2_from_e2m1x2(pb);
        const float r0        = fmaf(-bf_lo(d), eff_hi, v[2 * i]);
        const float r1        = fmaf(-bf_hi(d), eff_hi, v[2 * i + 1]);
        rem[2 * i]            = r0;
        rem[2 * i + 1]        = r1;
        rmax                  = fmaxf(rmax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    uint2 out_hi;
    std::memcpy(&out_hi, bhi, 8);
    *reinterpret_cast<uint2*>(dst_c_hi) = out_hi;

    const float raw_lo     = (s2 > 0.0f) ? (rmax / (6.0f * s2)) : 0.0f;
    const std::uint8_t sl  = __nv_cvt_float_to_fp8(raw_lo, __NV_SATFINITE, __NV_E4M3);
    *dst_s_lo              = sl;
    const float eff_lo     = ue4m3_to_float(sl) * s2;
    const float inv_lo     = eff_lo > 0.0f ? (1.0f / eff_lo) : 0.0f;

    std::uint8_t blo[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        blo[i] = cvt_e2m1_pair(rem[2 * i] * inv_lo, rem[2 * i + 1] * inv_lo);
    }
    uint2 out_lo;
    std::memcpy(&out_lo, blo, 8);
    *reinterpret_cast<uint2*>(dst_c_lo) = out_lo;
}

__global__ __launch_bounds__(128) void quantize_act_nvfp4_2term_k2048_kernel(
    const __nv_bfloat16* __restrict__ src, std::uint8_t* __restrict__ c_hi,
    std::uint8_t* __restrict__ c_lo, std::uint8_t* __restrict__ s_hi,
    std::uint8_t* __restrict__ s_lo, float* __restrict__ scale2) {
    __shared__ float wmax[4];
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const auto* in = reinterpret_cast<const uint4*>(
        src + static_cast<std::size_t>(row) * kHidden + tid * 16);
    const uint4 q0 = in[0];
    const uint4 q1 = in[1];
    const std::uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float v[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2 * i]     = bf_lo(words[i]);
        v[2 * i + 1] = bf_hi(words[i]);
        bmax         = fmaxf(bmax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
    }
    float wm = bmax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    if (lane == 0) wmax[warp] = wm;
    __syncthreads();
    const float rmax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    const float s2   = rmax > 0.0f ? (rmax / (6.0f * 448.0f)) : 0.0f;
    if (tid == 0) scale2[row] = s2;

    const std::size_t coff = static_cast<std::size_t>(row) * (kHidden / 2) + tid * 8;
    const std::size_t soff = static_cast<std::size_t>(row) * (kHidden / 16) + tid;
    quant_block16_2term(v, bmax, s2, c_hi + coff, c_lo + coff, s_hi + soff, s_lo + soff);
}

__global__ __launch_bounds__(256) void quantize_act_nvfp4_2term_k512_kernel(
    const __nv_bfloat16* __restrict__ src, int rows, std::uint8_t* __restrict__ c_hi,
    std::uint8_t* __restrict__ c_lo, std::uint8_t* __restrict__ s_hi,
    std::uint8_t* __restrict__ s_lo, float* __restrict__ scale2) {
    const int row  = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= rows) return;
    const auto* in = reinterpret_cast<const uint4*>(
        src + static_cast<std::size_t>(row) * kInter + lane * 16);
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint4 q0 = l2::ld_stream<l2::Evict::first>(in, pol_first);
    const uint4 q1 = l2::ld_stream<l2::Evict::first>(in + 1, pol_first);
    __syncwarp();
    if ((lane & 3) == 0) l2::discard_line(in);
    const std::uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float v[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2 * i]     = bf_lo(words[i]);
        v[2 * i + 1] = bf_hi(words[i]);
        bmax         = fmaxf(bmax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
    }
    float rmax = bmax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    const float s2 = rmax > 0.0f ? (rmax / (6.0f * 448.0f)) : 0.0f;
    if (lane == 0) scale2[row] = s2;

    const std::size_t coff = static_cast<std::size_t>(row) * (kInter / 2) + lane * 8;
    const std::size_t soff = static_cast<std::size_t>(row) * (kInter / 16) + lane;
    quant_block16_2term(v, bmax, s2, c_hi + coff, c_lo + coff, s_hi + soff, s_lo + soff);
}

struct Fp4Gemm2Args {
    const std::uint8_t* w_codes  = nullptr;
    const std::uint8_t* w_scales = nullptr;
    const float* factors0        = nullptr;
    const float* factors1        = nullptr;
    const std::uint8_t* a_hi     = nullptr;
    const std::uint8_t* a_lo     = nullptr;
    const std::uint8_t* s_hi     = nullptr;
    const std::uint8_t* s_lo     = nullptr;
    const float* a_s2            = nullptr;
    MoePrefillWorkspace w;
    std::uint16_t* out           = nullptr;
};

// 64-row tiles for T > 256 halve tail padding across 256 experts, keep SMEM at 36,864 B
// (2 CTAs/SM without opt-in dynamic SMEM), and hold all accumulators in registers (zero spills).
constexpr int kFp4TM = 64, kFp4TN = 128, kFp4BK = 128, kFp4Stages = 2;
constexpr int kFp4ABytes   = kFp4TM * (kFp4BK / 2);   // 4096 B (per term)
constexpr int kFp4WBytes   = kFp4TN * (kFp4BK / 2);   // 8192 B
constexpr int kFp4ScABytes = kFp4TM * (kFp4BK / 16);  // 512 B (per term)
constexpr int kFp4ScWBytes = kFp4TN * (kFp4BK / 16);  // 1024 B
constexpr int kFp4Smem =
    kFp4Stages * (2 * kFp4ABytes + kFp4WBytes + 2 * kFp4ScABytes + kFp4ScWBytes);  // 36864 B (2 CTAs/SM)

template <Mode MODE, int K>
__global__ void __launch_bounds__(256, 2) wgemm_nvfp4_2term_kernel(const Fp4Gemm2Args g) {
    constexpr int KS        = K / kFp4BK;  // 16 (Up) or 4 (Down)
    constexpr int NE        = MODE == Mode::Up ? 2 * kInter : kHidden;
    constexpr int CODE_ROW  = K / 2;
    constexpr int SCALE_ROW = K / 16;
    constexpr int NTILES_N  = NE / kFp4TN;

    const int tile_idx = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) % NTILES_N) * kFp4TN;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* ahi_smem  = smem;
    unsigned char* alo_smem  = ahi_smem + kFp4Stages * kFp4ABytes;
    unsigned char* w_smem    = alo_smem + kFp4Stages * kFp4ABytes;
    unsigned char* schi_smem = w_smem + kFp4Stages * kFp4WBytes;
    unsigned char* sclo_smem = schi_smem + kFp4Stages * kFp4ScABytes;
    unsigned char* scw_smem  = sclo_smem + kFp4Stages * kFp4ScABytes;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg   = lane >> 2;
    const int mc   = lane & 3;
    // 8 warps = 2 M-warps (32 rows = 2 m-tiles of 16) x 4 N-warps (32 cols = 4 n-tiles of 8).
    const int wm = warp >> 2;
    const int wn = warp & 3;

    const std::uint8_t* w_code_tile =
        g.w_codes + (static_cast<std::int64_t>(e) * NE + n0) * CODE_ROW;
    const std::uint8_t* w_scale_tile =
        g.w_scales + (static_cast<std::int64_t>(e) * NE + n0) * SCALE_ROW;

    // 64 A rows x 4 segments (16B) = 256 threads (1 row/seg per thread for hi and lo).
    // 128 W rows x 4 segments (16B) = 512 (2 rows per thread).
    const int ar    = tid >> 2;    // 0..63
    const int ac    = tid & 3;     // 0..3
    const int wr1   = ar + 64;     // 64..127
    const int src_a = (ar < n) ? (MODE == Mode::Up ? g.w.pair_token[pb + ar] : (pb + ar)) : 0;
    // Scales: tid 0..63 -> s_hi, tid 64..127 -> s_lo, tid 128..255 -> s_w.
    const int sc_a_r   = tid & 63;
    const int sc_a_src = (tid < 128 && sc_a_r < n)
        ? (MODE == Mode::Up ? g.w.pair_token[pb + sc_a_r] : (pb + sc_a_r))
        : 0;
    const int sc_w_r = tid - 128;
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();

    auto stage_tile = [&](int stage, int ks) {
        unsigned char* ahis  = ahi_smem + stage * kFp4ABytes;
        unsigned char* alos  = alo_smem + stage * kFp4ABytes;
        unsigned char* ws_p  = w_smem + stage * kFp4WBytes;
        unsigned char* schis = schi_smem + stage * kFp4ScABytes;
        unsigned char* sclos = sclo_smem + stage * kFp4ScABytes;
        unsigned char* scws  = scw_smem + stage * kFp4ScWBytes;
        const int koff       = ks * (kFp4BK / 2) + ac * 16;
        const int ab         = ar < n ? 16 : 0;
        const std::size_t ao = static_cast<std::size_t>(src_a) * CODE_ROW + koff;
        cp_async16(ahis + swz64(ar, ac), g.a_hi + ao, ab);
        cp_async16(alos + swz64(ar, ac), g.a_lo + ao, ab);
        l2::cp_async16<l2::Evict::first>(
            ws_p + swz64(ar, ac),
            w_code_tile + static_cast<std::size_t>(ar) * CODE_ROW + koff, pol_first);
        l2::cp_async16<l2::Evict::first>(
            ws_p + swz64(wr1, ac),
            w_code_tile + static_cast<std::size_t>(wr1) * CODE_ROW + koff, pol_first);
        if (tid < 64) {
            cp_async8(schis + sc_a_r * 8,
                      g.s_hi + static_cast<std::size_t>(sc_a_src) * SCALE_ROW + ks * 8,
                      sc_a_r < n ? 8 : 0);
        } else if (tid < 128) {
            cp_async8(sclos + sc_a_r * 8,
                      g.s_lo + static_cast<std::size_t>(sc_a_src) * SCALE_ROW + ks * 8,
                      sc_a_r < n ? 8 : 0);
        } else {
            cp_async8(scws + sc_w_r * 8,
                      w_scale_tile + static_cast<std::size_t>(sc_w_r) * SCALE_ROW + ks * 8, 8);
        }
        cp_commit();
    };

    stage_tile(0, 0);
    if constexpr (KS > 1) stage_tile(1, 1);

    float acc[2][4][4]  = {};
    const int wm_base   = wm * 32;
    const int wn_base   = wn * 32;
    const bool m_valid  = wm_base < n;
    const bool m1_valid = (wm_base + 16) < n;

#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < KS) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();

        if (m_valid) {
            const unsigned char* ahis  = ahi_smem + stage * kFp4ABytes;
            const unsigned char* alos  = alo_smem + stage * kFp4ABytes;
            const unsigned char* ws_p  = w_smem + stage * kFp4WBytes;
            const unsigned char* schis = schi_smem + stage * kFp4ScABytes;
            const unsigned char* sclos = sclo_smem + stage * kFp4ScABytes;
            const unsigned char* scws  = scw_smem + stage * kFp4ScWBytes;
            if (m1_valid) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    unsigned ahi[2][4], alo[2][4], sfhi[2], sflo[2];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int r   = wm_base + mt * 16 + (lane & 15);
                        const int seg = kk * 2 + (lane >> 4);
                        ldmatrix_x4(ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3],
                                    smem_addr(ahis + swz64(r, seg)));
                        ldmatrix_x4(alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3],
                                    smem_addr(alos + swz64(r, seg)));
                        const int sr = (wm_base + mt * 16 + mg + (mc & 1) * 8) * 8 + kk * 4;
                        sfhi[mt] = *reinterpret_cast<const unsigned*>(schis + sr);
                        sflo[mt] = *reinterpret_cast<const unsigned*>(sclos + sr);
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br   = wn_base + nt * 8 + (lane & 7);
                        const int bseg = kk * 2 + ((lane >> 3) & 1);
                        unsigned b0, b1;
                        ldmatrix_x2(b0, b1, smem_addr(ws_p + swz64(br, bseg)));
                        const unsigned sfb = *reinterpret_cast<const unsigned*>(
                            scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            mma_nvfp4_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2],
                                           acc[mt][nt][3], ahi[mt][0], ahi[mt][1], ahi[mt][2],
                                           ahi[mt][3], b0, b1, sfhi[mt], sfb);
                            mma_nvfp4_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2],
                                           acc[mt][nt][3], alo[mt][0], alo[mt][1], alo[mt][2],
                                           alo[mt][3], b0, b1, sflo[mt], sfb);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    unsigned ahi0[4], alo0[4];
                    const int r   = wm_base + (lane & 15);
                    const int seg = kk * 2 + (lane >> 4);
                    ldmatrix_x4(ahi0[0], ahi0[1], ahi0[2], ahi0[3],
                                smem_addr(ahis + swz64(r, seg)));
                    ldmatrix_x4(alo0[0], alo0[1], alo0[2], alo0[3],
                                smem_addr(alos + swz64(r, seg)));
                    const int sr       = (wm_base + mg + (mc & 1) * 8) * 8 + kk * 4;
                    const unsigned sfh = *reinterpret_cast<const unsigned*>(schis + sr);
                    const unsigned sfl = *reinterpret_cast<const unsigned*>(sclos + sr);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br   = wn_base + nt * 8 + (lane & 7);
                        const int bseg = kk * 2 + ((lane >> 3) & 1);
                        unsigned b0, b1;
                        ldmatrix_x2(b0, b1, smem_addr(ws_p + swz64(br, bseg)));
                        const unsigned sfb = *reinterpret_cast<const unsigned*>(
                            scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
                        mma_nvfp4_e4m3(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                       ahi0[0], ahi0[1], ahi0[2], ahi0[3], b0, b1, sfh, sfb);
                        mma_nvfp4_e4m3(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                       alo0[0], alo0[1], alo0[2], alo0[3], b0, b1, sfl, sfb);
                    }
                }
            }
        }

        __syncthreads();
        if (ks + kFp4Stages < KS) { stage_tile(stage, ks + kFp4Stages); }
    }

    // Stage bf16 outputs through dead input SMEM so Up (64 cols -> 8 uint4/row) and Down
    // (128 cols -> 16 uint4/row) emit coalesced 16-byte cacheline stores instead of 2B/4B stores.
    constexpr int kOutCols = (MODE == Mode::Up) ? (kFp4TN / 2) : kFp4TN;  // 64 or 128 bf16/row
    static_assert(kFp4TM * kOutCols * sizeof(std::uint16_t) <= kFp4Smem, "epilogue fits in SMEM");
    auto* out_smem = reinterpret_cast<std::uint16_t*>(smem);

    if (m_valid) {
        const float f0 = __ldg(g.factors0 + e);
        const float f1 = MODE == Mode::Up ? __ldg(g.factors1 + e) : f0;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = wm_base + mt * 16 + mg + half * 8;
                if (row >= n) continue;
                const int a_idx = (MODE == Mode::Up) ? g.w.pair_token[pb + row] : (pb + row);
                const float s2  = __ldg(g.a_s2 + a_idx);
                const float sc0 = f0 * s2;
                const float sc1 = f1 * s2;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int cl   = wn_base + nt * 8 + mc * 2;
                    const float c0 = acc[mt][nt][2 * half] * sc0;
                    const float c1 = acc[mt][nt][2 * half + 1] * sc1;
                    if constexpr (MODE == Mode::Up) {
                        const float v = (c0 / (1.f + expf(-c0))) * c1;
                        out_smem[row * kOutCols + (cl >> 1)] = f2bf_bits(v);
                    } else {
                        *reinterpret_cast<std::uint32_t*>(out_smem + row * kOutCols + cl) =
                            pack_bf16x2(c0, c1);
                    }
                }
            }
        }
    }
    __syncthreads();
    constexpr int kVecsPerRow = kOutCols / 8;  // 8 (Up) or 16 (Down) uint4 vectors per row
    constexpr int kTotalVecs  = kFp4TM * kVecsPerRow;
#pragma unroll
    for (int idx = tid; idx < kTotalVecs; idx += 256) {
        const int row = idx / kVecsPerRow;
        if (row >= n) continue;
        const int vec = idx - row * kVecsPerRow;
        const uint4 v = reinterpret_cast<const uint4*>(out_smem + row * kOutCols)[vec];
        if constexpr (MODE == Mode::Up) {
            *reinterpret_cast<uint4*>(
                g.out + static_cast<std::size_t>(pb + row) * kInter + (n0 >> 1) + vec * 8) = v;
        } else {
            const int dst_dn = g.w.pair_dst[pb + row];
            *reinterpret_cast<uint4*>(
                g.out + static_cast<std::size_t>(dst_dn) * kHidden + n0 + vec * 8) = v;
        }
    }
}

std::size_t fp4_act_scratch_bytes(std::int32_t max_tokens) {
    const std::size_t t_b =
        2 * align_up<256>(static_cast<std::size_t>(max_tokens) * (kHidden / 2)) +
        2 * align_up<256>(static_cast<std::size_t>(max_tokens) * (kHidden / 16)) +
        align_up<256>(static_cast<std::size_t>(max_tokens) * sizeof(float));
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t p_b =
        2 * align_up<256>(pairs * (kInter / 2)) +
        2 * align_up<256>(pairs * (kInter / 16)) +
        align_up<256>(pairs * sizeof(float));
    const std::size_t sm86_f16_b =
        align_up<256>(static_cast<std::size_t>(max_tokens) * kHidden * sizeof(std::uint16_t)) +
        align_up<256>(static_cast<std::size_t>(max_tokens) * sizeof(float)) +
        align_up<256>(pairs * (kInter / 32) * sizeof(float));
    const std::size_t sm86_w4a8_b =
        align_up<256>(static_cast<std::size_t>(max_tokens) * kHidden * sizeof(std::int8_t)) +
        align_up<256>(static_cast<std::size_t>(kHidden / 64) * max_tokens * sizeof(float)) +
        align_up<256>(pairs * (kInter / 64) * sizeof(float));
    return std::max({t_b, p_b, sm86_f16_b, sm86_w4a8_b});
}

__device__ __forceinline__ float4 combine_block_sum4(float4 v, float4* scratch) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v.x += __shfl_xor_sync(0xffffffffu, v.x, off);
        v.y += __shfl_xor_sync(0xffffffffu, v.y, off);
        v.z += __shfl_xor_sync(0xffffffffu, v.z, off);
        v.w += __shfl_xor_sync(0xffffffffu, v.w, off);
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
    constexpr int kCombWarps = (kHidden / 8) / 32;
#pragma unroll
    for (int w = 0; w < kCombWarps; ++w) {
        const float4 s = scratch[w];
        total.x += s.x;
        total.y += s.y;
        total.z += s.z;
        total.w += s.w;
    }
    __syncthreads();
    return total;
}

// Combine: sum_{k=0..7} wts[t,k] * down[t,k] + y_shared[t] -> 4-stream GR write into X.
// When FuseNorm is true, immediately emits next layer's grouped RMSNorm (Xn) and 4-row inject
// projection (inj_out) straight from the live X registers, bit-identical to gr_norm_kernel<true>.
template <bool FuseNorm, bool PARTIAL_BF16 = false>
__global__ void __launch_bounds__(kHidden / 8)
prefill_combine_gr_kernel(const uint4* __restrict__ down, const float* __restrict__ wts,
                          const float* __restrict__ y_shared, const float* __restrict__ inj,
                          void* __restrict__ X_raw, MoeNextGrNorm next, float* __restrict__ X_peer, int split_t, int split_rank,
                          const float* __restrict__ y_accum = nullptr) {
    constexpr int kStreams   = dims::kStreams;
    constexpr int kWidth     = kHidden * kStreams;
    constexpr int kCombWarps = (kHidden / 8) / 32;
    __shared__ float4 scratch[kCombWarps];

    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255, owns channels 8*tid..8*tid+7
    const int d0  = tid * 8;
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint4* dbase = down + static_cast<std::size_t>(t) * kTopK * (kHidden / 8) + tid;
    uint4 d_nxt = l2::ld_stream<l2::Evict::first>(dbase, pol_first);
    float w_nxt = wts[static_cast<std::size_t>(t) * kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const uint4 d  = d_nxt;
        const float wk = w_nxt;
        if (k + 1 < kTopK) {
            d_nxt = l2::ld_stream<l2::Evict::first>(dbase + (k + 1) * (kHidden / 8), pol_first);
            w_nxt = wts[static_cast<std::size_t>(t) * kTopK + k + 1];
        }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 860
        __syncwarp();
        if ((tid & 7) == 0) l2::discard_line(dbase + k * (kHidden / 8));
#endif
        acc[0] = fmaf(bf_lo(d.x), wk, acc[0]);
        acc[1] = fmaf(bf_hi(d.x), wk, acc[1]);
        acc[2] = fmaf(bf_lo(d.y), wk, acc[2]);
        acc[3] = fmaf(bf_hi(d.y), wk, acc[3]);
        acc[4] = fmaf(bf_lo(d.z), wk, acc[4]);
        acc[5] = fmaf(bf_hi(d.z), wk, acc[5]);
        acc[6] = fmaf(bf_lo(d.w), wk, acc[6]);
        acc[7] = fmaf(bf_hi(d.w), wk, acc[7]);
    }
    if (y_shared != nullptr) {
        const float* yp = y_shared + static_cast<std::size_t>(t) * kHidden + d0;
        const float4 y0 = *reinterpret_cast<const float4*>(yp);
        const float4 y1 = *reinterpret_cast<const float4*>(yp + 4);
        acc[0] += y0.x; acc[1] += y0.y; acc[2] += y0.z; acc[3] += y0.w;
        acc[4] += y1.x; acc[5] += y1.y; acc[6] += y1.z; acc[7] += y1.w;
    }
    if (y_accum != nullptr) {
        const float* ya = y_accum + static_cast<std::size_t>(t) * kHidden + d0;
        const float4 a0 = *reinterpret_cast<const float4*>(ya);
        const float4 a1 = *reinterpret_cast<const float4*>(ya + 4);
        acc[0] += a0.x; acc[1] += a0.y; acc[2] += a0.z; acc[3] += a0.w;
        acc[4] += a1.x; acc[5] += a1.y; acc[6] += a1.z; acc[7] += a1.w;
    }
    if constexpr (PARTIAL_BF16) {
        __nv_bfloat16* dp;
        if (X_peer != nullptr) {
            const bool to_peer = (split_rank == 0) ? (t >= split_t) : (t < split_t);
            const int dst_t    = to_peer ? (split_rank == 0 ? (t - split_t) : (t + split_t)) : t;
            auto* dst_base     = to_peer ? reinterpret_cast<__nv_bfloat16*>(X_peer)
                                         : static_cast<__nv_bfloat16*>(X_raw);
            dp = dst_base + static_cast<std::size_t>(dst_t) * kHidden + d0;
        } else {
            dp = static_cast<__nv_bfloat16*>(X_raw) + static_cast<std::size_t>(t) * kHidden + d0;
        }
        *reinterpret_cast<uint4*>(dp) = make_uint4(
            pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
            pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
        return;
    }
    float* X = static_cast<float*>(X_raw);
    if (inj == nullptr) {
        float* dp;
        if (X_peer != nullptr) {
            const bool to_peer = (split_rank == 0) ? (t >= split_t) : (t < split_t);
            const int dst_t    = to_peer ? (split_rank == 0 ? (t - split_t) : (t + split_t)) : t;
            dp = (to_peer ? X_peer : X) + static_cast<std::size_t>(dst_t) * kHidden + d0;
        } else {
            dp = X + static_cast<std::size_t>(t) * kHidden + d0;
        }
        *reinterpret_cast<float4*>(dp)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(dp + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        return;
    }
    // Load current layer's inject scale before any potential alias write to next.inj_out.
    const float4 g    = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    const float gs[4] = {g.x, g.y, g.z, g.w};
    float* xt         = X + static_cast<std::size_t>(t) * kWidth + d0;

    float v[kStreams][8];
    float ss[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* dst      = xt + s * kHidden;
        const uint4 au  = l2::ld_stream<l2::Evict::first>(dst, pol_first);
        const uint4 bu  = l2::ld_stream<l2::Evict::first>(dst + 4, pol_first);
        const float4 a  = *reinterpret_cast<const float4*>(&au);
        const float4 b  = *reinterpret_cast<const float4*>(&bu);
        const float4 oa = make_float4(fmaf(gs[s], acc[0], a.x), fmaf(gs[s], acc[1], a.y),
                                      fmaf(gs[s], acc[2], a.z), fmaf(gs[s], acc[3], a.w));
        const float4 ob = make_float4(fmaf(gs[s], acc[4], b.x), fmaf(gs[s], acc[5], b.y),
                                      fmaf(gs[s], acc[6], b.z), fmaf(gs[s], acc[7], b.w));
        l2::st16<l2::Evict::first>(dst, *reinterpret_cast<const uint4*>(&oa), pol_first);
        l2::st16<l2::Evict::first>(dst + 4, *reinterpret_cast<const uint4*>(&ob), pol_first);
        if constexpr (FuseNorm) {
            v[s][0] = oa.x, v[s][1] = oa.y, v[s][2] = oa.z, v[s][3] = oa.w;
            v[s][4] = ob.x, v[s][5] = ob.y, v[s][6] = ob.z, v[s][7] = ob.w;
            float sq = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) sq = fmaf(v[s][i], v[s][i], sq);
            ss[s] = sq;
        }
    }

    if constexpr (FuseNorm) {
        const float4 sums        = combine_block_sum4(make_float4(ss[0], ss[1], ss[2], ss[3]), scratch);
        const float rs[kStreams] = {rsqrtf(sums.x / kHidden + dims::kRmsEps),
                                    rsqrtf(sums.y / kHidden + dims::kRmsEps),
                                    rsqrtf(sums.z / kHidden + dims::kRmsEps),
                                    rsqrtf(sums.w / kHidden + dims::kRmsEps)};

        __nv_bfloat16* xnt   = next.Xn + static_cast<std::size_t>(t) * kWidth + d0;
        float dot[kStreams]  = {0.f, 0.f, 0.f, 0.f};
        const bool emit_a8   = (next.a8_codes != nullptr && next.a8_scales != nullptr);
        const int lane       = tid & 31;
        const int warp       = tid >> 5;
        float amax           = 0.f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float* hp = next.hc_norm + s * kHidden + d0;
            const float4 ha = *reinterpret_cast<const float4*>(hp);
            const float4 hb = *reinterpret_cast<const float4*>(hp + 4);
            const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
            std::uint32_t packed[4];
            float rf[8];
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const __nv_bfloat16 lo = __float2bfloat16_rn(v[s][i] * rs[s] * h[i]);
                const __nv_bfloat16 hi = __float2bfloat16_rn(v[s][i + 1] * rs[s] * h[i + 1]);
                rf[i]                  = __bfloat162float(lo);
                rf[i + 1]              = __bfloat162float(hi);
                packed[i / 2] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                                (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
            }
            *reinterpret_cast<uint4*>(xnt + s * kHidden) =
                make_uint4(packed[0], packed[1], packed[2], packed[3]);
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const uint4 w = *reinterpret_cast<const uint4*>(
                    next.inject + static_cast<std::size_t>(r) * kWidth + s * kHidden + d0);
                const float wf[8] = {bf_lo(w.x), bf_hi(w.x), bf_lo(w.y), bf_hi(w.y),
                                     bf_lo(w.z), bf_hi(w.z), bf_lo(w.w), bf_hi(w.w)};
#pragma unroll
                for (int i = 0; i < 8; ++i) dot[r] = fmaf(wf[i], rf[i], dot[r]);
            }
            if (emit_a8) {
                h64_inplace<8>(rf, lane);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[s][i] = rf[i];
                    amax    = fmaxf(amax, fabsf(rf[i]));
                }
            }
        }
        const float4 total = combine_block_sum4(make_float4(dot[0], dot[1], dot[2], dot[3]), scratch);
        if (tid == 0) {
            auto sig2 = [](float z) { return 2.f / (1.f + expf(-z)); };
            *reinterpret_cast<float4*>(next.inj_out + static_cast<std::size_t>(t) * kStreams) =
                make_float4(sig2(total.x * 0.25f), sig2(total.y * 0.25f),
                            sig2(total.z * 0.25f), sig2(total.w * 0.25f));
        }
        if (emit_a8) {
            __shared__ float s_am[kCombWarps];
            __shared__ float s_inv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            if (lane == 0) s_am[warp] = amax;
            __syncthreads();
            if (tid == 0) {
                float m = 0.f;
#pragma unroll
                for (int w = 0; w < kCombWarps; ++w) m = fmaxf(m, s_am[w]);
                const float sc = (m > 0.f) ? (m / 127.0f) : 1.0f;
                next.a8_scales[t] = sc;
                s_inv = (m > 0.f) ? (127.0f / m) : 0.0f;
            }
            __syncthreads();
            const float inv = s_inv;
            auto enc4 = [inv](float a, float b, float c, float d) -> std::uint32_t {
                auto e = [inv](float x) -> std::uint32_t {
                    int q = __float2int_rn(x * inv);
                    q = q > 127 ? 127 : (q < -127 ? -127 : q);
                    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
                };
                return e(a) | (e(b) << 8) | (e(c) << 16) | (e(d) << 24);
            };
            std::uint8_t* a8b = next.a8_codes + static_cast<std::size_t>(t) * kWidth + d0;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const uint2 pk = make_uint2(
                    enc4(v[s][0], v[s][1], v[s][2], v[s][3]),
                    enc4(v[s][4], v[s][5], v[s][6], v[s][7]));
                *reinterpret_cast<uint2*>(a8b + s * kHidden) = pk;
            }
        }
    }
}

}  // namespace

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens) {
    if (max_tokens <= 0) return 0;
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens));
    std::size_t off = 0;
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // idx
    off = align_up<256>(off + sizeof(float) * pairs);                        // wts
    off = align_up<256>(off + sizeof(std::int32_t) * kExperts);              // counts
    off = align_up<256>(off + sizeof(std::int32_t));                         // tiles_n
    off = align_up<256>(off + sizeof(int4) * tiles);                         // tiles
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // pair_token
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // pair_dst
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kInter);       // act
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kHidden);      // down
    off = align_up<256>(off + fp4_act_scratch_bytes(max_tokens));          // fp4_buf
    return off;
}

MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens) {
    auto* p = static_cast<std::uint8_t*>(base);
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens));
    MoePrefillWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.wts = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * pairs);
    ws.counts = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * kExperts);
    ws.tiles_n = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t));
    ws.tiles = reinterpret_cast<int4*>(p + off);
    off = align_up<256>(off + sizeof(int4) * tiles);
    ws.pair_token = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.pair_dst = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.act = reinterpret_cast<__nv_bfloat16*>(p + off);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kInter);
    ws.down = reinterpret_cast<__nv_bfloat16*>(p + off);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kHidden);
    ws.fp4_buf = p + off;
    return ws;
}

void moe_prefill_experts(const __nv_bfloat16* x, const float* router_logits,
                         std::int32_t router_ld, std::int32_t T, const Nvfp4Experts& experts,
                         const MoePrefillWorkspace& ws, cudaStream_t stream) {
    if (T <= 0) return;
    const int tm        = moe_tile_rows(T);
    const int max_tiles = moe_max_tiles_for(T, tm);
    const bool use_sm86_f16acc =
        (T <= 256) && (tm <= 32) && (ws.fp4_buf != nullptr) && !current_device_supports_nvfp4_mma();
    static const bool use_w4a8_cfg = [] {
        const char* v = std::getenv("QWENGINE_MOE_W4A8");
        return v ? (std::atoi(v) != 0) : true;
    }();
    static const int w4a8_min_t_cfg = [] {
        const char* v = std::getenv("QWENGINE_MOE_W4A8_MIN_T");
        return v ? std::atoi(v) : 257;
    }();
    static const bool use_pertok_cfg = [] {
        const char* v = std::getenv("QWENGINE_MOE_W4A8_PERTOK");
        return v ? (std::atoi(v) != 0) : true;
    }();
    const bool use_sm86_w4a8_fused =
        use_w4a8_cfg && use_pertok_cfg && (T >= w4a8_min_t_cfg) && (tm >= 64) &&
        (ws.fp4_buf != nullptr) && !current_device_supports_nvfp4_mma();
    CUDA_CHECK(cudaMemsetAsync(ws.counts, 0, sizeof(std::int32_t) * kExperts, stream));
    if (use_sm86_f16acc) {
        const std::size_t xf_b =
            align_up<256>(static_cast<std::size_t>(T) * kHidden * sizeof(std::uint16_t));
        auto* x_f16   = reinterpret_cast<std::uint16_t*>(ws.fp4_buf);
        auto* x_scale = reinterpret_cast<float*>(ws.fp4_buf + xf_b);
        prefill_topk_and_quant_k2048_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
            x, router_logits, router_ld, ws.idx, ws.wts, ws.counts, x_f16, x_scale);
        CUDA_CHECK(cudaGetLastError());
    } else if (use_sm86_w4a8_fused) {
        const std::size_t xi_b =
            align_up<256>(static_cast<std::size_t>(T) * kHidden * sizeof(std::int8_t));
        auto* x_i8      = reinterpret_cast<std::int8_t*>(ws.fp4_buf);
        auto* x_scale_t = reinterpret_cast<float*>(ws.fp4_buf + xi_b);
        prefill_topk_and_quant_i8_tok_k2048_kernel<<<static_cast<unsigned>(T), 128, 0, stream>>>(
            x, router_logits, router_ld, ws.idx, ws.wts, ws.counts, x_i8, x_scale_t);
        CUDA_CHECK(cudaGetLastError());
    } else {
        prefill_topk_kernel<<<(T + 7) / 8, 256, 0, stream>>>(router_logits, router_ld, T, ws.idx,
                                                             ws.wts, ws.counts);
        CUDA_CHECK(cudaGetLastError());
    }
    if (T <= 256) {
        prefill_route_plan_kernel<true><<<1, 256, 0, stream>>>(ws.idx, T, tm, ws);
    } else {
        prefill_route_plan_kernel<false><<<1, 256, 0, stream>>>(ws.idx, T, tm, ws);
        CUDA_CHECK(cudaGetLastError());
        const int scatter_ctas = std::min(32, (T * kTopK + 255) / 256);
        CUDA_CHECK(pdl_launch(prefill_route_scatter_kernel, dim3(scatter_ctas), dim3(256), 0,
                              stream, ws.idx, T, ws));
    }
    CUDA_CHECK(cudaGetLastError());

    if (T <= 256 && tm <= 32) {
        if (use_sm86_f16acc) {
            const std::size_t xf_b =
                align_up<256>(static_cast<std::size_t>(T) * kHidden * sizeof(std::uint16_t));
            const std::size_t xs_b = align_up<256>(static_cast<std::size_t>(T) * sizeof(float));
            auto* x_f16      = reinterpret_cast<std::uint16_t*>(ws.fp4_buf);
            auto* x_scale    = reinterpret_cast<float*>(ws.fp4_buf + xf_b);
            auto* act_scales = reinterpret_cast<float*>(ws.fp4_buf + xf_b + xs_b);
            const int pairs = T * kTopK;
            if (tm == 8) {
                CUDA_CHECK(pdl_launch(moe_grouped_up_f16acc_kernel<1>,
                                      dim3(static_cast<unsigned>(2 * kInter / 16),
                                           static_cast<unsigned>(max_tiles)),
                                      dim3(128), 0, stream, x_f16, x_scale, experts.w13,
                                      experts.w13_scale, experts.w13_gate_factor,
                                      experts.w13_up_factor, ws));
                quant_bf16_to_f16_pow2_k512_inplace_kernel<<<static_cast<unsigned>((pairs + 3) / 4),
                                                             128, 0, stream>>>(
                    ws.act, pairs, act_scales);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(pdl_launch(moe_grouped_down_f16acc_kernel<1>,
                                      dim3(static_cast<unsigned>(kHidden / 32),
                                           static_cast<unsigned>(max_tiles)),
                                      dim3(128), 0, stream, act_scales, experts.w2,
                                      experts.w2_scale, experts.w2_factor, ws));
            } else if (tm == 16) {
                CUDA_CHECK(pdl_launch(moe_grouped_up_f16acc_kernel<2>,
                                      dim3(static_cast<unsigned>(2 * kInter / 16),
                                           static_cast<unsigned>(max_tiles)),
                                      dim3(128), 0, stream, x_f16, x_scale, experts.w13,
                                      experts.w13_scale, experts.w13_gate_factor,
                                      experts.w13_up_factor, ws));
                quant_bf16_to_f16_pow2_k512_inplace_kernel<<<static_cast<unsigned>((pairs + 3) / 4),
                                                             128, 0, stream>>>(
                    ws.act, pairs, act_scales);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(pdl_launch(moe_grouped_down_f16acc_kernel<2>,
                                      dim3(static_cast<unsigned>(kHidden / 32),
                                           static_cast<unsigned>(max_tiles)),
                                      dim3(128), 0, stream, act_scales, experts.w2,
                                      experts.w2_scale, experts.w2_factor, ws));
            } else {
                CUDA_CHECK(pdl_launch(moe_grouped_up_f16acc_kernel<4>,
                                      dim3(static_cast<unsigned>(2 * kInter / 16),
                                           static_cast<unsigned>(max_tiles)),
                                      dim3(128), 0, stream, x_f16, x_scale, experts.w13,
                                      experts.w13_scale, experts.w13_gate_factor,
                                      experts.w13_up_factor, ws));
                quant_bf16_to_f16_pow2_k512_inplace_kernel<<<static_cast<unsigned>((pairs + 3) / 4),
                                                             128, 0, stream>>>(
                    ws.act, pairs, act_scales);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(pdl_launch(moe_grouped_down_f16acc_kernel<4>,
                                      dim3(static_cast<unsigned>(kHidden / 32),
                                           static_cast<unsigned>(max_tiles)),
                                      dim3(128), 0, stream, act_scales, experts.w2,
                                      experts.w2_scale, experts.w2_factor, ws));
            }
            return;
        }
        if (tm == 8) {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<1>,
                                  dim3(static_cast<unsigned>(2 * kInter / 16),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, x, experts.w13, experts.w13_scale,
                                  experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<1>,
                                  dim3(static_cast<unsigned>(kHidden / 32),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, experts.w2, experts.w2_scale,
                                  experts.w2_factor, ws));
        } else if (tm == 16) {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<2>,
                                  dim3(static_cast<unsigned>(2 * kInter / 16),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, x, experts.w13, experts.w13_scale,
                                  experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<2>,
                                  dim3(static_cast<unsigned>(kHidden / 32),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, experts.w2, experts.w2_scale,
                                  experts.w2_factor, ws));
        } else {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<4>,
                                  dim3(static_cast<unsigned>(2 * kInter / 16),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, x, experts.w13, experts.w13_scale,
                                  experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<4>,
                                  dim3(static_cast<unsigned>(kHidden / 32),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, experts.w2, experts.w2_scale,
                                  experts.w2_factor, ws));
        }
        return;
    }

    GemmArgs up_args;
    up_args.codes = experts.w13;
    up_args.scales = experts.w13_scale;
    up_args.factors0 = experts.w13_gate_factor;
    up_args.factors1 = experts.w13_up_factor;
    up_args.a = reinterpret_cast<const std::uint16_t*>(x);
    up_args.w = ws;
    up_args.out = reinterpret_cast<std::uint16_t*>(ws.act);
    if (tm == 64 && ws.fp4_buf != nullptr && current_device_supports_nvfp4_mma()) {
        const std::size_t cb = align_up<256>(static_cast<std::size_t>(T) * (kHidden / 2));
        const std::size_t sb = align_up<256>(static_cast<std::size_t>(T) * (kHidden / 16));
        auto* chi = ws.fp4_buf;
        auto* clo = chi + cb;
        auto* shi = clo + cb;
        auto* slo = shi + sb;
        auto* a2  = reinterpret_cast<float*>(slo + sb);
        quantize_act_nvfp4_2term_k2048_kernel<<<static_cast<unsigned>(T), 128, 0, stream>>>(
            x, chi, clo, shi, slo, a2);
        Fp4Gemm2Args fg{experts.w13, experts.w13_scale, experts.w13_gate_factor,
                        experts.w13_up_factor, chi, clo, shi, slo, a2, ws,
                        reinterpret_cast<std::uint16_t*>(ws.act)};
        wgemm_nvfp4_2term_kernel<Mode::Up, kHidden>
            <<<(2 * kInter / kFp4TN) * max_tiles, 256, kFp4Smem, stream>>>(fg);
        CUDA_CHECK(cudaGetLastError());
    } else if ((tm == 128 || tm == 64) && ws.fp4_buf != nullptr && !current_device_supports_nvfp4_mma()) {
        static const bool use_w4a8 = [] {
            const char* v = std::getenv("QWENGINE_MOE_W4A8");
            return v ? (std::atoi(v) != 0) : true;
        }();
        static const int w4a8_min_t = [] {
            const char* v = std::getenv("QWENGINE_MOE_W4A8_MIN_T");
            return v ? std::atoi(v) : 257;
        }();
        if (use_w4a8 && T >= w4a8_min_t) {
            const std::size_t xi_b = align_up<256>(static_cast<std::size_t>(T) * kHidden * sizeof(std::int8_t));
            const std::size_t xs_b = align_up<256>(static_cast<std::size_t>(kHidden / 64) * T * sizeof(float));
            auto* x_i8       = reinterpret_cast<std::int8_t*>(ws.fp4_buf);
            auto* x_scale_t  = reinterpret_cast<float*>(ws.fp4_buf + xi_b);
            auto* act_scales = reinterpret_cast<float*>(ws.fp4_buf + xi_b + xs_b);
            static const bool use_pertok = [] {
                const char* v = std::getenv("QWENGINE_MOE_W4A8_PERTOK");
                return v ? (std::atoi(v) != 0) : true;
            }();
            if (use_pertok) {
                if (!use_sm86_w4a8_fused) {
                    quant_bf16_to_int8_tok_k2048_kernel<<<static_cast<unsigned>(T), 128, 0, stream>>>(
                        x, x_i8, x_scale_t, T);
                }
            } else {
                quant_bf16_to_int8_blk64_k2048_kernel<<<static_cast<unsigned>(T), 128, 0, stream>>>(
                    x, x_i8, x_scale_t, T);
            }
            CUDA_CHECK(cudaGetLastError());
            GemmW4A8Args u8{experts.w13, experts.w13_scale, experts.w13_gate_factor,
                            experts.w13_up_factor, x_i8, x_scale_t, act_scales, ws,
                            static_cast<void*>(ws.act), T, max_tiles};
            GemmW4A8Args d8{experts.w2, experts.w2_scale, experts.w2_factor, experts.w2_factor,
                            reinterpret_cast<const std::int8_t*>(ws.act), nullptr, act_scales, ws,
                            static_cast<void*>(ws.down), T, max_tiles};
            static const bool use_dn_single = [] {
                const char* v = std::getenv("QWENGINE_MOE_DN_SINGLE");
                return v ? (std::atoi(v) != 0) : true;
            }();
            constexpr bool kDn128Fits = (CfgI8DnSingle<128, 4>::SMEM <= 49152);
            if (tm == 128) {
                if (use_pertok) launch_wgemm_w4a8_tm128<Mode::Up, kHidden, true>(u8, (2 * kInter / 128) * max_tiles, stream);
                else            launch_wgemm_w4a8_tm128<Mode::Up, kHidden, false>(u8, (2 * kInter / 128) * max_tiles, stream);
                if constexpr (kDn128Fits) {
                    if (use_dn_single) launch_wgemm_i8_down_single<128, 4>(d8, max_tiles, stream);
                    else               launch_wgemm_w4a8_tm128<Mode::Down, kInter>(d8, (kHidden / 128) * max_tiles, stream);
                } else {
                    launch_wgemm_w4a8_tm128<Mode::Down, kInter>(d8, (kHidden / 128) * max_tiles, stream);
                }
            } else {
                if (use_pertok) launch_wgemm_w4a8_tm64<Mode::Up, kHidden, true>(u8, (2 * kInter / 128) * max_tiles, stream);
                else            launch_wgemm_w4a8_tm64<Mode::Up, kHidden, false>(u8, (2 * kInter / 128) * max_tiles, stream);
                if (use_dn_single) launch_wgemm_i8_down_single<64, 4>(d8, max_tiles, stream);
                else               launch_wgemm_w4a8_tm64<Mode::Down, kInter>(d8, (kHidden / 128) * max_tiles, stream);
            }
            return;
        }
        const std::size_t xf_b = align_up<256>(static_cast<std::size_t>(T) * kHidden * sizeof(std::uint16_t));
        const std::size_t xs_b = align_up<256>(static_cast<std::size_t>(T) * sizeof(float));
        auto* x_f16      = reinterpret_cast<std::uint16_t*>(ws.fp4_buf);
        auto* x_scale    = reinterpret_cast<float*>(ws.fp4_buf + xf_b);
        auto* act_scales = reinterpret_cast<float*>(ws.fp4_buf + xf_b + xs_b);
        quant_bf16_to_f16_pow2_k2048_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
            x, x_f16, x_scale);
        CUDA_CHECK(cudaGetLastError());
        GemmF16Args u16{experts.w13, experts.w13_scale, experts.w13_gate_factor,
                        experts.w13_up_factor, x_f16, x_scale, act_scales, ws,
                        reinterpret_cast<std::uint16_t*>(ws.act), nullptr, max_tiles};
        GemmF16Args d16{experts.w2, experts.w2_scale, experts.w2_factor, experts.w2_factor,
                        reinterpret_cast<const std::uint16_t*>(ws.act), nullptr, act_scales, ws,
                        reinterpret_cast<std::uint16_t*>(ws.down), nullptr, max_tiles};
        if (tm == 128) {
            launch_wgemm_f16acc_tm128<Mode::Up, kHidden>(u16, (2 * kInter / TN_F16_128) * max_tiles, stream);
            launch_wgemm_f16acc_tm128<Mode::Down, kInter>(d16, (kHidden / TN_F16_128) * max_tiles, stream);
        } else {
            launch_wgemm_f16acc<Mode::Up, kHidden>(u16, (2 * kInter / TN_F16) * max_tiles, stream);
            launch_wgemm_f16acc<Mode::Down, kInter>(d16, (kHidden / TN_F16) * max_tiles, stream);
        }
        return;
    } else if (tm == 128) {
        launch_wgemm<Mode::Up, kHidden, 128>(up_args, (2 * kInter / TN) * max_tiles, stream);
    } else {
        launch_wgemm<Mode::Up, kHidden, 32>(up_args, (2 * kInter / TN) * max_tiles, stream);
    }

    GemmArgs dn_args;
    dn_args.codes = experts.w2;
    dn_args.scales = experts.w2_scale;
    dn_args.factors0 = experts.w2_factor;
    dn_args.factors1 = experts.w2_factor;
    dn_args.a = reinterpret_cast<const std::uint16_t*>(ws.act);
    dn_args.w = ws;
    dn_args.out = reinterpret_cast<std::uint16_t*>(ws.down);
    if (tm == 64 && ws.fp4_buf != nullptr && current_device_supports_nvfp4_mma()) {
        const int pairs      = T * kTopK;
        const std::size_t cb = align_up<256>(static_cast<std::size_t>(pairs) * (kInter / 2));
        const std::size_t sb = align_up<256>(static_cast<std::size_t>(pairs) * (kInter / 16));
        auto* chi = ws.fp4_buf;
        auto* clo = chi + cb;
        auto* shi = clo + cb;
        auto* slo = shi + sb;
        auto* a2  = reinterpret_cast<float*>(slo + sb);
        quantize_act_nvfp4_2term_k512_kernel<<<static_cast<unsigned>((pairs + 7) / 8), 256, 0, stream>>>(
            ws.act, pairs, chi, clo, shi, slo, a2);
        Fp4Gemm2Args fg{experts.w2, experts.w2_scale, experts.w2_factor, experts.w2_factor,
                        chi, clo, shi, slo, a2, ws, reinterpret_cast<std::uint16_t*>(ws.down)};
        wgemm_nvfp4_2term_kernel<Mode::Down, kInter>
            <<<(kHidden / kFp4TN) * max_tiles, 256, kFp4Smem, stream>>>(fg);
        CUDA_CHECK(cudaGetLastError());
    } else if (tm == 128) {
        launch_wgemm<Mode::Down, kInter, 128>(dn_args, (kHidden / TN) * max_tiles, stream);
    } else {
        launch_wgemm<Mode::Down, kInter, 32>(dn_args, (kHidden / TN) * max_tiles, stream);
    }
}

void moe_prefill_experts_gemm_only(const __nv_bfloat16* x, std::int32_t T,
                                   const Nvfp4Experts& experts, const MoePrefillWorkspace& ws,
                                   cudaStream_t stream) {
    if (T <= 0) return;
    const int tm        = moe_tile_rows(T);
    const int max_tiles = moe_max_tiles_for(T, tm);
    const bool use_sm86_f16acc =
        (T <= 256) && (tm <= 32) && (ws.fp4_buf != nullptr) && !current_device_supports_nvfp4_mma();
    if (T <= 256 && tm <= 32) {
        if (use_sm86_f16acc) {
            const std::size_t xf_b = align_up<256>(static_cast<std::size_t>(T) * kHidden * sizeof(std::uint16_t));
            const std::size_t xs_b = align_up<256>(static_cast<std::size_t>(T) * sizeof(float));
            auto* x_f16      = reinterpret_cast<const std::uint16_t*>(ws.fp4_buf);
            auto* x_scale    = reinterpret_cast<const float*>(ws.fp4_buf + xf_b);
            auto* act_scales = reinterpret_cast<float*>(ws.fp4_buf + xf_b + xs_b);
            const int pairs = T * kTopK;
            if (tm == 8) {
                CUDA_CHECK(pdl_launch(moe_grouped_up_f16acc_kernel<1>, dim3(static_cast<unsigned>(2 * kInter / 16), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, x_f16, x_scale, experts.w13, experts.w13_scale, experts.w13_gate_factor, experts.w13_up_factor, ws));
                quant_bf16_to_f16_pow2_k512_inplace_kernel<<<static_cast<unsigned>((pairs + 3) / 4), 128, 0, stream>>>(ws.act, pairs, act_scales);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(pdl_launch(moe_grouped_down_f16acc_kernel<1>, dim3(static_cast<unsigned>(kHidden / 32), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, act_scales, experts.w2, experts.w2_scale, experts.w2_factor, ws));
            } else if (tm == 16) {
                CUDA_CHECK(pdl_launch(moe_grouped_up_f16acc_kernel<2>, dim3(static_cast<unsigned>(2 * kInter / 16), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, x_f16, x_scale, experts.w13, experts.w13_scale, experts.w13_gate_factor, experts.w13_up_factor, ws));
                quant_bf16_to_f16_pow2_k512_inplace_kernel<<<static_cast<unsigned>((pairs + 3) / 4), 128, 0, stream>>>(ws.act, pairs, act_scales);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(pdl_launch(moe_grouped_down_f16acc_kernel<2>, dim3(static_cast<unsigned>(kHidden / 32), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, act_scales, experts.w2, experts.w2_scale, experts.w2_factor, ws));
            } else {
                CUDA_CHECK(pdl_launch(moe_grouped_up_f16acc_kernel<4>, dim3(static_cast<unsigned>(2 * kInter / 16), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, x_f16, x_scale, experts.w13, experts.w13_scale, experts.w13_gate_factor, experts.w13_up_factor, ws));
                quant_bf16_to_f16_pow2_k512_inplace_kernel<<<static_cast<unsigned>((pairs + 3) / 4), 128, 0, stream>>>(ws.act, pairs, act_scales);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(pdl_launch(moe_grouped_down_f16acc_kernel<4>, dim3(static_cast<unsigned>(kHidden / 32), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, act_scales, experts.w2, experts.w2_scale, experts.w2_factor, ws));
            }
            return;
        }
        if (tm == 8) {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<1>, dim3(static_cast<unsigned>(2 * kInter / 16), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, x, experts.w13, experts.w13_scale, experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<1>, dim3(static_cast<unsigned>(kHidden / 32), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, experts.w2, experts.w2_scale, experts.w2_factor, ws));
        } else if (tm == 16) {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<2>, dim3(static_cast<unsigned>(2 * kInter / 16), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, x, experts.w13, experts.w13_scale, experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<2>, dim3(static_cast<unsigned>(kHidden / 32), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, experts.w2, experts.w2_scale, experts.w2_factor, ws));
        } else {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<4>, dim3(static_cast<unsigned>(2 * kInter / 16), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, x, experts.w13, experts.w13_scale, experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<4>, dim3(static_cast<unsigned>(kHidden / 32), static_cast<unsigned>(max_tiles)), dim3(128), 0, stream, experts.w2, experts.w2_scale, experts.w2_factor, ws));
        }
        return;
    }
    if ((tm == 128 || tm == 64) && ws.fp4_buf != nullptr && !current_device_supports_nvfp4_mma()) {
        static const bool use_w4a8 = [] {
            const char* v = std::getenv("QWENGINE_MOE_W4A8");
            return v ? (std::atoi(v) != 0) : true;
        }();
        static const int w4a8_min_t = [] {
            const char* v = std::getenv("QWENGINE_MOE_W4A8_MIN_T");
            return v ? std::atoi(v) : 257;
        }();
        if (use_w4a8 && T >= w4a8_min_t) {
            const std::size_t xi_b = align_up<256>(static_cast<std::size_t>(T) * kHidden * sizeof(std::int8_t));
            const std::size_t xs_b = align_up<256>(static_cast<std::size_t>(kHidden / 64) * T * sizeof(float));
            auto* x_i8       = reinterpret_cast<const std::int8_t*>(ws.fp4_buf);
            auto* x_scale_t  = reinterpret_cast<const float*>(ws.fp4_buf + xi_b);
            auto* act_scales = reinterpret_cast<float*>(ws.fp4_buf + xi_b + xs_b);
            static const bool use_pertok = [] {
                const char* v = std::getenv("QWENGINE_MOE_W4A8_PERTOK");
                return v ? (std::atoi(v) != 0) : true;
            }();
            GemmW4A8Args u8{experts.w13, experts.w13_scale, experts.w13_gate_factor,
                            experts.w13_up_factor, x_i8, x_scale_t, act_scales, ws,
                            static_cast<void*>(ws.act), T, max_tiles};
            GemmW4A8Args d8{experts.w2, experts.w2_scale, experts.w2_factor, experts.w2_factor,
                            reinterpret_cast<const std::int8_t*>(ws.act), nullptr, act_scales, ws,
                            static_cast<void*>(ws.down), T, max_tiles};
            if (tm == 128) {
                if (use_pertok) launch_wgemm_w4a8_tm128<Mode::Up, kHidden, true>(u8, (2 * kInter / 128) * max_tiles, stream);
                else            launch_wgemm_w4a8_tm128<Mode::Up, kHidden, false>(u8, (2 * kInter / 128) * max_tiles, stream);
                launch_wgemm_w4a8_tm128<Mode::Down, kInter>(d8, (kHidden / 128) * max_tiles, stream);
            } else {
                if (use_pertok) launch_wgemm_w4a8_tm64<Mode::Up, kHidden, true>(u8, (2 * kInter / 128) * max_tiles, stream);
                else            launch_wgemm_w4a8_tm64<Mode::Up, kHidden, false>(u8, (2 * kInter / 128) * max_tiles, stream);
                launch_wgemm_w4a8_tm64<Mode::Down, kInter>(d8, (kHidden / 128) * max_tiles, stream);
            }
            return;
        }
        const std::size_t xf_b = align_up<256>(static_cast<std::size_t>(T) * kHidden * sizeof(std::uint16_t));
        const std::size_t xs_b = align_up<256>(static_cast<std::size_t>(T) * sizeof(float));
        auto* x_f16      = reinterpret_cast<const std::uint16_t*>(ws.fp4_buf);
        auto* x_scale    = reinterpret_cast<const float*>(ws.fp4_buf + xf_b);
        auto* act_scales = reinterpret_cast<float*>(ws.fp4_buf + xf_b + xs_b);
        GemmF16Args u16{experts.w13, experts.w13_scale, experts.w13_gate_factor,
                        experts.w13_up_factor, x_f16, x_scale, act_scales, ws,
                        reinterpret_cast<std::uint16_t*>(ws.act), nullptr, max_tiles};
        GemmF16Args d16{experts.w2, experts.w2_scale, experts.w2_factor, experts.w2_factor,
                        reinterpret_cast<const std::uint16_t*>(ws.act), nullptr, act_scales, ws,
                        reinterpret_cast<std::uint16_t*>(ws.down), nullptr, max_tiles};
        if (tm == 128) {
            launch_wgemm_f16acc_tm128<Mode::Up, kHidden>(u16, (2 * kInter / TN_F16_128) * max_tiles, stream);
            launch_wgemm_f16acc_tm128<Mode::Down, kInter>(d16, (kHidden / TN_F16_128) * max_tiles, stream);
        } else {
            launch_wgemm_f16acc<Mode::Up, kHidden>(u16, (2 * kInter / TN_F16) * max_tiles, stream);
            launch_wgemm_f16acc<Mode::Down, kInter>(d16, (kHidden / TN_F16) * max_tiles, stream);
        }
        return;
    }
    GemmArgs up_args{experts.w13, experts.w13_scale, experts.w13_gate_factor, experts.w13_up_factor,
                     reinterpret_cast<const std::uint16_t*>(x), ws, reinterpret_cast<std::uint16_t*>(ws.act)};
    GemmArgs dn_args{experts.w2, experts.w2_scale, experts.w2_factor, experts.w2_factor,
                     reinterpret_cast<const std::uint16_t*>(ws.act), ws, reinterpret_cast<std::uint16_t*>(ws.down)};
    if (tm == 128) {
        launch_wgemm<Mode::Up, kHidden, 128>(up_args, (2 * kInter / TN) * max_tiles, stream);
        launch_wgemm<Mode::Down, kInter, 128>(dn_args, (kHidden / TN) * max_tiles, stream);
    } else {
        launch_wgemm<Mode::Up, kHidden, 32>(up_args, (2 * kInter / TN) * max_tiles, stream);
        launch_wgemm<Mode::Down, kInter, 32>(dn_args, (kHidden / TN) * max_tiles, stream);
    }
}

void moe_prefill_combine(std::int32_t T, const float* y_shared, const float* inj, float* X,
                         const MoePrefillWorkspace& ws, cudaStream_t stream,
                         const MoeNextGrNorm* next_gr, float* X_peer, std::int32_t split_t,
                         std::int32_t split_rank, const float* y_accum) {
    if (T <= 0) return;
    if (next_gr != nullptr) {
        prefill_combine_gr_kernel<true, false><<<T, kHidden / 8, 0, stream>>>(
            reinterpret_cast<const uint4*>(ws.down), ws.wts, y_shared, inj, static_cast<void*>(X), *next_gr, nullptr, 0, 0, y_accum);
    } else {
        prefill_combine_gr_kernel<false, false><<<T, kHidden / 8, 0, stream>>>(
            reinterpret_cast<const uint4*>(ws.down), ws.wts, y_shared, inj, static_cast<void*>(X), MoeNextGrNorm{},
            X_peer, split_t, split_rank, y_accum);
    }
    CUDA_CHECK(cudaGetLastError());
}

void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 cudaEvent_t y_shared_ready, const MoeNextGrNorm* next_gr, float* X_peer,
                 std::int32_t split_t, std::int32_t split_rank) {
    if (T <= 0) return;
    const int tm = moe_tile_rows(T);
    if (y_shared == nullptr && inj == nullptr && next_gr == nullptr && tm == 64 &&
        ws.fp4_buf != nullptr && !current_device_supports_nvfp4_mma()) {
        const int max_tiles = moe_max_tiles_for(T, tm);
        if (T <= 0) return;
            CUDA_CHECK(cudaMemsetAsync(ws.counts, 0, sizeof(std::int32_t) * kExperts, stream));
            prefill_topk_kernel<<<(T + 7) / 8, 256, 0, stream>>>(router_logits, router_ld, T, ws.idx,
                                                                 ws.wts, ws.counts);
            CUDA_CHECK(cudaGetLastError());
        prefill_route_plan_kernel<false><<<1, 256, 0, stream>>>(ws.idx, T, tm, ws);
        CUDA_CHECK(cudaGetLastError());
        const int scatter_ctas = std::min(32, (T * kTopK + 255) / 256);
        CUDA_CHECK(pdl_launch(prefill_route_scatter_kernel, dim3(scatter_ctas), dim3(256), 0,
                              stream, ws.idx, T, ws));
        const std::size_t xf_b = align_up<256>(static_cast<std::size_t>(T) * kHidden * sizeof(std::uint16_t));
        const std::size_t xs_b = align_up<256>(static_cast<std::size_t>(T) * sizeof(float));
        auto* x_f16      = reinterpret_cast<std::uint16_t*>(ws.fp4_buf);
        auto* x_scale    = reinterpret_cast<float*>(ws.fp4_buf + xf_b);
        auto* act_scales = reinterpret_cast<float*>(ws.fp4_buf + xf_b + xs_b);
        quant_bf16_to_f16_pow2_k2048_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
            x, x_f16, x_scale);
        CUDA_CHECK(cudaGetLastError());
        GemmF16Args u16{experts.w13, experts.w13_scale, experts.w13_gate_factor,
                        experts.w13_up_factor, x_f16, x_scale, act_scales, ws,
                        reinterpret_cast<std::uint16_t*>(ws.act), nullptr, max_tiles};
        launch_wgemm_f16acc<Mode::Up, kHidden>(u16, (2 * kInter / TN_F16) * max_tiles, stream);
        if (y_shared_ready != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, y_shared_ready, 0));
        }
        GemmF16Args d16{experts.w2, experts.w2_scale, experts.w2_factor, experts.w2_factor,
                        reinterpret_cast<const std::uint16_t*>(ws.act), nullptr, act_scales, ws,
                        nullptr, X, max_tiles};
        launch_wgemm_f16acc<Mode::Down, kInter>(d16, (kHidden / TN_F16) * max_tiles, stream);
        return;
    }
    moe_prefill_experts(x, router_logits, router_ld, T, experts, ws, stream);
    if (y_shared_ready != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, y_shared_ready, 0));
    }
    moe_prefill_combine(T, y_shared, inj, X, ws, stream, next_gr, X_peer, split_t, split_rank);
}

void moe_prefill_bf16_partial(const __nv_bfloat16* x, const float* router_logits,
                              std::int32_t router_ld, std::int32_t T,
                              const Nvfp4Experts& experts, const float* y_shared,
                              __nv_bfloat16* X_partial, const MoePrefillWorkspace& ws,
                              cudaStream_t stream, cudaEvent_t y_shared_ready,
                              __nv_bfloat16* X_peer, std::int32_t split_t,
                              std::int32_t split_rank) {
    if (T <= 0) return;
    moe_prefill_experts(x, router_logits, router_ld, T, experts, ws, stream);
    if (y_shared_ready != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, y_shared_ready, 0));
    }
    prefill_combine_gr_kernel<false, true><<<T, kHidden / 8, 0, stream>>>(
        reinterpret_cast<const uint4*>(ws.down), ws.wts, y_shared, nullptr,
        static_cast<void*>(X_partial), MoeNextGrNorm{},
        reinterpret_cast<float*>(X_peer), split_t, split_rank);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
