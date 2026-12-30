#include "kernels/comm/nvlink_tp2.h"
#include "kernels/common/warp.cuh"
#include "kernels/common/hadamard.cuh"
#include "kernels/common/score_id_order.cuh"
#include <algorithm>
#include <climits>

#include "core/device.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

constexpr int kH       = dims::kHidden;        // 2048
constexpr int kStreams = dims::kStreams;       // 4
constexpr int kWidth   = dims::kStreamHidden;  // 8192
constexpr float kEps   = dims::kRmsEps;        // 1e-6f

__device__ __forceinline__ void st_release_sys_u32(std::uint32_t* ptr, std::uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ std::uint32_t ld_acquire_sys_u32(const std::uint32_t* ptr) {
    std::uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ std::uint32_t ld_relaxed_sys_u32(const std::uint32_t* ptr) {
    std::uint32_t val;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ void st_relaxed_sys_u64(std::uint64_t* ptr, std::uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ std::uint64_t ld_relaxed_sys_u64(const std::uint64_t* ptr) {
    std::uint64_t val;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ std::uint64_t pack_ll16(std::uint32_t data, std::uint32_t tag) {
    return (static_cast<std::uint64_t>(tag) << 32) | static_cast<std::uint64_t>(data);
}

__device__ __forceinline__ uint4 ld_nc_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__global__ void tp2_begin_step_kernel(std::uint32_t* __restrict__ step_seq) {
    *step_seq += 1u;
}

__global__ void tp2_barrier_kernel(std::uint32_t* __restrict__ flags_self,
                                   std::uint32_t* __restrict__ flags_peer,
                                   const std::uint32_t* __restrict__ step_seq, int flag_idx) {
    if (threadIdx.x == 0) {
        const std::uint32_t seq = *step_seq;
        st_release_sys_u32(flags_peer + flag_idx, seq);
        while (ld_relaxed_sys_u32(flags_self + flag_idx) < seq) {
            __nanosleep(16);
        }
        (void)ld_acquire_sys_u32(flags_self + flag_idx);
    }
}

// Single-launch fused barrier + NVLink4 AllReduce + 4-stream GR write.
// Grid = T CTAs (for T <= 32, all CTAs co-resident on 82-SM RTX 3090 -> zero deadlock).
// Each CTA has 256 threads, each thread handles 8 channels (2 x float4 = 2048 total).
__global__ void __launch_bounds__(256)
tp2_fused_ar_gr_write_kernel(const __nv_bfloat16* __restrict__ ar_self, const __nv_bfloat16* __restrict__ ar_peer,
                             std::uint32_t* __restrict__ flags_self,
                             std::uint32_t* __restrict__ flags_peer,
                             const std::uint32_t* __restrict__ step_seq, int flag_idx,
                             const float* __restrict__ inj, float* __restrict__ X,
                             bool do_barrier) {
    if (do_barrier) {
        if (threadIdx.x == 0) {
            const std::uint32_t seq = *step_seq;
            if (blockIdx.x == 0) {
                __threadfence_system();
                st_release_sys_u32(flags_peer + flag_idx, seq);
            }
            while (ld_relaxed_sys_u32(flags_self + flag_idx) < seq) {
                __nanosleep(16);
            }
            (void)ld_acquire_sys_u32(flags_self + flag_idx);
        }
        __syncthreads();
    }

    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int d0  = tid * 8;

    const __nv_bfloat16* ps = ar_self + static_cast<std::size_t>(t) * kH + d0;
    const __nv_bfloat16* pp = ar_peer + static_cast<std::size_t>(t) * kH + d0;
    float a[8], b[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(ps), a);
    unpack_bf16x8(ld_nc_u4(pp), b);

    const float y0 = a[0] + b[0], y1 = a[1] + b[1], y2 = a[2] + b[2], y3 = a[3] + b[3];
    const float y4 = a[4] + b[4], y5 = a[5] + b[5], y6 = a[6] + b[6], y7 = a[7] + b[7];

    const float4 iv = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    const float is[4] = {iv.x, iv.y, iv.z, iv.w};
    float* xb = X + static_cast<std::size_t>(t) * kWidth + d0;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* xp = xb + s * kH;
        float4 x0 = *reinterpret_cast<float4*>(xp);
        float4 x1 = *reinterpret_cast<float4*>(xp + 4);
        const float w = is[s];
        x0.x = fmaf(w, y0, x0.x);
        x0.y = fmaf(w, y1, x0.y);
        x0.z = fmaf(w, y2, x0.z);
        x0.w = fmaf(w, y3, x0.w);
        x1.x = fmaf(w, y4, x1.x);
        x1.y = fmaf(w, y5, x1.y);
        x1.z = fmaf(w, y6, x1.z);
        x1.w = fmaf(w, y7, x1.w);
        *reinterpret_cast<float4*>(xp)     = x0;
        *reinterpret_cast<float4*>(xp + 4) = x1;
    }
}

// FUSED_AR_MHC: Single-launch barrier + NVLink4 AllReduce + 4-stream GR write +
// next block RMSNorm(X, next_hc_norm) -> Xn (BF16 [T, 8192]) + optional next_inj = dot(Xn, next_inject).
// 1 CTA per token (256 threads = 8 warps), each thread holds all 4 streams x 8 channels = 32 floats
// in registers -> ZERO re-read of X from VRAM!
template <bool HasInject>
__global__ void __launch_bounds__(256)
tp2_fused_ar_gr_write_norm_kernel(const __nv_bfloat16* __restrict__ ar_self,
                                  const __nv_bfloat16* __restrict__ ar_peer,
                                  std::uint32_t* __restrict__ flags_self,
                                  std::uint32_t* __restrict__ flags_peer,
                                  const std::uint32_t* __restrict__ step_seq, int flag_idx,
                                  const float* __restrict__ inj, float* __restrict__ X,
                                  const float* __restrict__ next_hc_norm,
                                  const __nv_bfloat16* __restrict__ next_inject,
                                  __nv_bfloat16* __restrict__ Xn, float* __restrict__ next_inj_out,
                                  bool do_barrier) {
    __shared__ float s_sum[4][8];
    __shared__ float s_inj[4][8];

    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = tid * 8;

    if (do_barrier && tid == 0 && blockIdx.x == 0) {
        st_release_sys_u32(flags_peer + flag_idx, *step_seq);
    }

    const __nv_bfloat16* ps = ar_self + static_cast<std::size_t>(t) * kH + d0;
    const uint4 a_raw       = *reinterpret_cast<const uint4*>(ps);
    const float4 iv   = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    const float is[4] = {iv.x, iv.y, iv.z, iv.w};
    float* xb         = X + static_cast<std::size_t>(t) * kWidth + d0;
    float4 x0_s[kStreams], x1_s[kStreams];
    float4 n0_s[kStreams], n1_s[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* xp       = xb + s * kH;
        x0_s[s]         = *reinterpret_cast<float4*>(xp);
        x1_s[s]         = *reinterpret_cast<float4*>(xp + 4);
        const float* np = next_hc_norm + s * kH + d0;
        n0_s[s]         = *reinterpret_cast<const float4*>(np);
        n1_s[s]         = *reinterpret_cast<const float4*>(np + 4);
    }
    if constexpr (HasInject) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const void* ip = next_inject + static_cast<std::size_t>(r) * kWidth + s * kH + d0;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(ip));
            }
        }
    }

    if (do_barrier) {
        if (tid == 0) {
            const std::uint32_t seq = *step_seq;
            while (ld_relaxed_sys_u32(flags_self + flag_idx) < seq) {
                __nanosleep(16);
            }
            (void)ld_acquire_sys_u32(flags_self + flag_idx);
        }
        __syncthreads();
    }

    const __nv_bfloat16* pp = ar_peer + static_cast<std::size_t>(t) * kH + d0;
    float a[8], b[8];
    unpack_bf16x8(a_raw, a);
    unpack_bf16x8(ld_nc_u4(pp), b);

    const float y[8] = {a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3],
                        a[4] + b[4], a[5] + b[5], a[6] + b[6], a[7] + b[7]};

    float xv[4][8];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* xp       = xb + s * kH;
        const float4 x0 = x0_s[s];
        const float4 x1 = x1_s[s];
        const float w = is[s];
        xv[s][0]      = fmaf(w, y[0], x0.x);
        xv[s][1]      = fmaf(w, y[1], x0.y);
        xv[s][2]      = fmaf(w, y[2], x0.z);
        xv[s][3]      = fmaf(w, y[3], x0.w);
        xv[s][4]      = fmaf(w, y[4], x1.x);
        xv[s][5]      = fmaf(w, y[5], x1.y);
        xv[s][6]      = fmaf(w, y[6], x1.z);
        xv[s][7]      = fmaf(w, y[7], x1.w);
        *reinterpret_cast<float4*>(xp) = make_float4(xv[s][0], xv[s][1], xv[s][2], xv[s][3]);
        *reinterpret_cast<float4*>(xp + 4) = make_float4(xv[s][4], xv[s][5], xv[s][6], xv[s][7]);
    }
    float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
#pragma unroll
        for (int j = 0; j < 8; ++j) ss[s] = fmaf(xv[s][j], xv[s][j], ss[s]);
    }
    const float ss_red = warp_sum4(ss[0], ss[1], ss[2], ss[3], lane);
    if ((lane & 7) == 0) s_sum[lane >> 3][warp] = ss_red;
    __syncthreads();

    if (warp == 0 && lane < kStreams) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += s_sum[lane][w];
        s_sum[lane][0] = rsqrtf(v * (1.0f / float(kH)) + kEps);
    }
    __syncthreads();
    const float rs[4] = {s_sum[0][0], s_sum[1][0], s_sum[2][0], s_sum[3][0]};

    __nv_bfloat16* xnb = Xn + static_cast<std::size_t>(t) * kWidth + d0;
    float inj_acc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float4 n0  = n0_s[s];
        const float4 n1  = n1_s[s];
        const float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
        __nv_bfloat16 bv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            bv[j] = __float2bfloat16_rn(xv[s][j] * rs[s] * nw[j]);
        }
        *reinterpret_cast<uint4*>(xnb + s * kH) = *reinterpret_cast<const uint4*>(bv);

        if constexpr (HasInject) {
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const uint4 iw = *reinterpret_cast<const uint4*>(
                    next_inject + static_cast<std::size_t>(r) * kWidth + s * kH + d0);
                const __nv_bfloat16* ip = reinterpret_cast<const __nv_bfloat16*>(&iw);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    inj_acc[r] = fmaf(__bfloat162float(bv[j]), __bfloat162float(ip[j]), inj_acc[r]);
                }
            }
        }
    }

    if constexpr (HasInject) {
        const float inj_red = warp_sum4(inj_acc[0], inj_acc[1], inj_acc[2], inj_acc[3], lane);
        if ((lane & 7) == 0) s_inj[lane >> 3][warp] = inj_red;
        __syncthreads();
        if (warp == 0 && lane < kStreams) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) v += s_inj[lane][w];
            next_inj_out[static_cast<std::size_t>(t) * 4 + lane] =
                2.0f / (1.0f + expf(-v * 0.25f));
        }
    }
}


// Wave 32E-5A: 1-hop LL16 NVLink4 push AllReduce + GR write + RMSNorm + next_inject (T <= 8).
// Eliminates the 2-hop flag+remote-read RTT: each thread pushes 4 atomic 64-bit {data, tag}
// packets over NVLink4 to peer's local VRAM, overlaps flight with loading X & next_hc_norm,
// then polls ONLY local L2/VRAM until peer's 4 packets arrive. 100% bit-exact (0.00e+00 diff).
template <bool HasInject>
__global__ void __launch_bounds__(256)
tp2_fused_ar_gr_write_norm_ll16_kernel(const __nv_bfloat16* __restrict__ ar_self,
                                       std::uint64_t* __restrict__ ll16_self,
                                       std::uint64_t* __restrict__ ll16_peer,
                                       const std::uint32_t* __restrict__ step_seq, int flag_idx,
                                       const float* __restrict__ inj, float* __restrict__ X,
                                       const float* __restrict__ next_hc_norm,
                                       const __nv_bfloat16* __restrict__ next_inject,
                                       __nv_bfloat16* __restrict__ Xn, float* __restrict__ next_inj_out) {
    __shared__ float s_sum[4][8];
    __shared__ float s_inj[4][8];

    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = tid * 8;

    const std::uint32_t tag = (*step_seq) * 256u + static_cast<std::uint32_t>(flag_idx) + 1u;
    const __nv_bfloat16* ps = ar_self + static_cast<std::size_t>(t) * kH + d0;
    const uint4 a_raw       = *reinterpret_cast<const uint4*>(ps);

    std::uint64_t* tx = ll16_peer + static_cast<std::size_t>(t) * kTp2Ll16U64PerTok + tid;
    st_relaxed_sys_u64(tx + 0 * 256, pack_ll16(a_raw.x, tag));
    st_relaxed_sys_u64(tx + 1 * 256, pack_ll16(a_raw.y, tag));
    st_relaxed_sys_u64(tx + 2 * 256, pack_ll16(a_raw.z, tag));
    st_relaxed_sys_u64(tx + 3 * 256, pack_ll16(a_raw.w, tag));

    const float4 iv   = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    const float is[4] = {iv.x, iv.y, iv.z, iv.w};
    float* xb         = X + static_cast<std::size_t>(t) * kWidth + d0;
    float4 x0_s[kStreams], x1_s[kStreams];
    float4 n0_s[kStreams], n1_s[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* xp       = xb + s * kH;
        x0_s[s]         = *reinterpret_cast<float4*>(xp);
        x1_s[s]         = *reinterpret_cast<float4*>(xp + 4);
        const float* np = next_hc_norm + s * kH + d0;
        n0_s[s]         = *reinterpret_cast<const float4*>(np);
        n1_s[s]         = *reinterpret_cast<const float4*>(np + 4);
    }
    if constexpr (HasInject) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const void* ip = next_inject + static_cast<std::size_t>(r) * kWidth + s * kH + d0;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(ip));
            }
        }
    }

    const std::uint64_t* rx = ll16_self + static_cast<std::size_t>(t) * kTp2Ll16U64PerTok + tid;
    std::uint64_t r0, r1, r2, r3;
    while (true) {
        r0 = ld_relaxed_sys_u64(rx + 0 * 256);
        if (static_cast<std::uint32_t>(r0 >> 32) == tag) break;
    }
    while (true) {
        r1 = ld_relaxed_sys_u64(rx + 1 * 256);
        if (static_cast<std::uint32_t>(r1 >> 32) == tag) break;
    }
    while (true) {
        r2 = ld_relaxed_sys_u64(rx + 2 * 256);
        if (static_cast<std::uint32_t>(r2 >> 32) == tag) break;
    }
    while (true) {
        r3 = ld_relaxed_sys_u64(rx + 3 * 256);
        if (static_cast<std::uint32_t>(r3 >> 32) == tag) break;
    }

    const uint4 b_raw = make_uint4(static_cast<std::uint32_t>(r0), static_cast<std::uint32_t>(r1),
                                   static_cast<std::uint32_t>(r2), static_cast<std::uint32_t>(r3));
    float a[8], b[8];
    unpack_bf16x8(a_raw, a);
    unpack_bf16x8(b_raw, b);

    const float y[8] = {a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3],
                        a[4] + b[4], a[5] + b[5], a[6] + b[6], a[7] + b[7]};

    float xv[4][8];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* xp       = xb + s * kH;
        const float4 x0 = x0_s[s];
        const float4 x1 = x1_s[s];
        const float w = is[s];
        xv[s][0]      = fmaf(w, y[0], x0.x);
        xv[s][1]      = fmaf(w, y[1], x0.y);
        xv[s][2]      = fmaf(w, y[2], x0.z);
        xv[s][3]      = fmaf(w, y[3], x0.w);
        xv[s][4]      = fmaf(w, y[4], x1.x);
        xv[s][5]      = fmaf(w, y[5], x1.y);
        xv[s][6]      = fmaf(w, y[6], x1.z);
        xv[s][7]      = fmaf(w, y[7], x1.w);
        *reinterpret_cast<float4*>(xp)     = make_float4(xv[s][0], xv[s][1], xv[s][2], xv[s][3]);
        *reinterpret_cast<float4*>(xp + 4) = make_float4(xv[s][4], xv[s][5], xv[s][6], xv[s][7]);
    }
    float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
#pragma unroll
        for (int j = 0; j < 8; ++j) ss[s] = fmaf(xv[s][j], xv[s][j], ss[s]);
    }
    const float ss_red = warp_sum4(ss[0], ss[1], ss[2], ss[3], lane);
    if ((lane & 7) == 0) s_sum[lane >> 3][warp] = ss_red;
    __syncthreads();

    if (warp == 0 && lane < kStreams) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += s_sum[lane][w];
        s_sum[lane][0] = rsqrtf(v * (1.0f / float(kH)) + kEps);
    }
    __syncthreads();
    const float rs[4] = {s_sum[0][0], s_sum[1][0], s_sum[2][0], s_sum[3][0]};

    __nv_bfloat16* xnb = Xn + static_cast<std::size_t>(t) * kWidth + d0;
    float inj_acc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float4 n0   = n0_s[s];
        const float4 n1   = n1_s[s];
        const float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
        __nv_bfloat16 bv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            bv[j] = __float2bfloat16_rn(xv[s][j] * rs[s] * nw[j]);
        }
        *reinterpret_cast<uint4*>(xnb + s * kH) = *reinterpret_cast<const uint4*>(bv);

        if constexpr (HasInject) {
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const uint4 iw = *reinterpret_cast<const uint4*>(
                    next_inject + static_cast<std::size_t>(r) * kWidth + s * kH + d0);
                const __nv_bfloat16* ip = reinterpret_cast<const __nv_bfloat16*>(&iw);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    inj_acc[r] = fmaf(__bfloat162float(bv[j]), __bfloat162float(ip[j]), inj_acc[r]);
                }
            }
        }
    }

    if constexpr (HasInject) {
        const float inj_red = warp_sum4(inj_acc[0], inj_acc[1], inj_acc[2], inj_acc[3], lane);
        if ((lane & 7) == 0) s_inj[lane >> 3][warp] = inj_red;
        __syncthreads();
        if (warp == 0 && lane < kStreams) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) v += s_inj[lane][w];
            next_inj_out[static_cast<std::size_t>(t) * 4 + lane] =
                2.0f / (1.0f + expf(-v * 0.25f));
        }
    }
}

__global__ void __launch_bounds__(256)
tp2_allreduce_bf16_ll16_kernel(const __nv_bfloat16* __restrict__ ar_self,
                               std::uint64_t* __restrict__ ll16_self,
                               std::uint64_t* __restrict__ ll16_peer,
                               const std::uint32_t* __restrict__ step_seq, int flag_idx,
                               __nv_bfloat16* __restrict__ dst) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int d0  = tid * 8;
    const std::uint32_t tag = (*step_seq) * 256u + static_cast<std::uint32_t>(flag_idx) + 1u;
    const __nv_bfloat16* ps = ar_self + static_cast<std::size_t>(t) * kH + d0;
    const uint4 a_raw       = *reinterpret_cast<const uint4*>(ps);

    std::uint64_t* tx = ll16_peer + static_cast<std::size_t>(t) * kTp2Ll16U64PerTok + tid;
    const std::uint64_t tag_hi = static_cast<std::uint64_t>(tag) << 32;
    st_relaxed_sys_u64(tx + 0 * 256, tag_hi | static_cast<std::uint64_t>(a_raw.x));
    st_relaxed_sys_u64(tx + 1 * 256, tag_hi | static_cast<std::uint64_t>(a_raw.y));
    st_relaxed_sys_u64(tx + 2 * 256, tag_hi | static_cast<std::uint64_t>(a_raw.z));
    st_relaxed_sys_u64(tx + 3 * 256, tag_hi | static_cast<std::uint64_t>(a_raw.w));

    const std::uint64_t* rx = ll16_self + static_cast<std::size_t>(t) * kTp2Ll16U64PerTok + tid;
    std::uint64_t r0, r1, r2, r3;
    while (true) { r0 = ld_relaxed_sys_u64(rx + 0 * 256); if (static_cast<std::uint32_t>(r0 >> 32) == tag) break; }
    while (true) { r1 = ld_relaxed_sys_u64(rx + 1 * 256); if (static_cast<std::uint32_t>(r1 >> 32) == tag) break; }
    while (true) { r2 = ld_relaxed_sys_u64(rx + 2 * 256); if (static_cast<std::uint32_t>(r2 >> 32) == tag) break; }
    while (true) { r3 = ld_relaxed_sys_u64(rx + 3 * 256); if (static_cast<std::uint32_t>(r3 >> 32) == tag) break; }

    const uint4 b_raw = make_uint4(static_cast<std::uint32_t>(r0), static_cast<std::uint32_t>(r1),
                                   static_cast<std::uint32_t>(r2), static_cast<std::uint32_t>(r3));
    float a[8], b[8];
    unpack_bf16x8(a_raw, a);
    unpack_bf16x8(b_raw, b);
    __nv_bfloat16 out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = __float2bfloat16_rn(a[j] + b[j]);
    *reinterpret_cast<uint4*>(dst + static_cast<std::size_t>(t) * kH + d0) =
        *reinterpret_cast<const uint4*>(out);
}

__global__ void __launch_bounds__(256)
tp2_fused_ar_gr_write_ll16_kernel(const __nv_bfloat16* __restrict__ ar_self,
                                  std::uint64_t* __restrict__ ll16_self,
                                  std::uint64_t* __restrict__ ll16_peer,
                                  const std::uint32_t* __restrict__ step_seq, int flag_idx,
                                  const float* __restrict__ inj, float* __restrict__ X) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int d0  = tid * 8;

    const std::uint32_t tag = (*step_seq) * 256u + static_cast<std::uint32_t>(flag_idx) + 1u;
    const __nv_bfloat16* ps = ar_self + static_cast<std::size_t>(t) * kH + d0;
    const uint4 a_raw       = *reinterpret_cast<const uint4*>(ps);

    std::uint64_t* tx = ll16_peer + static_cast<std::size_t>(t) * kTp2Ll16U64PerTok + tid;
    st_relaxed_sys_u64(tx + 0 * 256, pack_ll16(a_raw.x, tag));
    st_relaxed_sys_u64(tx + 1 * 256, pack_ll16(a_raw.y, tag));
    st_relaxed_sys_u64(tx + 2 * 256, pack_ll16(a_raw.z, tag));
    st_relaxed_sys_u64(tx + 3 * 256, pack_ll16(a_raw.w, tag));

    const float4 iv   = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    const float is[4] = {iv.x, iv.y, iv.z, iv.w};
    float* xb         = X + static_cast<std::size_t>(t) * kWidth + d0;
    float4 x0_s[kStreams], x1_s[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* xp = xb + s * kH;
        x0_s[s]   = *reinterpret_cast<float4*>(xp);
        x1_s[s]   = *reinterpret_cast<float4*>(xp + 4);
    }

    const std::uint64_t* rx = ll16_self + static_cast<std::size_t>(t) * kTp2Ll16U64PerTok + tid;
    std::uint64_t r0, r1, r2, r3;
    while (true) {
        r0 = ld_relaxed_sys_u64(rx + 0 * 256);
        if (static_cast<std::uint32_t>(r0 >> 32) == tag) break;
    }
    while (true) {
        r1 = ld_relaxed_sys_u64(rx + 1 * 256);
        if (static_cast<std::uint32_t>(r1 >> 32) == tag) break;
    }
    while (true) {
        r2 = ld_relaxed_sys_u64(rx + 2 * 256);
        if (static_cast<std::uint32_t>(r2 >> 32) == tag) break;
    }
    while (true) {
        r3 = ld_relaxed_sys_u64(rx + 3 * 256);
        if (static_cast<std::uint32_t>(r3 >> 32) == tag) break;
    }
    const uint4 b_raw = make_uint4(static_cast<std::uint32_t>(r0), static_cast<std::uint32_t>(r1),
                                   static_cast<std::uint32_t>(r2), static_cast<std::uint32_t>(r3));
    float a[8], b[8];
    unpack_bf16x8(a_raw, a);
    unpack_bf16x8(b_raw, b);
    const float y[8] = {a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3],
                        a[4] + b[4], a[5] + b[5], a[6] + b[6], a[7] + b[7]};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* xp       = xb + s * kH;
        const float4 x0 = x0_s[s];
        const float4 x1 = x1_s[s];
        const float w   = is[s];
        *reinterpret_cast<float4*>(xp)     = make_float4(fmaf(w, y[0], x0.x), fmaf(w, y[1], x0.y),
                                                         fmaf(w, y[2], x0.z), fmaf(w, y[3], x0.w));
        *reinterpret_cast<float4*>(xp + 4) = make_float4(fmaf(w, y[4], x1.x), fmaf(w, y[5], x1.y),
                                                         fmaf(w, y[6], x1.z), fmaf(w, y[7], x1.w));
    }
}

__global__ void __launch_bounds__(256)
tp2_allreduce_f32_kernel(const __nv_bfloat16* __restrict__ ar_self, const __nv_bfloat16* __restrict__ ar_peer,
                         std::uint32_t* __restrict__ flags_self,
                         std::uint32_t* __restrict__ flags_peer,
                         const std::uint32_t* __restrict__ step_seq, int flag_idx,
                         float* __restrict__ dst, bool do_barrier) {
    if (do_barrier) {
        if (threadIdx.x == 0) {
            const std::uint32_t seq = *step_seq;
            if (blockIdx.x == 0) {
                __threadfence_system();
                st_release_sys_u32(flags_peer + flag_idx, seq);
            }
            while (ld_relaxed_sys_u32(flags_self + flag_idx) < seq) {
                __nanosleep(16);
            }
            (void)ld_acquire_sys_u32(flags_self + flag_idx);
        }
        __syncthreads();
    }
    const int t   = static_cast<int>(blockIdx.x);
    const int d0  = static_cast<int>(threadIdx.x) * 8;
    const __nv_bfloat16* ps = ar_self + static_cast<std::size_t>(t) * kH + d0;
    const __nv_bfloat16* pp = ar_peer + static_cast<std::size_t>(t) * kH + d0;
    float a[8], b[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(ps), a);
    unpack_bf16x8(ld_nc_u4(pp), b);
    float* dp = dst + static_cast<std::size_t>(t) * kH + d0;
    *reinterpret_cast<float4*>(dp)     = make_float4(a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]);
    *reinterpret_cast<float4*>(dp + 4) = make_float4(a[4] + b[4], a[5] + b[5], a[6] + b[6], a[7] + b[7]);
}

__global__ void tp2_scatter_logits_half_kernel(const float* __restrict__ src,
                                               float* __restrict__ dst_full, int T,
                                               int local_vocab, int full_vocab, int col_offset) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int total4 = T * (local_vocab / 4);
    for (int i = idx; i < total4; i += static_cast<int>(gridDim.x) * blockDim.x) {
        const int lv4 = local_vocab / 4;
        const int t   = i / lv4;
        const int c4  = i - t * lv4;
        const float4 v = reinterpret_cast<const float4*>(src)[i];
        float* dp = dst_full + static_cast<std::size_t>(t) * full_vocab + col_offset + c4 * 4;
        *reinterpret_cast<float4*>(dp) = v;
    }
}

__global__ void tp2_signal_only_kernel(std::uint32_t* __restrict__ flags_peer,
                                       const std::uint32_t* __restrict__ step_seq, int flag_idx) {
    if (threadIdx.x == 0) {
        st_release_sys_u32(flags_peer + flag_idx, *step_seq);
    }
}

__global__ void tp2_wait_only_kernel(std::uint32_t* __restrict__ flags_self,
                                     const std::uint32_t* __restrict__ step_seq, int flag_idx) {
    if (threadIdx.x == 0) {
        const std::uint32_t seq = *step_seq;
        while (ld_relaxed_sys_u32(flags_self + flag_idx) < seq) {
            __nanosleep(16);
        }
        (void)ld_acquire_sys_u32(flags_self + flag_idx);
    }
}

__global__ void tp2_bcast_send_kernel(const std::int32_t* __restrict__ src,
                                      std::int32_t* __restrict__ peer_buf, int n_words,
                                      std::uint32_t* __restrict__ flags_peer,
                                      const std::uint32_t* __restrict__ step_seq, int flag_idx) {
    for (int i = threadIdx.x; i < n_words; i += blockDim.x) peer_buf[i] = src[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        st_release_sys_u32(flags_peer + flag_idx, *step_seq);
    }
}

__global__ void tp2_bcast_recv_kernel(const std::int32_t* __restrict__ self_buf,
                                      std::int32_t* __restrict__ dst, int n_words,
                                      std::uint32_t* __restrict__ flags_self,
                                      const std::uint32_t* __restrict__ step_seq, int flag_idx) {
    if (threadIdx.x == 0) {
        const std::uint32_t seq = *step_seq;
        while (ld_relaxed_sys_u32(flags_self + flag_idx) < seq) {
            __nanosleep(16);
        }
        (void)ld_acquire_sys_u32(flags_self + flag_idx);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_words; i += blockDim.x) dst[i] = self_buf[i];
}

}  // namespace

Tp2Comm::Tp2Comm(int dev0, int dev1, int max_tokens) : max_tokens_(max_tokens) {
    if (dev0 == dev1) throw std::invalid_argument("Tp2Comm: dev0 == dev1");
    int orig_dev = 0;
    CUDA_CHECK(cudaGetDevice(&orig_dev));

    int can01 = 0, can10 = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, dev0, dev1));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, dev1, dev0));
    if (!can01 || !can10) {
        throw std::runtime_error("Tp2Comm: bidirectional P2P/NVLink required between GPUs");
    }

    const int devs[2] = {dev0, dev1};
    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK(cudaSetDevice(devs[r]));
        cudaError_t e = cudaDeviceEnablePeerAccess(devs[1 - r], 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            CUDA_CHECK(e);
        } else {
            cudaGetLastError();
        }
        ranks_[r].rank        = r;
        ranks_[r].device      = devs[r];
        ranks_[r].peer_device = devs[1 - r];
        ranks_[r].max_tokens  = max_tokens;
        const std::size_t ar_bytes   = std::size_t(max_tokens) * kH * sizeof(__nv_bfloat16);
        const std::size_t ll16_bytes = std::size_t(kTp2Ll16MaxT) * kTp2Ll16U64PerTok * sizeof(std::uint64_t);
        for (int s = 0; s < kTp2RingSlots; ++s) {
            CUDA_CHECK(cudaMalloc(&ranks_[r].ar_self[s], ar_bytes));
            CUDA_CHECK(cudaMemset(ranks_[r].ar_self[s], 0, ar_bytes));
            CUDA_CHECK(cudaMalloc(&ranks_[r].ll16_self[s], ll16_bytes));
            CUDA_CHECK(cudaMemset(ranks_[r].ll16_self[s], 0, ll16_bytes));
        }
        CUDA_CHECK(cudaMalloc(&ranks_[r].flags_self, kTp2MaxFlags * sizeof(std::uint32_t)));
        CUDA_CHECK(cudaMemset(ranks_[r].flags_self, 0, kTp2MaxFlags * sizeof(std::uint32_t)));
        CUDA_CHECK(cudaMalloc(&ranks_[r].step_seq, sizeof(std::uint32_t)));
        CUDA_CHECK(cudaMemset(ranks_[r].step_seq, 0, sizeof(std::uint32_t)));
        CUDA_CHECK(cudaMalloc(&ranks_[r].argmax_keys_self, std::size_t(max_tokens) * sizeof(std::uint64_t)));
        CUDA_CHECK(cudaMemset(ranks_[r].argmax_keys_self, 0, std::size_t(max_tokens) * sizeof(std::uint64_t)));
        CUDA_CHECK(cudaMalloc(&ranks_[r].bcast_self, kTp2BcastWords * sizeof(std::int32_t)));
        CUDA_CHECK(cudaMemset(ranks_[r].bcast_self, 0, kTp2BcastWords * sizeof(std::int32_t)));
    }
    for (int r = 0; r < 2; ++r) {
        for (int s = 0; s < kTp2RingSlots; ++s) {
            ranks_[r].ar_peer[s]   = ranks_[1 - r].ar_self[s];
            ranks_[r].ll16_peer[s] = ranks_[1 - r].ll16_self[s];
        }
        ranks_[r].flags_peer = ranks_[1 - r].flags_self;
        ranks_[r].bcast_peer = ranks_[1 - r].bcast_self;
        ranks_[r].argmax_keys_peer = ranks_[1 - r].argmax_keys_self;
    }
    CUDA_CHECK(cudaSetDevice(orig_dev));
}

Tp2Comm::~Tp2Comm() {
    int orig_dev = 0;
    cudaGetDevice(&orig_dev);
    for (int r = 0; r < 2; ++r) {
        if (cudaSetDevice(ranks_[r].device) != cudaSuccess) continue;
        for (int s = 0; s < kTp2RingSlots; ++s) {
            cudaFree(ranks_[r].ar_self[s]);
            cudaFree(ranks_[r].ll16_self[s]);
        }
        cudaFree(ranks_[r].flags_self);
        cudaFree(ranks_[r].step_seq);
        cudaFree(ranks_[r].argmax_keys_self);
        cudaFree(ranks_[r].bcast_self);
    }
    cudaSetDevice(orig_dev);
}

void Tp2Comm::set_peer_ws(__nv_bfloat16* r0_mix, __nv_bfloat16* r1_mix, float* r0_x, float* r1_x) {
    ranks_[0].mix_self = r0_mix;
    ranks_[0].mix_peer = r1_mix;
    ranks_[0].x_self   = r0_x;
    ranks_[0].x_peer   = r1_x;
    ranks_[1].mix_self = r1_mix;
    ranks_[1].mix_peer = r0_mix;
    ranks_[1].x_self   = r1_x;
    ranks_[1].x_peer   = r0_x;
}

void Tp2Comm::reset() {
    int orig_dev = 0;
    CUDA_CHECK(cudaGetDevice(&orig_dev));
    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK(cudaSetDevice(ranks_[r].device));
        CUDA_CHECK(cudaMemset(ranks_[r].flags_self, 0, kTp2MaxFlags * sizeof(std::uint32_t)));
        CUDA_CHECK(cudaMemset(ranks_[r].step_seq, 0, sizeof(std::uint32_t)));
        const std::size_t ll16_bytes = std::size_t(kTp2Ll16MaxT) * kTp2Ll16U64PerTok * sizeof(std::uint64_t);
        for (int s = 0; s < kTp2RingSlots; ++s) {
            CUDA_CHECK(cudaMemset(ranks_[r].ll16_self[s], 0, ll16_bytes));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaSetDevice(orig_dev));
}

void tp2_begin_step(const Tp2RankComm& comm, cudaStream_t stream) {
    tp2_begin_step_kernel<<<1, 1, 0, stream>>>(comm.step_seq);
    CUDA_CHECK(cudaGetLastError());
}

void tp2_barrier(const Tp2RankComm& comm, int flag_idx, cudaStream_t stream) {
    tp2_barrier_kernel<<<1, 32, 0, stream>>>(comm.flags_self, comm.flags_peer, comm.step_seq,
                                             flag_idx);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
bool use_tp2_ll16() {
    static const bool enabled = []() {
        const char* e = std::getenv("QWENGINE_TP2_LL16");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    return enabled;
}
}  // namespace

void tp2_allreduce_gr_write(const Tp2RankComm& comm, int ar_idx, int T, const float* inj,
                            float* X, cudaStream_t stream) {
    const int slot = ar_idx & (kTp2RingSlots - 1);
    if (T <= kTp2Ll16MaxT && use_tp2_ll16() && comm.ll16_self[slot] != nullptr) {
        tp2_fused_ar_gr_write_ll16_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
            comm.ar_self[slot], comm.ll16_self[slot], comm.ll16_peer[slot], comm.step_seq,
            ar_idx, inj, X);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool single_launch = (T <= 128);
    if (!single_launch) {
        tp2_barrier(comm, ar_idx, stream);
    }
    tp2_fused_ar_gr_write_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
        comm.ar_self[slot], comm.ar_peer[slot], comm.flags_self, comm.flags_peer, comm.step_seq,
        ar_idx, inj, X, single_launch);
    CUDA_CHECK(cudaGetLastError());
}

void tp2_allreduce_gr_write_norm(const Tp2RankComm& comm, int ar_idx, int T, const float* inj,
                                 float* X, const float* next_hc_norm,
                                 const __nv_bfloat16* next_inject, __nv_bfloat16* Xn,
                                 float* next_inj_out, cudaStream_t stream) {
    const int slot = ar_idx & (kTp2RingSlots - 1);
    if (T <= kTp2Ll16MaxT && use_tp2_ll16() && comm.ll16_self[slot] != nullptr) {
        if (next_inject != nullptr && next_inj_out != nullptr) {
            tp2_fused_ar_gr_write_norm_ll16_kernel<true><<<static_cast<unsigned>(T), 256, 0, stream>>>(
                comm.ar_self[slot], comm.ll16_self[slot], comm.ll16_peer[slot], comm.step_seq,
                ar_idx, inj, X, next_hc_norm, next_inject, Xn, next_inj_out);
        } else {
            tp2_fused_ar_gr_write_norm_ll16_kernel<false><<<static_cast<unsigned>(T), 256, 0, stream>>>(
                comm.ar_self[slot], comm.ll16_self[slot], comm.ll16_peer[slot], comm.step_seq,
                ar_idx, inj, X, next_hc_norm, nullptr, Xn, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool single_launch = (T <= 128);
    if (!single_launch) {
        tp2_barrier(comm, ar_idx, stream);
    }
    if (next_inject != nullptr && next_inj_out != nullptr) {
        tp2_fused_ar_gr_write_norm_kernel<true><<<static_cast<unsigned>(T), 256, 0, stream>>>(
            comm.ar_self[slot], comm.ar_peer[slot], comm.flags_self, comm.flags_peer, comm.step_seq,
            ar_idx, inj, X, next_hc_norm, next_inject, Xn, next_inj_out, single_launch);
    } else {
        tp2_fused_ar_gr_write_norm_kernel<false><<<static_cast<unsigned>(T), 256, 0, stream>>>(
            comm.ar_self[slot], comm.ar_peer[slot], comm.flags_self, comm.flags_peer, comm.step_seq,
            ar_idx, inj, X, next_hc_norm, nullptr, Xn, nullptr, single_launch);
    }
    CUDA_CHECK(cudaGetLastError());
}

void tp2_allreduce_bf16_ll16(const Tp2RankComm& comm, int ar_idx, int T, __nv_bfloat16* dst,
                             cudaStream_t stream) {
    const int slot = ar_idx & (kTp2RingSlots - 1);
    tp2_allreduce_bf16_ll16_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
        comm.ar_self[slot], comm.ll16_self[slot], comm.ll16_peer[slot], comm.step_seq, ar_idx,
        dst);
    CUDA_CHECK(cudaGetLastError());
}

void tp2_allreduce_f32(const Tp2RankComm& comm, int ar_idx, int T, float* dst, cudaStream_t stream) {
    const int slot = ar_idx & (kTp2RingSlots - 1);
    const bool single_launch = (T <= 128);
    if (!single_launch) {
        tp2_barrier(comm, ar_idx, stream);
    }
    tp2_allreduce_f32_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
        comm.ar_self[slot], comm.ar_peer[slot], comm.flags_self, comm.flags_peer, comm.step_seq,
        ar_idx, dst, single_launch);
    CUDA_CHECK(cudaGetLastError());
}

void tp2_gather_logits_half(const Tp2RankComm& comm, int flag_idx, int T, int local_vocab,
                            int full_vocab, const float* local_logits, float* rank0_full_logits,
                            cudaStream_t stream) {
    const int blocks = std::min(256, (T * (local_vocab / 4) + 255) / 256);
    if (comm.rank == 1) {
        tp2_scatter_logits_half_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            local_logits, rank0_full_logits, T, local_vocab, full_vocab, local_vocab);
        tp2_signal_only_kernel<<<1, 32, 0, stream>>>(comm.flags_peer, comm.step_seq, flag_idx);
    } else {
        tp2_scatter_logits_half_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            local_logits, rank0_full_logits, T, local_vocab, full_vocab, 0);
        tp2_wait_only_kernel<<<1, 32, 0, stream>>>(comm.flags_self, comm.step_seq, flag_idx);
    }
    CUDA_CHECK(cudaGetLastError());
}

void tp2_bcast_i32(const Tp2RankComm& comm, int flag_idx, int n_words, const std::int32_t* src_r0,
                   std::int32_t* dst_r1, cudaStream_t stream) {
    if (comm.rank == 0) {
        tp2_bcast_send_kernel<<<1, 128, 0, stream>>>(src_r0, comm.bcast_peer, n_words,
                                                     comm.flags_peer, comm.step_seq, flag_idx);
    } else {
        tp2_bcast_recv_kernel<<<1, 128, 0, stream>>>(comm.bcast_self, dst_r1, n_words,
                                                     comm.flags_self, comm.step_seq, flag_idx);
    }
    CUDA_CHECK(cudaGetLastError());
}


namespace {

__device__ __forceinline__ unsigned long long tp2_block_max_key_256(unsigned long long key) {
    __shared__ unsigned long long smem[8];
    const int lane = int(threadIdx.x & 31);
    const int warp = int(threadIdx.x >> 5);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_xor_sync(0xffffffffu, key, off);
        if (o > key) key = o;
    }
    if (lane == 0) smem[warp] = key;
    __syncthreads();
    if (warp == 0) {
        unsigned long long v = lane < 8 ? smem[lane] : 0ull;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, off);
            if (o > v) v = o;
        }
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

__global__ __launch_bounds__(256) void tp2_sharded_argmax_kernel(
    const float* __restrict__ local_logits, int T, int local_vocab, int rank,
    std::int32_t* __restrict__ bcast_self, std::int32_t* __restrict__ bcast_peer,
    std::uint32_t* __restrict__ flags_self, std::uint32_t* __restrict__ flags_peer,
    const std::uint32_t* __restrict__ step_seq_ptr, int flag_idx,
    std::int32_t* __restrict__ out_targets_r0) {
    const int col    = int(blockIdx.y);
    const int bx     = int(blockIdx.x);
    const int gx     = int(gridDim.x);
    const int id_off = rank * local_vocab;
    const float* row = local_logits + std::size_t(col) * local_vocab;

    const int vec_n  = local_vocab >> 2;
    const auto* row4 = reinterpret_cast<const float4*>(row);
    const int stride = gx * 256;
    int i            = bx * 256 + int(threadIdx.x);
    float best_v     = -3.402823466e+38f;
    int best_i       = INT_MAX;
    if (i < vec_n) {
        const float4 v = row4[i];
        const int base = (i << 2) + id_off;
        best_v = v.x; best_i = base;
        if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3; }
        for (i += stride; i < vec_n; i += stride) {
            const float4 u = row4[i];
            const int b = (i << 2) + id_off;
            if (u.x > best_v) { best_v = u.x; best_i = b; }
            if (u.y > best_v) { best_v = u.y; best_i = b + 1; }
            if (u.z > best_v) { best_v = u.z; best_i = b + 2; }
            if (u.w > best_v) { best_v = u.w; best_i = b + 3; }
        }
    }
    if (bx == 0) {
        const int tail = (vec_n << 2) + int(threadIdx.x);
        if (tail < local_vocab) {
            const float vt = row[tail];
            if (vt > best_v || best_i == INT_MAX) { best_v = vt; best_i = tail + id_off; }
        }
    }
    const unsigned long long best = tp2_block_max_key_256(score_id_order_key(best_v, best_i));
    if (threadIdx.x != 0) return;

    auto* peer_keys  = reinterpret_cast<unsigned long long*>(bcast_peer + 256);
    auto* recv_keys  = reinterpret_cast<unsigned long long*>(bcast_self + 256);
    auto* local_keys = reinterpret_cast<unsigned long long*>(bcast_self + 768);
    auto* saved_r0   = reinterpret_cast<unsigned long long*>(bcast_self + 1280);
    auto* row_done   = reinterpret_cast<unsigned int*>(bcast_self + 1792);
    auto* all_done   = reinterpret_cast<unsigned int*>(bcast_self + 2048);

    atomicMax(&local_keys[col], best);
    __threadfence();
    if (atomicAdd(&row_done[col], 1u) + 1u == static_cast<unsigned int>(gx)) {
        const unsigned long long win = atomicExch(&local_keys[col], 0ull);
        row_done[col] = 0u;
        if (rank == 1) {
            asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(peer_keys + col), "l"(win) : "memory");
            if (atomicAdd(all_done, 1u) + 1u == static_cast<unsigned int>(T)) {
                *all_done = 0u;
                __threadfence_system();
                const std::uint32_t seq = *step_seq_ptr;
                st_release_sys_u32(flags_peer + flag_idx, seq);
            }
        } else {
            asm volatile("st.release.gpu.global.u64 [%0], %1;" : : "l"(saved_r0 + col), "l"(win) : "memory");
            if (atomicAdd(all_done, 1u) + 1u == static_cast<unsigned int>(T)) {
                *all_done = 0u;
                const std::uint32_t seq = *step_seq_ptr;
                while (ld_acquire_sys_u32(flags_self + flag_idx) < seq) {
                }
                for (int t = 0; t < T; ++t) {
                    unsigned long long k0, k1;
                    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(k0) : "l"(saved_r0 + t) : "memory");
                    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(k1) : "l"(recv_keys + t) : "memory");
                    out_targets_r0[t] = id_from_order_key(k0 >= k1 ? k0 : k1);
                }
            }
        }
    }
}

}  // namespace

void tp2_sharded_argmax_reduce(const Tp2RankComm& comm, int flag_idx, int T, int local_vocab,
                               const float* local_logits, std::int32_t* out_targets_r0,
                               cudaStream_t stream) {
    const int blocks_x = std::clamp(82 / std::max(1, T), 8, 32);
    const dim3 grid(static_cast<unsigned>(blocks_x), static_cast<unsigned>(T));
    tp2_sharded_argmax_kernel<<<grid, 256, 0, stream>>>(
        local_logits, T, local_vocab, comm.rank, comm.bcast_self, comm.bcast_peer, comm.flags_self,
        comm.flags_peer, comm.step_seq, flag_idx, out_targets_r0);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ __launch_bounds__(256) void tp2_copy_u4_p2p_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst, std::size_t n_u4) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x; i < n_u4;
         i += stride) {
        dst[i] = src[i];
    }
}

__global__ __launch_bounds__(256) void tp2_zero_u64_kernel(std::uint64_t* __restrict__ dst, int T) {
    for (int i = static_cast<int>(threadIdx.x); i < T; i += 256) dst[i] = 0ull;
}

__global__ __launch_bounds__(256) void tp2_sharded_argmax_keys_reduce_kernel(
    const std::uint64_t* __restrict__ keys_self, const std::uint64_t* __restrict__ keys_peer,
    int T, int local_vocab, int rank, std::uint32_t* __restrict__ flags_self,
    std::uint32_t* __restrict__ flags_peer, const std::uint32_t* __restrict__ step_seq,
    int flag_idx, std::int32_t* __restrict__ out_targets_r0) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        const std::uint32_t seq = *step_seq;
        st_release_sys_u32(flags_peer + flag_idx, seq);
        while (ld_acquire_sys_u32(flags_self + flag_idx) < seq) {
        }
    }
    __syncthreads();
    if (rank == 0 && out_targets_r0 != nullptr) {
        for (int t = static_cast<int>(threadIdx.x); t < T; t += 256) {
            std::uint64_t k0 = 0, k1 = 0;
            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(k0) : "l"(keys_self + t) : "memory");
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(k1) : "l"(keys_peer + t) : "memory");
            const std::uint32_t v0 = static_cast<std::uint32_t>(k0 >> 32);
            const std::uint32_t v1 = static_cast<std::uint32_t>(k1 >> 32);
            const std::int32_t i0  = static_cast<std::int32_t>(0xffffffffu - static_cast<std::uint32_t>(k0));
            const std::int32_t i1  = static_cast<std::int32_t>(0xffffffffu - static_cast<std::uint32_t>(k1));
            out_targets_r0[t]      = (v1 > v0) ? (local_vocab + i1) : i0;
        }
    }
}

__global__ __launch_bounds__(256) void tp2_rs_gr_write_kernel(
    const __nv_bfloat16* __restrict__ ar_self, const __nv_bfloat16* __restrict__ ar_peer,
    std::uint32_t* __restrict__ flags_self, std::uint32_t* __restrict__ flags_peer,
    const std::uint32_t* __restrict__ step_seq, int flag_idx, int t_off,
    const float* __restrict__ inj_half, float* __restrict__ X_half, bool do_barrier) {
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int d0  = tid * 8;
    const int ts  = t_off + b;

    if (do_barrier && tid == 0 && b == 0) {
        st_release_sys_u32(flags_peer + flag_idx, *step_seq);
    }

    const __nv_bfloat16* ps = ar_self + static_cast<std::size_t>(ts) * kH + d0;
    const uint4 a_raw       = *reinterpret_cast<const uint4*>(ps);
    const float4 iv   = *reinterpret_cast<const float4*>(inj_half + static_cast<std::size_t>(b) * 4);
    const float is[4] = {iv.x, iv.y, iv.z, iv.w};
    float* xb         = X_half + static_cast<std::size_t>(b) * kWidth + d0;

    if (do_barrier) {
        if (tid == 0) {
            const std::uint32_t seq = *step_seq;
            while (ld_relaxed_sys_u32(flags_self + flag_idx) < seq) {
                __nanosleep(16);
            }
            (void)ld_acquire_sys_u32(flags_self + flag_idx);
        }
        __syncthreads();
    }

    const __nv_bfloat16* pp = ar_peer + static_cast<std::size_t>(ts) * kH + d0;
    float a[8], b_v[8];
    unpack_bf16x8(a_raw, a);
    unpack_bf16x8(ld_cg_u4(pp), b_v);
    const float y[8] = {a[0] + b_v[0], a[1] + b_v[1], a[2] + b_v[2], a[3] + b_v[3],
                        a[4] + b_v[4], a[5] + b_v[5], a[6] + b_v[6], a[7] + b_v[7]};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* xp = xb + s * kH;
        float4 x0 = *reinterpret_cast<float4*>(xp);
        float4 x1 = *reinterpret_cast<float4*>(xp + 4);
        const float w = is[s];
        *reinterpret_cast<float4*>(xp) = make_float4(fmaf(w, y[0], x0.x), fmaf(w, y[1], x0.y),
                                                     fmaf(w, y[2], x0.z), fmaf(w, y[3], x0.w));
        *reinterpret_cast<float4*>(xp + 4) = make_float4(fmaf(w, y[4], x1.x), fmaf(w, y[5], x1.y),
                                                         fmaf(w, y[6], x1.z), fmaf(w, y[7], x1.w));
    }
}

__device__ __forceinline__ std::uint32_t pack_s8x4_tp2(float a, float b, float c, float d,
                                                       float inv) {
    auto enc = [inv](float v) -> std::uint32_t {
        int q = __float2int_rn(v * inv);
        q     = q > 127 ? 127 : (q < -127 ? -127 : q);
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
    };
    return enc(a) | (enc(b) << 8) | (enc(c) << 16) | (enc(d) << 24);
}

template <bool EmitA8>
__global__ __launch_bounds__(256) void tp2_rs_gr_write_norm_kernel(
    const __nv_bfloat16* __restrict__ ar_self, const __nv_bfloat16* __restrict__ ar_peer,
    std::uint32_t* __restrict__ flags_self, std::uint32_t* __restrict__ flags_peer,
    const std::uint32_t* __restrict__ step_seq, int flag_idx, int t_off,
    const float* __restrict__ inj_half, float* __restrict__ X_half,
    const float* __restrict__ next_hc_norm, const __nv_bfloat16* __restrict__ next_inject,
    __nv_bfloat16* __restrict__ Xn_half, float* __restrict__ next_inj_half, bool do_barrier,
    std::uint8_t* __restrict__ a8_codes, float* __restrict__ a8_scales) {
    __shared__ float s_sum[4][8];
    __shared__ float s_inj[4][8];
    __shared__ float s_amax[8];
    __shared__ float s_scale;

    const int b    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0   = tid * 8;
    const int ts   = t_off + b;

    if (do_barrier && tid == 0 && b == 0) {
        st_release_sys_u32(flags_peer + flag_idx, *step_seq);
    }

    const __nv_bfloat16* ps = ar_self + static_cast<std::size_t>(ts) * kH + d0;
    const uint4 a_raw       = *reinterpret_cast<const uint4*>(ps);
    const float4 iv   = *reinterpret_cast<const float4*>(inj_half + static_cast<std::size_t>(b) * 4);
    const float is[4] = {iv.x, iv.y, iv.z, iv.w};
    float* xb         = X_half + static_cast<std::size_t>(b) * kWidth + d0;
    float4 x0_s[kStreams], x1_s[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* xp = xb + s * kH;
        x0_s[s]   = *reinterpret_cast<float4*>(xp);
        x1_s[s]   = *reinterpret_cast<float4*>(xp + 4);
    }

    if (do_barrier) {
        if (tid == 0) {
            const std::uint32_t seq = *step_seq;
            while (ld_relaxed_sys_u32(flags_self + flag_idx) < seq) {
                __nanosleep(16);
            }
            (void)ld_acquire_sys_u32(flags_self + flag_idx);
        }
        __syncthreads();
    }

    const __nv_bfloat16* pp = ar_peer + static_cast<std::size_t>(ts) * kH + d0;
    float a[8], b_v[8];
    unpack_bf16x8(a_raw, a);
    unpack_bf16x8(ld_cg_u4(pp), b_v);
    const float y[8] = {a[0] + b_v[0], a[1] + b_v[1], a[2] + b_v[2], a[3] + b_v[3],
                        a[4] + b_v[4], a[5] + b_v[5], a[6] + b_v[6], a[7] + b_v[7]};

    float xv[4][8];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* xp       = xb + s * kH;
        const float4 x0 = x0_s[s];
        const float4 x1 = x1_s[s];
        const float w   = is[s];
        xv[s][0]        = fmaf(w, y[0], x0.x);
        xv[s][1]        = fmaf(w, y[1], x0.y);
        xv[s][2]        = fmaf(w, y[2], x0.z);
        xv[s][3]        = fmaf(w, y[3], x0.w);
        xv[s][4]        = fmaf(w, y[4], x1.x);
        xv[s][5]        = fmaf(w, y[5], x1.y);
        xv[s][6]        = fmaf(w, y[6], x1.z);
        xv[s][7]        = fmaf(w, y[7], x1.w);
        *reinterpret_cast<float4*>(xp)     = make_float4(xv[s][0], xv[s][1], xv[s][2], xv[s][3]);
        *reinterpret_cast<float4*>(xp + 4) = make_float4(xv[s][4], xv[s][5], xv[s][6], xv[s][7]);
    }
    float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
#pragma unroll
        for (int j = 0; j < 8; ++j) ss[s] = fmaf(xv[s][j], xv[s][j], ss[s]);
    }
    const float ss_red = warp_sum4(ss[0], ss[1], ss[2], ss[3], lane);
    if ((lane & 7) == 0) s_sum[lane >> 3][warp] = ss_red;
    __syncthreads();

    if (warp == 0 && lane < kStreams) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += s_sum[lane][w];
        s_sum[lane][0] = rsqrtf(v * (1.0f / float(kH)) + kEps);
    }
    __syncthreads();
    const float rs[4] = {s_sum[0][0], s_sum[1][0], s_sum[2][0], s_sum[3][0]};

    __nv_bfloat16* xnb = Xn_half + static_cast<std::size_t>(b) * kWidth + d0;
    float inj_acc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    float amax         = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float* np   = next_hc_norm + s * kH + d0;
        const float4 n0   = *reinterpret_cast<const float4*>(np);
        const float4 n1   = *reinterpret_cast<const float4*>(np + 4);
        const float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
        __nv_bfloat16 bv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            bv[j] = __float2bfloat16_rn(xv[s][j] * rs[s] * nw[j]);
        }
        *reinterpret_cast<uint4*>(xnb + s * kH) = *reinterpret_cast<const uint4*>(bv);

        if (next_inject != nullptr && next_inj_half != nullptr) {
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const uint4 iw = *reinterpret_cast<const uint4*>(
                    next_inject + static_cast<std::size_t>(r) * kWidth + s * kH + d0);
                const auto* ib = reinterpret_cast<const __nv_bfloat16*>(&iw);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    inj_acc[r] = fmaf(__bfloat162float(ib[j]), __bfloat162float(bv[j]), inj_acc[r]);
                }
            }
        }
        if constexpr (EmitA8) {
#pragma unroll
            for (int j = 0; j < 8; ++j) xv[s][j] = __bfloat162float(bv[j]);
            h64_inplace<8>(xv[s], lane);
#pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(xv[s][j]));
        }
    }

    const bool do_inj = (next_inject != nullptr && next_inj_half != nullptr);
    if (do_inj) {
#pragma unroll
        for (int r = 0; r < kStreams; ++r) {
            float v = inj_acc[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) s_inj[r][warp] = v;
        }
    }
    if constexpr (EmitA8) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) s_amax[warp] = amax;
    }
    if (do_inj || EmitA8) {
        __syncthreads();
        if (do_inj && warp == 0 && lane < kStreams) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) v += s_inj[lane][w];
            next_inj_half[static_cast<std::size_t>(b) * 4 + lane] =
                2.0f / (1.0f + __expf(-v * 0.25f));
        }
        if constexpr (EmitA8) {
            if (warp == 0) {
                float m = lane < 8 ? s_amax[lane] : 0.0f;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
                if (lane == 0) s_scale = m > 0.0f ? (m * (1.0f / 127.0f)) : 0.0f;
            }
            __syncthreads();
            const float scale = s_scale;
            const float inv   = scale > 0.0f ? (1.0f / scale) : 0.0f;
            std::uint8_t* cb  = a8_codes + static_cast<std::size_t>(b) * kWidth + d0;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const uint2 packed = make_uint2(
                    pack_s8x4_tp2(xv[s][0], xv[s][1], xv[s][2], xv[s][3], inv),
                    pack_s8x4_tp2(xv[s][4], xv[s][5], xv[s][6], xv[s][7], inv));
                *reinterpret_cast<uint2*>(cb + s * kH) = packed;
            }
            if (tid == 0) a8_scales[b] = scale;
        }
    }
}

}  // namespace

void tp2_allgather_mix_bf16(const Tp2RankComm& comm, int flag_idx, int T, cudaStream_t stream) {
    const int T_half         = T >> 1;
    const int t_off          = comm.rank * T_half;
    const std::size_t n_u4   = static_cast<std::size_t>(T_half) * (kH / 8);
    const auto* src          = reinterpret_cast<const uint4*>(comm.mix_self + static_cast<std::size_t>(t_off) * kH);
    auto* dst                = reinterpret_cast<uint4*>(comm.mix_peer + static_cast<std::size_t>(t_off) * kH);
    const unsigned blocks = static_cast<unsigned>(std::min<std::size_t>(256, (n_u4 + 255) / 256));
    tp2_copy_u4_p2p_kernel<<<blocks, 256, 0, stream>>>(src, dst, n_u4);
    CUDA_CHECK(cudaGetLastError());
    tp2_barrier(comm, flag_idx, stream);
}

void tp2_reduce_scatter_gr_write_norm(const Tp2RankComm& comm, int ar_idx, int T,
                                      const float* inj_half, float* X_half,
                                      const float* next_hc_norm, const __nv_bfloat16* next_inject,
                                      __nv_bfloat16* Xn_half, float* next_inj_half,
                                      cudaStream_t stream, bool local_peer_inbox,
                                      std::uint8_t* a8_codes, float* a8_scales) {
    const int slot           = ar_idx & (kTp2RingSlots - 1);
    const int T_half         = T >> 1;
    const int t_off          = comm.rank * T_half;
    const bool single_launch = (T_half <= 256);
    if (!single_launch) {
        tp2_barrier(comm, ar_idx, stream);
    }
    const __nv_bfloat16* a_ptr = local_peer_inbox ? (comm.ar_self[slot] + static_cast<std::size_t>(t_off) * kH)
                                                  : comm.ar_self[slot];
    const __nv_bfloat16* b_ptr = local_peer_inbox ? (comm.ar_self[slot] + static_cast<std::size_t>((1 - comm.rank) * T_half) * kH)
                                                  : comm.ar_peer[slot];
    const int eff_off  = local_peer_inbox ? 0 : t_off;
    if (a8_codes != nullptr && a8_scales != nullptr) {
        tp2_rs_gr_write_norm_kernel<true><<<static_cast<unsigned>(T_half), 256, 0, stream>>>(
            a_ptr, b_ptr, comm.flags_self, comm.flags_peer, comm.step_seq,
            ar_idx, eff_off, inj_half, X_half, next_hc_norm, next_inject, Xn_half, next_inj_half,
            single_launch, a8_codes, a8_scales);
    } else {
        tp2_rs_gr_write_norm_kernel<false><<<static_cast<unsigned>(T_half), 256, 0, stream>>>(
            a_ptr, b_ptr, comm.flags_self, comm.flags_peer, comm.step_seq,
            ar_idx, eff_off, inj_half, X_half, next_hc_norm, next_inject, Xn_half, next_inj_half,
            single_launch, nullptr, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

void tp2_reduce_scatter_gr_write(const Tp2RankComm& comm, int ar_idx, int T,
                                 const float* inj_half, float* X_half, cudaStream_t stream,
                                 bool local_peer_inbox) {
    const int slot           = ar_idx & (kTp2RingSlots - 1);
    const int T_half         = T >> 1;
    const int t_off          = comm.rank * T_half;
    const bool single_launch = (T_half <= 256);
    if (!single_launch) {
        tp2_barrier(comm, ar_idx, stream);
    }
    const __nv_bfloat16* a_ptr = local_peer_inbox ? (comm.ar_self[slot] + static_cast<std::size_t>(t_off) * kH)
                                                  : comm.ar_self[slot];
    const __nv_bfloat16* b_ptr = local_peer_inbox ? (comm.ar_self[slot] + static_cast<std::size_t>((1 - comm.rank) * T_half) * kH)
                                                  : comm.ar_peer[slot];
    const int eff_off  = local_peer_inbox ? 0 : t_off;
    tp2_rs_gr_write_kernel<<<static_cast<unsigned>(T_half), 256, 0, stream>>>(
        a_ptr, b_ptr, comm.flags_self, comm.flags_peer, comm.step_seq,
        ar_idx, eff_off, inj_half, X_half, single_launch);
    CUDA_CHECK(cudaGetLastError());
}

void tp2_allgather_x_f32(const Tp2RankComm& comm, int flag_idx, int T, cudaStream_t stream) {
    const int T_half       = T >> 1;
    const int t_off        = comm.rank * T_half;
    const std::size_t n_u4 = static_cast<std::size_t>(T_half) * (kWidth / 4);
    const auto* src        = reinterpret_cast<const uint4*>(comm.x_self + static_cast<std::size_t>(t_off) * kWidth);
    auto* dst              = reinterpret_cast<uint4*>(comm.x_peer + static_cast<std::size_t>(t_off) * kWidth);
    const unsigned blocks  = static_cast<unsigned>(std::min<std::size_t>(256, (n_u4 + 255) / 256));
    tp2_copy_u4_p2p_kernel<<<blocks, 256, 0, stream>>>(src, dst, n_u4);
    CUDA_CHECK(cudaGetLastError());
    tp2_barrier(comm, flag_idx, stream);
}

void tp2_gather_x_last_row_f32(const Tp2RankComm& comm, int flag_idx, int T, cudaStream_t stream) {
    if (comm.rank == 1) {
        const std::size_t n_u4 = kWidth / 4;  // 2048 uint4 = 32 KB (one row)
        const std::size_t off  = static_cast<std::size_t>(T - 1) * kWidth;
        const auto* src        = reinterpret_cast<const uint4*>(comm.x_self + off);
        auto* dst              = reinterpret_cast<uint4*>(comm.x_peer + off);
        const unsigned blocks  = static_cast<unsigned>((n_u4 + 255) / 256);
        tp2_copy_u4_p2p_kernel<<<blocks, 256, 0, stream>>>(src, dst, n_u4);
        CUDA_CHECK(cudaGetLastError());
    }
    tp2_barrier(comm, flag_idx, stream);
}

void tp2_sharded_argmax_keys_init(const Tp2RankComm& comm, int T, cudaStream_t stream) {
    tp2_zero_u64_kernel<<<1, 256, 0, stream>>>(comm.argmax_keys_self, T);
    CUDA_CHECK(cudaGetLastError());
}

void tp2_sharded_argmax_keys_reduce(const Tp2RankComm& comm, int flag_idx, int T, int local_vocab,
                                    std::int32_t* out_targets_r0, cudaStream_t stream) {
    tp2_sharded_argmax_keys_reduce_kernel<<<1, 256, 0, stream>>>(
        comm.argmax_keys_self, comm.argmax_keys_peer, T, local_vocab, comm.rank, comm.flags_self,
        comm.flags_peer, comm.step_seq, flag_idx, out_targets_r0);
    CUDA_CHECK(cudaGetLastError());
}

// -----------------------------------------------------------------------------
// D3 Context-Parallel (CP2) layer wait & multi-segment P2P push
namespace {

__global__ void tp2_cp_wait_layer_kernel(const std::uint32_t* __restrict__ flags_self,
                                         int flag_idx, std::uint32_t target_seq) {
    if (threadIdx.x == 0) {
        while (ld_relaxed_sys_u32(flags_self + flag_idx) < target_seq) {
            __nanosleep(16);
        }
        (void)ld_acquire_sys_u32(flags_self + flag_idx);
    }
}

__global__ void tp2_cp_copy_segs_kernel(const __grid_constant__ CpLayerPushDesc desc) {
    const std::size_t tid    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (int s = 0; s < desc.nsegs; ++s) {
        const auto& seg = desc.segs[s];
        const std::size_t n16 = seg.bytes >> 4;
        const auto* src16 = reinterpret_cast<const uint4*>(seg.src);
        auto* dst16       = reinterpret_cast<uint4*>(seg.dst);
        for (std::size_t i = tid; i < n16; i += stride) {
            dst16[i] = ld_cg_u4(src16 + i);
        }
        const std::size_t rem_off = n16 << 4;
        if (rem_off < seg.bytes) {
            const auto* sb = reinterpret_cast<const std::uint8_t*>(seg.src) + rem_off;
            auto* db       = reinterpret_cast<std::uint8_t*>(seg.dst) + rem_off;
            const std::size_t rem = seg.bytes - rem_off;
            for (std::size_t i = tid; i < rem; i += stride) {
                db[i] = sb[i];
            }
        }
    }
}

__global__ void tp2_cp_signal_layer_kernel(std::uint32_t* __restrict__ flags_peer,
                                           int flag_idx, std::uint32_t seq) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        st_release_sys_u32(flags_peer + flag_idx, seq);
    }
}

}  // namespace

void tp2_cp_wait_layer(const Tp2RankComm& comm, int layer, std::uint32_t seq, cudaStream_t stream) {
    tp2_cp_wait_layer_kernel<<<1, 1, 0, stream>>>(comm.flags_self, kTp2CpFlagBase + layer, seq);
    CUDA_CHECK(cudaGetLastError());
}

void tp2_cp_push_layer(const Tp2RankComm& comm, int layer, std::uint32_t seq,
                       const CpLayerPushDesc& desc, cudaStream_t stream) {
    if (desc.nsegs > 0) {
        tp2_cp_copy_segs_kernel<<<16, 512, 0, stream>>>(desc);
        CUDA_CHECK(cudaGetLastError());
    }
    tp2_cp_signal_layer_kernel<<<1, 1, 0, stream>>>(comm.flags_peer, kTp2CpFlagBase + layer, seq);
    CUDA_CHECK(cudaGetLastError());
}

void tp2_cp_local_add_gr_write_norm(const __nv_bfloat16* a, const __nv_bfloat16* b, int T,
                                    const float* inj, float* X,
                                    const float* next_hc_norm, const __nv_bfloat16* next_inject,
                                    __nv_bfloat16* Xn, float* next_inj, cudaStream_t stream,
                                    std::uint8_t* a8_codes, float* a8_scales) {
    if (T <= 0) return;
    if (a8_codes != nullptr && a8_scales != nullptr) {
        tp2_rs_gr_write_norm_kernel<true><<<static_cast<unsigned>(T), 256, 0, stream>>>(
            a, b, nullptr, nullptr, nullptr, 0, 0, inj, X, next_hc_norm, next_inject,
            Xn, next_inj, /*do_barrier=*/false, a8_codes, a8_scales);
    } else {
        tp2_rs_gr_write_norm_kernel<false><<<static_cast<unsigned>(T), 256, 0, stream>>>(
            a, b, nullptr, nullptr, nullptr, 0, 0, inj, X, next_hc_norm, next_inject,
            Xn, next_inj, /*do_barrier=*/false, nullptr, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
