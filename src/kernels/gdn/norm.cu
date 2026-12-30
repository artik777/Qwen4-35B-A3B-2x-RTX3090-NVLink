// Gating launcher (modified for qwengine from cinference:src/ops/launcher/gdn_gating.cu @ 383e5db,
// see NOTICE) and the new gated output norm.

#include "kernels/gdn/gating.cuh"
#include "kernels/gdn/gdn.h"

#include "core/device.h"
#include "kernels/common/bf16_vector.cuh"
#include "kernels/common/hadamard.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

constexpr int kDecodeNormWarps  = 2;
constexpr int kPrefillNormWarps = 8;

// One warp per (token, value head); each lane owns 4 consecutive dims. Programmatic dependent
// (pdl.cuh): the weight loads before pdl_wait(), core and z after it.
template <int NormWarps, bool ApplyH64 = false>
__global__ void __launch_bounds__(NormWarps * kWarpSize)
    gdn_out_norm_kernel(const __nv_bfloat16* __restrict__ core, const __nv_bfloat16* __restrict__ z,
                        std::int64_t z_ld, const float* __restrict__ w,
                        __nv_bfloat16* __restrict__ out, std::int64_t rows) {
    pdl_trigger();
    const int lane         = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * NormWarps + threadIdx.x / kWarpSize;
    if (row >= rows) { return; }
    const std::int64_t t = row / gdn_dims::kValueHeads;
    const std::int64_t h = row - t * gdn_dims::kValueHeads;
    const int d          = lane * 4;

    const std::int64_t core_offset = t * gdn_dims::kValueDim + h * gdn_dims::kHeadDim + d;
    const float4 weight            = load_vec<float4>(w + d);
    pdl_wait();
    Bf16x4Pack c_pack, z_pack;
    if constexpr (NormWarps == kPrefillNormWarps) {
        const std::uint64_t pol = l2::policy<l2::Evict::first>();
        const uint2 cr = l2::ld_stream_u2<l2::Evict::first>(pdl_coherent(core) + core_offset, pol);
        const uint2 zr = l2::ld_stream_u2<l2::Evict::first>(
            pdl_coherent(z) + t * z_ld + h * gdn_dims::kHeadDim + d, pol);
        c_pack = *reinterpret_cast<const Bf16x4Pack*>(&cr);
        z_pack = *reinterpret_cast<const Bf16x4Pack*>(&zr);
    } else {
        c_pack = load_vec<Bf16x4Pack>(pdl_coherent(core) + core_offset);
        z_pack = load_vec<Bf16x4Pack>(pdl_coherent(z) + t * z_ld + h * gdn_dims::kHeadDim + d);
    }
    const float2 c01 = __bfloat1622float2(c_pack.pair[0]);
    const float2 c23 = __bfloat1622float2(c_pack.pair[1]);
    const float2 z01 = __bfloat1622float2(z_pack.pair[0]);
    const float2 z23 = __bfloat1622float2(z_pack.pair[1]);

    float sum = c01.x * c01.x;
    sum       = fmaf(c01.y, c01.y, sum);
    sum       = fmaf(c23.x, c23.x, sum);
    sum       = fmaf(c23.y, c23.y, sum);
    sum       = warp_sum(sum);
    const float inv = rsqrtf(sum * (1.0f / gdn_dims::kHeadDim) + 1.0e-6f);

    const auto gated = [&](float c, float wd, float zv) {
        const float n = __bfloat162float(__float2bfloat16_rn(c * inv));
        return n * wd * sigmoid(zv);
    };
    float v[4] = {gated(c01.x, weight.x, z01.x), gated(c01.y, weight.y, z01.y),
                  gated(c23.x, weight.z, z23.x), gated(c23.y, weight.w, z23.y)};
    if constexpr (ApplyH64) {
        v[0] = __bfloat162float(__float2bfloat16_rn(v[0]));
        v[1] = __bfloat162float(__float2bfloat16_rn(v[1]));
        v[2] = __bfloat162float(__float2bfloat16_rn(v[2]));
        v[3] = __bfloat162float(__float2bfloat16_rn(v[3]));
        h64_inplace<4>(v, lane);
    }
    Bf16x4Pack result;
    result.pair[0] = __floats2bfloat162_rn(v[0], v[1]);
    result.pair[1] = __floats2bfloat162_rn(v[2], v[3]);
    store_vec(out + core_offset, result);
}

__device__ __forceinline__ std::uint32_t gdn_pack_s8x4(float a, float b, float c, float d,
                                                       float inv) {
    auto enc = [inv](float x) -> std::uint32_t {
        int q = __float2int_rn(x * inv);
        q     = q > 127 ? 127 : (q < -127 ? -127 : q);
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
    };
    return enc(a) | (enc(b) << 8) | (enc(c) << 16) | (enc(d) << 24);
}

// 1 CTA (256 threads = 8 warps) per token: each warp processes kValueHeads/8 heads (4 heads in TP2),
// computes RMSNorm + gate + H64 in-register, reduces per-token amax across 8 warps, and writes
// packed INT8 codes directly into linear_ws a8.codes (0 BF16 HBM writes/reads!).
__global__ __launch_bounds__(256, 4) void gdn_out_norm_a8_kernel(
    const __nv_bfloat16* __restrict__ core, const __nv_bfloat16* __restrict__ z,
    std::int64_t z_ld, const float* __restrict__ w, std::uint8_t* __restrict__ a8_codes,
    float* __restrict__ a8_scales) {
    static_assert((gdn_dims::kValueHeads % 8) == 0);
    constexpr int kHeadsPerWarp = gdn_dims::kValueHeads / 8;
    __shared__ float s_wmax[8];
    __shared__ float s_scale;

    const std::int64_t t = static_cast<std::int64_t>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int d          = lane * 4;
    const float4 weight  = load_vec<float4>(w + d);
    const std::uint64_t pol = l2::policy<l2::Evict::first>();

    float v[kHeadsPerWarp][4];
    float amax = 0.0f;
#pragma unroll
    for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
        const std::int64_t h           = static_cast<std::int64_t>(warp * kHeadsPerWarp + hi);
        const std::int64_t core_offset = t * gdn_dims::kValueDim + h * gdn_dims::kHeadDim + d;
        const uint2 cr = l2::ld_stream_u2<l2::Evict::first>(core + core_offset, pol);
        const uint2 zr =
            l2::ld_stream_u2<l2::Evict::first>(z + t * z_ld + h * gdn_dims::kHeadDim + d, pol);
        const Bf16x4Pack c_pack = *reinterpret_cast<const Bf16x4Pack*>(&cr);
        const Bf16x4Pack z_pack = *reinterpret_cast<const Bf16x4Pack*>(&zr);
        const float2 c01        = __bfloat1622float2(c_pack.pair[0]);
        const float2 c23        = __bfloat1622float2(c_pack.pair[1]);
        const float2 z01        = __bfloat1622float2(z_pack.pair[0]);
        const float2 z23        = __bfloat1622float2(z_pack.pair[1]);

        float sum = c01.x * c01.x;
        sum       = fmaf(c01.y, c01.y, sum);
        sum       = fmaf(c23.x, c23.x, sum);
        sum       = fmaf(c23.y, c23.y, sum);
        sum       = warp_sum(sum);
        const float inv_rms = rsqrtf(sum * (1.0f / gdn_dims::kHeadDim) + 1.0e-6f);

        auto gated = [&](float c, float wd, float zv) {
            const float n = __bfloat162float(__float2bfloat16_rn(c * inv_rms));
            return __bfloat162float(__float2bfloat16_rn(n * wd * sigmoid(zv)));
        };
        v[hi][0] = gated(c01.x, weight.x, z01.x);
        v[hi][1] = gated(c01.y, weight.y, z01.y);
        v[hi][2] = gated(c23.x, weight.z, z23.x);
        v[hi][3] = gated(c23.y, weight.w, z23.y);
        h64_inplace<4>(v[hi], lane);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[hi][0]), fabsf(v[hi][1])),
                                 fmaxf(fabsf(v[hi][2]), fabsf(v[hi][3]))));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) s_wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = lane < 8 ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float sc = m > 0.0f ? (m * (1.0f / 127.0f)) : 0.0f;
            s_scale        = sc;
            a8_scales[t]   = sc;
        }
    }
    __syncthreads();
    const float inv_sc = s_scale > 0.0f ? (1.0f / s_scale) : 0.0f;
#pragma unroll
    for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
        const std::int64_t h           = static_cast<std::int64_t>(warp * kHeadsPerWarp + hi);
        const std::int64_t core_offset = t * gdn_dims::kValueDim + h * gdn_dims::kHeadDim + d;
        const std::uint32_t packed     = gdn_pack_s8x4(v[hi][0], v[hi][1], v[hi][2], v[hi][3], inv_sc);
        *reinterpret_cast<std::uint32_t*>(a8_codes + core_offset) = packed;
    }
}

} // namespace

void gdn_gating(const float* ab, const float* A_log, const float* dt_bias, float* g, float* beta,
                std::int32_t tokens, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_gating";
    require(aligned(ab, 4) && aligned(A_log, 4) && aligned(dt_bias, 4) && aligned(g, 4) &&
                aligned(beta, 4),
            kOp, "invalid tensor pointer");
    require(tokens >= 1, kOp, "tokens must be positive");
    constexpr int kThreads = 256;
    const std::int64_t n   = static_cast<std::int64_t>(tokens) * gdn_dims::kValueHeads;
    CUDA_CHECK(pdl_launch(gdn::gating_kernel, dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads)),
                          dim3(kThreads), 0, stream, ab, A_log, dt_bias, g, beta, n));
}

void gdn_out_norm(const __nv_bfloat16* core, const __nv_bfloat16* z, std::int32_t z_ld,
                  const float* w, __nv_bfloat16* out, std::int32_t tokens, cudaStream_t stream,
                  bool apply_h64) {
    constexpr const char* kOp = "gdn_out_norm";
    require(aligned(core, 8) && aligned(z, 8) && aligned(w, 16) && aligned(out, 8), kOp,
            "invalid tensor pointer");
    require(z_ld >= gdn_dims::kValueDim && z_ld % 4 == 0, kOp, "invalid z row stride");
    require(tokens >= 1, kOp, "tokens must be positive");
    const std::int64_t rows = static_cast<std::int64_t>(tokens) * gdn_dims::kValueHeads;
    if (tokens <= 16) {
        auto* fn = apply_h64 ? gdn_out_norm_kernel<kDecodeNormWarps, true>
                             : gdn_out_norm_kernel<kDecodeNormWarps, false>;
        CUDA_CHECK(pdl_launch(fn,
                              dim3(static_cast<unsigned>((rows + kDecodeNormWarps - 1) / kDecodeNormWarps)),
                              dim3(kDecodeNormWarps * kWarpSize), 0, stream, core, z, std::int64_t(z_ld), w, out, rows));
    } else if (apply_h64) {
        gdn_out_norm_kernel<kPrefillNormWarps, true><<<
            static_cast<unsigned>((rows + kPrefillNormWarps - 1) / kPrefillNormWarps),
            kPrefillNormWarps * kWarpSize, 0, stream>>>(core, z, std::int64_t(z_ld), w, out, rows);
        CUDA_CHECK(cudaGetLastError());
    } else {
        gdn_out_norm_kernel<kPrefillNormWarps, false><<<
            static_cast<unsigned>((rows + kPrefillNormWarps - 1) / kPrefillNormWarps),
            kPrefillNormWarps * kWarpSize, 0, stream>>>(core, z, std::int64_t(z_ld), w, out, rows);
        CUDA_CHECK(cudaGetLastError());
    }
}

void gdn_out_norm_a8(const __nv_bfloat16* core, const __nv_bfloat16* z, std::int32_t z_ld,
                     const float* w, std::uint8_t* a8_codes, float* a8_scales, std::int32_t tokens,
                     cudaStream_t stream) {
    constexpr const char* kOp = "gdn_out_norm_a8";
    require(aligned(core, 8) && aligned(z, 8) && aligned(w, 16) && aligned(a8_codes, 16) &&
                a8_scales != nullptr,
            kOp, "invalid tensor pointer");
    require(z_ld >= gdn_dims::kValueDim && z_ld % 4 == 0, kOp, "invalid z row stride");
    require(tokens >= 1, kOp, "tokens must be positive");
    gdn_out_norm_a8_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        core, z, std::int64_t(z_ld), w, a8_codes, a8_scales);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
