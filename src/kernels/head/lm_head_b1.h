#pragma once

// Wave 40: Two-stage 2-bit Binary Tensor-Core LM head (sm_86 mma.m16n8k256.b1.xor.popc, 1136 TOPS)
// with 2-plane activation packing (4 tokens per N=8 MMA tile -> T=1..32 in ONE single 61.1 MiB pass!)
// + exact GPU FP8 top-32 rescore -> packed argmax_keys [T].

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

inline constexpr int kHeadB1GridBlocks = 246;  // 3 waves x 82 SMs on RTX 3090
inline constexpr int kHeadB1BlockTopK  = 4;
inline constexpr int kHeadB1CandPerTok = kHeadB1GridBlocks * kHeadB1BlockTopK;  // 984 <= 1024
inline constexpr int kHeadB1MaxTokens  = 32;   // 8 N-tiles x 4 tokens/tile = 32 tokens in 1 pass!
// B-fragment workspace: up to 8 N-tiles x 8 k256-blocks x 32 lanes x 8 B = 16,384 B + 256 B scales.
inline constexpr std::size_t kHeadB1XPackBytes = 8 * 8 * 32 * sizeof(uint2) + 256;

struct LmHeadB1Weight {
    const uint4* planes   = nullptr;  // [N/16][K/256][2][32] prepacked m16n8k256 A-fragments
    const __half2* scales = nullptr;  // [N] (a0, a1) per-row residual scales
    std::int32_t n        = 0;        // vocab shard rows (multiple of 16)
    std::int32_t k        = 0;        // hidden dim (2048, multiple of 256)
};

[[nodiscard]] std::size_t lm_head_b1_planes_bytes(std::int32_t n, std::int32_t k);
[[nodiscard]] std::size_t lm_head_b1_bytes(std::int32_t n, std::int32_t k);

// Quantizes FP8 E4M3FN row-scaled lm_head [N][K] on GPU into mean-centered 2-bit MMA layout (~2 ms).
void quantize_fp8_to_lm_head_b1(const std::uint8_t* fp8_codes,
                                const __nv_bfloat16* fp8_scales,
                                std::int32_t n, std::int32_t k,
                                uint4* planes_out, __half2* scales_out,
                                cudaStream_t stream);

// 2-bit Binary TC screen (T=1..32 single-pass) + exact GPU FP8 top-32 rescore -> argmax_keys [T].
void lm_head_b1_screen_rescore_argmax(const LmHeadB1Weight& b1,
                                      const std::uint8_t* fp8_codes,
                                      const __nv_bfloat16* fp8_scales,
                                      const __nv_bfloat16* x,
                                      std::int32_t T,
                                      void* x_pack,
                                      float* cand_v,
                                      std::int32_t* cand_i,
                                      std::uint64_t* argmax_keys,
                                      cudaStream_t stream);

}  // namespace qwengine::kernels
