#pragma once

// Wave 36B: Two-stage LM head (INT4 RTN g128 screen + exact GPU FP8 top-R rescore).
// INT4-g128 MMA-aligned nibble dequantization, B-fragment activation packing (xpack), and
// two-stage screening adapted from bpx03/QEngine (MIT License, Copyright (c) 2026 Krzysztof Jagus).
// See NOTICE.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

inline constexpr int kHead4GroupSize   = 128;
inline constexpr int kHead4GridBlocks  = 246;  // 3 waves on RTX 3090 (82 SMs) x 8 warps = 24 warps/SM
inline constexpr int kHead4BlockTopK   = 4;    // 246 * 4 = 984 <= 1024 candidates/token
inline constexpr int kHead4CandPerTok  = kHead4GridBlocks * kHead4BlockTopK;
inline constexpr int kHead4RescoreR    = 32;   // exact FP8 rescore of top-32 candidates
inline constexpr int kHead4MaxTokens   = 32;   // supported rows per call (1..32)
// Packed B-fragment workspace for up to 32 tokens (4 NT tiles x 64 k32-blocks x 32 lanes x 16 B = 131,072 B).
inline constexpr std::size_t kHead4XPackBytes = 4 * 64 * 32 * sizeof(uint4);

struct LmHeadQ4Weight {
    const uint4* q            = nullptr;  // [N/16][K/64][32] packed unsigned nibbles (w+8)
    const __nv_bfloat16* s    = nullptr;  // [N/16][K/128][16] BF16 group scales
    std::int32_t n            = 0;        // vocab shard rows (124160, multiple of 16)
    std::int32_t k            = 0;        // hidden dim (2048, multiple of 128)
};

// Bytes needed for LmHeadQ4Weight storage (q + aligned s).
[[nodiscard]] std::size_t lm_head_q4_bytes(std::int32_t n, std::int32_t k);
[[nodiscard]] std::size_t lm_head_q4_q_bytes(std::int32_t n, std::int32_t k);

// Quantizes FP8 E4M3FN row-scaled lm_head [N][K] on GPU into MMA-aligned INT4-g128 layout.
void quantize_fp8_to_lm_head_q4(const std::uint8_t* fp8_codes,
                                const __nv_bfloat16* fp8_scales,
                                std::int32_t n, std::int32_t k,
                                uint4* q_out, __nv_bfloat16* s_out,
                                cudaStream_t stream);

// Fused INT4-g128 Tensor Core screen + exact GPU FP8 top-R rescore -> packed argmax_keys [T].
// `cand_v` and `cand_i` must hold at least T * kHead4CandPerTok elements each.
// `x_pack` must hold at least kHead4XPackBytes (128 KiB, 16-byte aligned).
void lm_head_q4_screen_rescore_argmax(const LmHeadQ4Weight& q4,
                                      const std::uint8_t* fp8_codes,
                                      const __nv_bfloat16* fp8_scales,
                                      const __nv_bfloat16* x,
                                      std::int32_t T,
                                      uint4* x_pack,
                                      float* cand_v,
                                      std::int32_t* cand_i,
                                      std::uint64_t* argmax_keys,
                                      cudaStream_t stream);

}  // namespace qwengine::kernels
