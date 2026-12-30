// lm_head [124160,2048] -> FP32 logits / fused Block-Argmax.
// Dual FP8 A16 (T < 128, 100% lossless) + INT8_H64 A8 (T >= 128, 238 TOPS).
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<124160, 2048>;
constexpr auto kKind = LinearEpilogue::StoreF32;
using Gemv = Fp8GemvSchedule<8, 2, 16, 4, Fp8CodeCache::EvictFirst, 2, 2>;

template <int Tile>
using KSplit = Fp8A16KSplitSchedule<(Tile <= 8 ? 8 : (Tile <= 24 ? 8 : 4)), Tile, Tile <= 8 ? 1 : 2,
                                    Fp8A16KSplitCache::Default, Fp8A16KSplitCache::EvictFirst>;
using KSplit8Sm86 = Fp8A16KSplitSchedule<4, 8, 2, Fp8A16KSplitCache::Default,
                                         Fp8A16KSplitCache::EvictFirst,
                                         Fp8A16KSplitActivationStage::ActiveOnly, 2>;

using Main128   = Fp8A16GemmSchedule<64, 128, 64, 64, 16, 2, 2>;
using Tail64    = Fp8A16GemmSchedule<128, 64, 64, 64, 16, 2, 2>;
using Tail96    = Fp8A16GemmSchedule<64, 96, 64, 64, 16, 2, 2>;
using Batched32 = Fp8A16GemmTile64x32K128;

template <bool Int8 = false>
void launch_small(const Fp8Call& call) {
    if (call.tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv, Int8>(call);
    if (call.tokens <= 8) {
        if (!current_device_supports_cluster())
            return launch_fp8_ksplit<Geometry, kKind, 8, KSplit8Sm86, Int8>(call);
        return launch_fp8_ksplit<Geometry, kKind, 8, KSplit<8>, Int8>(call);
    }
    if (call.tokens <= 16) return launch_fp8_ksplit<Geometry, kKind, 16, KSplit<16>, Int8>(call);
    if (call.tokens <= 24) return launch_fp8_ksplit<Geometry, kKind, 24, KSplit<24>, Int8>(call);
    if (call.tokens <= 32) return launch_fp8_ksplit<Geometry, kKind, 32, KSplit<32>, Int8>(call);
    if (call.tokens <= 40) return launch_fp8_ksplit<Geometry, kKind, 40, KSplit<40>, Int8>(call);
    return launch_fp8_ksplit<Geometry, kKind, 48, KSplit<48>, Int8>(call);
}

constexpr std::int32_t kGemmMinTokens = 33;

template <bool Int8 = false>
void launch_tail(const Fp8Call& call) {
    if (call.tokens < kGemmMinTokens) return launch_small<Int8>(call);
    if (call.tokens <= Tail64::kBlockTokens) return launch_fp8_a16_gemm<Geometry, kKind, Tail64, Int8>(call);
    launch_fp8_a16_gemm<Geometry, kKind, Tail96, Int8>(call);
}

template <bool Int8 = false>
void launch_a16(const Fp8Call& call) {
    const std::int32_t tokens = call.tokens;
    if (tokens >= 17 && tokens <= 32 && call.epilogue->argmax_keys != nullptr) {
        return launch_fp8_a16_gemm<Geometry, kKind, Batched32, Int8>(call);
    }
    if (tokens < kGemmMinTokens) return launch_small<Int8>(call);
    if (tokens <= Tail64::kBlockTokens) return launch_fp8_a16_gemm<Geometry, kKind, Tail64, Int8>(call);
    if (tokens <= Tail96::kBlockTokens) return launch_fp8_a16_gemm<Geometry, kKind, Tail96, Int8>(call);
    if (tokens <= Main128::kBlockTokens) return launch_fp8_a16_gemm<Geometry, kKind, Main128, Int8>(call);
    if ((tokens >= 129 && tokens <= 192) || (tokens >= 257 && tokens <= 288)) {
        return launch_fp8_a16_gemm<Geometry, kKind, Tail96, Int8>(call);
    }
    const std::int32_t tail = tokens % Main128::kBlockTokens;
    if (tail == 0 || tail > Tail96::kBlockTokens) {
        return launch_fp8_a16_gemm<Geometry, kKind, Main128, Int8>(call);
    }
    Fp8Call prefix = call;
    prefix.tokens  = tokens - tail;
    launch_fp8_a16_gemm<Geometry, kKind, Main128, Int8>(prefix);

    const LinearEpilogueParams epilogue =
        offset_epilogue_tokens(*call.epilogue, prefix.tokens, Geometry::kOutputRows);
    Fp8Call rest  = call;
    rest.x        = call.x + static_cast<std::int64_t>(prefix.tokens) * Geometry::kInputRows;
    rest.tokens   = tail;
    rest.epilogue = &epilogue;
    launch_tail<Int8>(rest);
}

void launch_a8_int8_h64(const Fp8Call& call) {
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 64, Fp8A8DefaultSchedule,
                  Fp8MmaMode::Int8Token>(call);
}
void launch_a8_int8_b64(const Fp8Call& call) {
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 64, Fp8A8DefaultSchedule,
                  Fp8MmaMode::Int8Block64>(call);
}
} // namespace

const Fp8ShapeEntry kFp8N124160K2048{
    124160, 2048, kKind,
    launch_a16<false>, nullptr, kFp8AutoNeverA8,
    launch_a16<true>, launch_a8_int8_b64, 64,
    nullptr, launch_a8_int8_h64,
    launch_fp8_a16_batched<launch_a16<false>, launch_a16<false>,
                           launch_fp8_a16_gemm_pdl<Geometry, kKind, Batched32>,
                           launch_fp8_a16_gemm_pdl<Geometry, kKind, Batched32>,
                           launch_a16<false>>};
} // namespace qwengine::kernels::detail
