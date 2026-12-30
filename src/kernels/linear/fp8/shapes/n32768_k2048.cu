// MTP / DFlash2 draft head [N,2048] -> FP32 logits (draft-vocabulary rows of lm_head).
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

#include <stdexcept>

namespace qwengine::kernels::detail {
namespace {
constexpr auto kKind = LinearEpilogue::StoreF32;
using Gemv     = Fp8GemvSchedule<8, 2, 8, 4, Fp8CodeCache::Default, 2, 2>;
using KSplit8  = Fp8A16KSplitSchedule<8, 8, 1>;
using KSplit8Sm86 = Fp8A16KSplitSchedule<4, 8, 2, Fp8A16KSplitCache::Default,
                                         Fp8A16KSplitCache::EvictFirst,
                                         Fp8A16KSplitActivationStage::ActiveOnly, 2>;
using KSplit16 = Fp8A16KSplitSchedule<8, 16, 1>;
using Gemm64   = Fp8A16GemmSchedule<128, 64, 64, 64, 16, 2, 2>;
using Gemm128  = Fp8A16GemmSchedule<64, 128, 64, 64, 16, 2, 2>;

template <std::int32_t N, bool Int8 = false>
void launch_a16_n(const Fp8Call& call) {
    using Geometry = Fp8Geometry<N, 2048>;
    if (call.tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv, Int8>(call);
    if (call.tokens <= 8) {
        if (!current_device_supports_cluster())
            return launch_fp8_ksplit<Geometry, kKind, 8, KSplit8Sm86, Int8>(call);
        return launch_fp8_ksplit<Geometry, kKind, 8, KSplit8, Int8>(call);
    }
    if (call.tokens <= 16) return launch_fp8_ksplit<Geometry, kKind, 16, KSplit16, Int8>(call);
    if (call.tokens <= 64) return launch_fp8_a16_gemm<Geometry, kKind, Gemm64, Int8>(call);
    return launch_fp8_a16_gemm<Geometry, kKind, Gemm128, Int8>(call);
}

template <std::int32_t N>
void launch_a8_int8_b64(const Fp8Call& call) {
    using Geometry = Fp8Geometry<N, 2048>;
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 64, Fp8A8DefaultSchedule,
                  Fp8MmaMode::Int8Block64>(call);
}

template <std::int32_t N>
void launch_a8_int8_h64(const Fp8Call& call) {
    using Geometry = Fp8Geometry<N, 2048>;
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 64, Fp8A8DefaultSchedule,
                  Fp8MmaMode::Int8Token>(call);
}
} // namespace

const Fp8ShapeEntry kFp8N8192K2048Head{
    8192, 2048, kKind, launch_a16_n<8192, false>, nullptr, kFp8AutoNeverA8,
    launch_a16_n<8192, true>, launch_a8_int8_b64<8192>, 48, nullptr, launch_a8_int8_h64<8192>};
const Fp8ShapeEntry kFp8N16384K2048{
    16384, 2048, kKind, launch_a16_n<16384, false>, nullptr, kFp8AutoNeverA8,
    launch_a16_n<16384, true>, launch_a8_int8_b64<16384>, 48, nullptr, launch_a8_int8_h64<16384>};
const Fp8ShapeEntry kFp8N32768K2048{
    32768, 2048, kKind, launch_a16_n<32768, false>, nullptr, kFp8AutoNeverA8,
    launch_a16_n<32768, true>, launch_a8_int8_b64<32768>, 48, nullptr, launch_a8_int8_h64<32768>};
const Fp8ShapeEntry kFp8N49152K2048{
    49152, 2048, kKind, launch_a16_n<49152, false>, nullptr, kFp8AutoNeverA8,
    launch_a16_n<49152, true>, launch_a8_int8_b64<49152>, 48, nullptr, launch_a8_int8_h64<49152>};
} // namespace qwengine::kernels::detail
