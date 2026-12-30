// [12288,2048] with fused SwiGLU pair epilogue -> h bf16 [T][6144] (DFlash2 MLP gate|up).
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<12288, 2048>;
constexpr auto kKind = LinearEpilogue::SwiGlu;

using Gemv   = Fp8GemvSchedule<4, 2, 16, 1, Fp8CodeCache::Streaming, 2, 2>;
using C2     = Fp8SimtSchedule<4, 2, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                               Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 1>;
using C4     = Fp8SimtSchedule<4, 2, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                               Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 1>;
using Tile8  = Fp8A16KSplitSchedule<8, 8, 2, Fp8A16KSplitCache::Default,
                                    Fp8A16KSplitCache::Streaming,
                                    Fp8A16KSplitActivationStage::ActiveOnly, 2>;
using Tile16 = Fp8A16KSplitSchedule<8, 16, 2>;

template <bool Int8 = false, bool H64 = false>
Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv, Int8, H64>;
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2, false, Int8, H64>;
    if (tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4, false, Int8, H64>;
    if constexpr (!H64) {
        if (tokens <= 8) return launch_fp8_ksplit<Geometry, kKind, 8, Tile8, Int8>;
        return launch_fp8_ksplit<Geometry, kKind, 16, Tile16, Int8>;
    }
    return launch_fp8_simt<Geometry, kKind, 4, C4, false, Int8, H64>;
}
} // namespace

const Fp8ShapeEntry kFp8N12288K2048SwiGlu{
    12288, 2048, kKind,
    launch_fp8_a16_any<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<false>, Geometry>>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 256, Fp8A8DefaultSchedule>,
    kFp8AutoNeverA8,
    launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<true>, Geometry>, true>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 128, Fp8A8DefaultSchedule, Fp8MmaMode::Int8Block64>,
    48,
    launch_fp8_a16_chunks<4, select_a16<true, true>, Geometry>,
    [](const Fp8Call& call) {
        if (call.tokens <= 48) {
            launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 48, Fp8A8Tile64x128K64S3,
                          Fp8MmaMode::Int8Token>(call);
        } else if (call.tokens <= 64) {
            launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 0, Fp8A8Tile64x128K64S3,
                          Fp8MmaMode::Int8Token>(call);
        } else {
            launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 0, Fp8A8Tile128x128K64S3,
                          Fp8MmaMode::Int8Token>(call);
        }
    }};
} // namespace qwengine::kernels::detail
