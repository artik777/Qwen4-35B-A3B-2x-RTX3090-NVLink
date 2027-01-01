// Shared-expert gate|up [1024,2048] with the SwiGLU pair epilogue -> h bf16 [T][512].
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<512, 2048>;
constexpr auto kKind = LinearEpilogue::SwiGlu;
using Gemv = Fp8GemvSchedule<2, 2, 16, 1, Fp8CodeCache::Default, 2, 4, 1>;
using C2   = Fp8SimtSchedule<2, 2, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C3   = Fp8SimtSchedule<2, 2, 16, 3, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C4   = Fp8SimtSchedule<2, 2, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C5   = Fp8SimtSchedule<2, 2, 16, 5, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C6   = Fp8SimtSchedule<2, 2, 16, 6, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C7   = Fp8SimtSchedule<2, 2, 16, 7, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C8   = Fp8SimtSchedule<2, 2, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C16  = Fp8SimtSchedule<2, 2, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::TokenTilesContiguous, 2, 1>;
using Tile8 = Fp8A16KSplitSchedule<8, 8, 2, Fp8A16KSplitCache::Default,
                                   Fp8A16KSplitCache::Default,
                                   Fp8A16KSplitActivationStage::ActiveOnly, 2>;

template <bool Int8 = false, bool H64 = false>
Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv, Int8, H64>;
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2, false, Int8, H64>;
    if (!current_device_supports_cluster() && tokens >= 3 && tokens <= 8) {
        return launch_fp8_ksplit<Geometry, kKind, 8, Tile8, Int8, H64>;
    }
    if (tokens == 3) return launch_fp8_simt<Geometry, kKind, 3, C3, true, Int8, H64>;
    if (tokens == 4) return launch_fp8_simt<Geometry, kKind, 4, C4, true, Int8, H64>;
    if (tokens == 5) return launch_fp8_simt<Geometry, kKind, 5, C5, true, Int8, H64>;
    if (tokens == 6) return launch_fp8_simt<Geometry, kKind, 6, C6, true, Int8, H64>;
    if (tokens == 7) return launch_fp8_simt<Geometry, kKind, 7, C7, true, Int8, H64>;
    if (tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8, true, Int8, H64>;
    return launch_fp8_simt<Geometry, kKind, 16, C16, false, Int8>;
}

using Tile8Sm86  = Fp8A16KSplitSchedule<4, 8, 2, Fp8A16KSplitCache::Default,
                                        Fp8A16KSplitCache::Default,
                                        Fp8A16KSplitActivationStage::ActiveOnly, 2>;
using Tile16Sm86 = Fp8A16KSplitSchedule<4, 16, 2, Fp8A16KSplitCache::Default,
                                        Fp8A16KSplitCache::Default,
                                        Fp8A16KSplitActivationStage::ActiveOnly, 2>;

template <bool Int8 = false, bool H64 = false>
Fp8LaunchFn select_a16_h64(std::int32_t tokens) {
    if (!current_device_supports_cluster() && tokens > 8 && tokens <= 16) {
        return launch_fp8_ksplit<Geometry, kKind, 16, Tile16Sm86, Int8, H64>;
    }
    return select_a16<Int8, H64>(tokens);
}

// Narrow N=512 shared-expert gate|up at batch verify T=96..256 is CTA-count bound with a
// 64x128 tile (12 CTAs at T=192). Selectable smaller tiles let the caller trade weight reuse
// for occupancy; QWENGINE_SWIGLU_SCHED picks the schedule for A/B tuning.
template <Fp8MmaMode Mode>
void launch_a8_swiglu_512(const Fp8Call& call) {
    static const int sched = [] {
        const char* v = std::getenv("QWENGINE_SWIGLU_SCHED");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    if (call.tokens > 256) {
        launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 64, Fp8A8GroupedSchedule, Mode>(call);
        return;
    }
    if (sched == 1) {
        launch_fp8_a8<Geometry, kKind, Fp8A8Rows64GroupedSchedule, 256,
                      Fp8A8Rows64GroupedSchedule, Mode>(call);
    } else if (sched == 2) {
        launch_fp8_a8<Geometry, kKind, Fp8A8GrDown32x64K128S3, 256,
                      Fp8A8GrDown32x64K128S3, Mode>(call);
    } else if (sched == 3) {
        launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 256,
                      Fp8A8SmallTokenSchedule, Mode>(call);
    } else {
        launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 64, Fp8A8GroupedSchedule, Mode>(call);
    }
}

template <bool Int8>
void launch_a16_shared_up(const Fp8Call& call) {
    if (!current_device_supports_cluster() && call.tokens > kFp8A16MaxVerifyTokens &&
        call.tokens <= 95) {
        if (call.tokens <= 32) {
            return launch_fp8_ksplit_tiled<Geometry, kKind, 8, Tile8Sm86, Int8>(call);
        }
        return launch_fp8_ksplit_tiled<Geometry, kKind, 16, Tile16Sm86, Int8>(call);
    }
    launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<Int8>, Geometry>, Int8>(call);
}
} // namespace

const Fp8ShapeEntry kFp8N512K2048SwiGlu{
    512, 2048, kKind,
    launch_a16_shared_up<false>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 256, Fp8A8GroupedSchedule, Fp8MmaMode::Fp8Block64>,
    256,
    launch_a16_shared_up<true>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 256, Fp8A8GroupedSchedule, Fp8MmaMode::Int8Block64>,
    48,
    launch_fp8_a16_chunks<16, select_a16_h64<true, true>, Geometry>,
    launch_a8_swiglu_512<Fp8MmaMode::Int8Token>,
    // Batched steps: 9..32 rows split K over a 4-CTA cluster (16 rows 8.4 -> 3.4 us, 32 rows
    // 7.5 -> 5.3-5.9 us in a verify graph), 33..64 rows the 32x16 GEMM.
    launch_fp8_a16_batched<
        launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<false>, Geometry>>,
        launch_fp8_ksplit<Geometry, kKind, 16, Fp8A16KSplitBatched<8, 16, 2, 4>>,
        launch_fp8_ksplit<Geometry, kKind, 32, Fp8A16KSplitBatched<8, 32, 1, 4>>,
        launch_fp8_ksplit<Geometry, kKind, 32, Fp8A16KSplitBatched<8, 32, 1, 4>>,
        launch_fp8_a16_gemm_pdl<Geometry, kKind, Fp8A16GemmTile32x16K128>>};
} // namespace qwengine::kernels::detail
