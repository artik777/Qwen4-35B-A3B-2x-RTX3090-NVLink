// Modified for qwengine from cinference:src/ops/linear/fp8/fp8_a8_schedule.cuh @ 383e5db. See NOTICE.
// Modified by satellitedown for Cinference: add and retune the small-token A8 MMA schedule.
// See NOTICE and upstream-provenance.json for upstream attribution.
// qwengine: K-128 small-token and 64-row large schedules for the narrow qwengine shapes.

#pragma once
#include "kernels/linear/fp8/fp8_a8_mma.cuh"

namespace qwengine::kernels::detail {
using Fp8A8DefaultSchedule =
    Fp8MmaSchedule<64, 128, 128, 2, 4, 2, 2, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong,
                   Fp8MmaRaster::TokenFast>;

// Small token counts are weight-bandwidth bound. A 16-token tile removes the idle token half of
// the default tile. 32-row tiles multiply the CTA count, so four resident CTAs per SM each keep a
// 256-wide K tile in flight behind the one they multiply; narrow-N qwengine shapes keep this tile
// up to a measured per-shape token limit. Every output keeps the same k32 MMA sequence under any
// row or K tiling.
// 16x16x256 tile for narrow N=256 (gr_down) at T_half<=192: 96 CTAs on 82 SMs vs 48 CTAs!
using Fp8A8SmallRow16Schedule =
    Fp8MmaSchedule<16, 16, 256, 1, 2, 2, 4, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong,
                   Fp8MmaRaster::TokenFast>;

using Fp8A8SmallTokenSchedule =
    Fp8MmaSchedule<16, 32, 256, 1, 4, 2, 4, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong,
                   Fp8MmaRaster::TokenFast>;

// K = 384 / 640 are not multiples of 256.
using Fp8A8SmallTokenK128Schedule =
    Fp8MmaSchedule<16, 32, 128, 1, 4, 2, 4, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong,
                   Fp8MmaRaster::TokenFast>;

// N = 320 is not a multiple of 128 rows.
using Fp8A8Rows64Schedule =
    Fp8MmaSchedule<64, 64, 128, 2, 2, 2, 3, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong,
                   Fp8MmaRaster::TokenFast>;

// Grouped L2-reuse schedules for large-T INT8 block-64 prefill GEMMs.
using Fp8A8GroupedSchedule =
    Fp8MmaSchedule<64, 128, 128, 2, 4, 2, 2, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong,
                   Fp8MmaRaster::Grouped, 8>;

using Fp8A8Rows64GroupedSchedule =
    Fp8MmaSchedule<64, 64, 128, 2, 2, 2, 3, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong,
                   Fp8MmaRaster::Grouped, 8>;

// Wave 28C: 3-stage single-barrier SM86 Int8Token schedules (48 KiB SMEM -> 2 CTAs/SM,
// +50% arithmetic intensity, -33% LDSM/IMMA, 1 BAR.SYNC/K-tile) & 256-CTA gr_down schedule.
using Fp8A8Tile128x128K64S3 =
    Fp8MmaSchedule<128, 128, 64, 2, 4, 3, 2, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::Serial,
                   Fp8MmaRaster::Grouped, 8>;

using Fp8A8Tile64x128K64S3 =
    Fp8MmaSchedule<64, 128, 64, 2, 4, 3, 2, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong,
                   Fp8MmaRaster::Grouped, 8>;

using Fp8A8GrDown32x64K128S3 =
    Fp8MmaSchedule<32, 64, 128, 1, 2, 3, 2, Cache::cg, Cache::cg, Fp8MmaFragmentPipeline::PingPong,
                   Fp8MmaRaster::Grouped, 8>;
} // namespace qwengine::kernels::detail
