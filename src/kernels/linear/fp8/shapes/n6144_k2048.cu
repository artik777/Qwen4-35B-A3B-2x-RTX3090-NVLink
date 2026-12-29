// [6144,2048] BF16-store projection (gdn.qkvz); schedules in k2048_store.cuh.
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
namespace {
using G = Fp8Geometry<6144, 2048>;
constexpr auto kKind = k2048_store::kKind;
} // namespace
const Fp8ShapeEntry kFp8N6144K2048{6144, 2048, k2048_store::kKind, k2048_store::launch_a16<6144>,
                                    k2048_store::launch_a8<6144, 32>, 256, k2048_store::launch_a16<6144, false, true>, k2048_store::launch_a8<6144, 32, Fp8MmaMode::Int8Block64>, 256, k2048_store::launch_a16_int8_h64<6144>, k2048_store::launch_a8<6144, 32, Fp8MmaMode::Int8Token>,
                                    // Batched steps (PDL GEMMs): 9..16 rows 32 x 16 tiles (in a verify
                                    // graph 24.5-26.0 us vs 27.2-28.0 us for the K-split), 17..32 rows
                                    // 64 x 32 tiles with a 128-wide K step (25.6-27.3 us vs 29.2-30.7 us
                                    // for 32 x 32), 33..64 rows 64 x 32.
                                    launch_fp8_a16_batched<k2048_store::launch_a16<6144>,
                                                           launch_fp8_a16_gemm_pdl<G, kKind, Fp8A16GemmTile32x16K128>,
                                                           launch_fp8_a16_gemm_pdl<G, kKind, Fp8A16GemmTile64x32K128>,
                                                           launch_fp8_a16_gemm_pdl<G, kKind, Fp8A16GemmTile64x32K128>,
                                                           launch_fp8_a16_gemm_pdl<G, kKind, Fp8A16GemmTile64x32>>};
} // namespace qwengine::kernels::detail
