// [2560,2048] BF16-store projection (DFlash2 fused qkv_proj).
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
const Fp8ShapeEntry kFp8N2560K2048{
    2560, 2048, k2048_store::kKind, k2048_store::launch_a16<2560, true>,
    k2048_store::launch_a8<2560, 128>, kFp8AutoNeverA8,
    k2048_store::launch_a16<2560, true, true>,
    k2048_store::launch_a8<2560, 128, Fp8MmaMode::Int8Block64>, 48,
    k2048_store::launch_a16_int8_h64<2560>,
    launch_fp8_a8<Fp8Geometry<2560, 2048>, k2048_store::kKind, Fp8A8SmallTokenSchedule, 128, Fp8A8Rows64GroupedSchedule, Fp8MmaMode::Int8Token>};
} // namespace qwengine::kernels::detail
