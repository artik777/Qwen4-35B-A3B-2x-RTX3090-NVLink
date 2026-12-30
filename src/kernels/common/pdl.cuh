#pragma once

// Programmatic dependent launch (PDL) for the decode/verify kernel chain.
//
// A kernel launched with pdl_launch may become resident while its stream predecessor still runs
// (once every CTA of the predecessor executed pdl_trigger(), or exited). Since every kernel of the
// chain triggers early, that includes any earlier kernel in the stream. Until it calls pdl_wait() a
// kernel may therefore only read immutable data: weights, codebooks, scales, constant tables (not
// recurrent state or KV: a back-to-back launch of the same kernel updates them; the one exception
// is described below). That is the point of it: each weight-streaming kernel issues its first
// weight loads, then waits, so the next weight stream overlaps the current kernel's tail instead
// of starting after a launch gap and a DRAM round trip. pdl_wait() returns once every prerequisite
// grid completed and its writes are visible, so every read of an activation, state, work list or
// residual, and every write a running kernel might still read, must come after it.
//
// Program order alone does not keep a read behind pdl_wait(): a const __restrict__ kernel pointer
// compiles to ld.global.nc, whose data must be read-only for the whole kernel, and ptxas
// schedules those loads above griddepcontrol.wait. Data written earlier in the step is therefore
// read through pdl_coherent(pointer), which compiles to ordinary loads. Conversely ptxas may sink
// .nc weight loads below the wait; loads that must be in flight before it use ld.global.cg
// (asm volatile).
//
// Kernels call pdl_trigger() first thing: dependents only become resident in slots the trigger
// grid no longer needs (they launch after the grid's last CTA started). A kernel whose dependent
// reads its predecessor's output before the dependent's own pdl_wait() triggers after its own
// pdl_wait() instead: hot_gate_up does, so the routing work list that hot_down reads early (to
// stage the right expert's weights) is complete before hot_down can launch; hot_down reads it with
// pdl_load_settled. The combine after hot_down can only launch later still, so it reads the work
// list and seq the same way before its pdl_wait() (to wait for the CPU tier beside hot_down).
// Both device helpers are no-ops in ordinary launches, so the same kernel serves eager prefill and
// captured decode.
#include "core/device.h"

#include <cuda_runtime.h>

#include <utility>

#ifndef QWENGINE_ENABLE_SM90_FEATURES
#define QWENGINE_ENABLE_SM90_FEATURES 1
#endif

namespace qwengine::kernels {

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// `pointer` without its kernel-parameter provenance (see above): loads through it are coherent.
template <class T>
__device__ __forceinline__ T* pdl_coherent(T* pointer) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm("" : "+l"(pointer));
#endif
    return pointer;
}

// Load ahead of pdl_wait() of a value whose writer grid completed before this kernel could launch
// (see above). On sm_90+, gpu-scope loads bypass L1; on sm_86 (no PDL), standard L1-cached uniform
// loads are 100% coherent across serialized kernel launches and preserve nvcc warp-uniformity.
__device__ __forceinline__ int pdl_load_settled(const int* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

// pdl_load_settled for a pointer and for a float.
template <class T>
__device__ __forceinline__ T* pdl_load_settled_ptr(T* const* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p));
    return reinterpret_cast<T*>(v);
#else
    return *p;
#endif
}
__device__ __forceinline__ float pdl_load_settled_f32(const float* p) {
    return __int_as_float(pdl_load_settled(reinterpret_cast<const int*>(p)));
}

// Launches `kernel` as a programmatic dependent of the preceding kernel in `stream` on sm_90+,
// or as a standard serialized kernel launch on pre-Hopper GPUs (Ampere / Ada).
template <class... Params, class... Args>
cudaError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, std::size_t smem,
                       cudaStream_t stream, Args&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream           = stream;
#if QWENGINE_ENABLE_SM90_FEATURES
    cudaLaunchAttribute attr[1];
    if (current_device_supports_pdl()) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs    = attr;
        cfg.numAttrs = 1;
    }
#endif
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

} // namespace qwengine::kernels
