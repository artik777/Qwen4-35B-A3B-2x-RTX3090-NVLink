#include "core/device.h"
#include "kernels/comm/nvlink_tp2.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

using namespace qwengine::kernels;

// Use exactly representable BF16 operands that change at every graph replay,
// reduction and lane. Check *each* reduction, not just the final accumulated X.
__device__ float ll_value(unsigned seq, int ar, int r, int i) {
    return float(int((seq * (r ? 37u : 17u) + ar * (r ? 11u : 7u) +
                      unsigned(i) * (r ? 19u : 23u)) % 127u) - 63);
}

__global__ void ll_fill(__nv_bfloat16* dst, const unsigned* seq, int ar, int rank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = __float2bfloat16(ll_value(*seq, ar, rank, i));
}

__global__ void ll_check(const __nv_bfloat16* out, const unsigned* seq, int ar, unsigned* errors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float want = ll_value(*seq, ar, 0, i) + ll_value(*seq, ar, 1, i);
    if (__bfloat162float(out[i]) != want) atomicAdd(errors, 1u);
}

int main() {
    Tp2Comm comm(0, 1, 2048);
    constexpr int kH = 2048;
    constexpr int kW = 8192;

    for (int T : {1, 8, 16, 17, 31, 32, 33, 64}) {
        std::vector<float> h_a(T * kH), h_b(T * kH), h_inj(T * 4), h_X(T * kW);
        for (int i = 0; i < T * kH; ++i) {
            h_a[i] = std::sin(i * 0.013f);
            h_b[i] = std::cos(i * 0.017f);
        }
        for (int i = 0; i < T * 4; ++i) h_inj[i] = 0.5f + 0.1f * (i % 4);
        for (int i = 0; i < T * kW; ++i) h_X[i] = 0.01f * ((i % 37) - 18);

        float *d_inj[2]{}, *d_X[2]{}, *d_hc[2]{};
        __nv_bfloat16 *d_Xn[2]{};
        cudaStream_t st[2]{};
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaStreamCreate(&st[r]));
            CUDA_CHECK(cudaMalloc(&d_inj[r], T * 4 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_X[r], T * kW * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_hc[r], kW * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_Xn[r], T * kW * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemcpy(d_inj[r], h_inj.data(), T * 4 * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_X[r], h_X.data(), T * kW * sizeof(float), cudaMemcpyHostToDevice));
            std::vector<float> ones(kW, 1.0f);
            CUDA_CHECK(cudaMemcpy(d_hc[r], ones.data(), kW * sizeof(float), cudaMemcpyHostToDevice));
            const auto& src = (r == 0) ? h_a : h_b;
            std::vector<__nv_bfloat16> src_bf16(T * kH);
            for (int i = 0; i < T * kH; ++i) src_bf16[i] = __float2bfloat16(src[i]);
            for (int s = 0; s < 4; ++s) {
                CUDA_CHECK(cudaMemcpy(comm.rank(r).partial_buf(s), src_bf16.data(),
                                      T * kH * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            }
        }

        // Capture a CUDA graph with 80 AllReduces (full 40-layer Qwen4 step!)
        cudaGraphExec_t exec[2]{};
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            cudaGraph_t g{};
            CUDA_CHECK(cudaStreamBeginCapture(st[r], cudaStreamCaptureModeGlobal));
            tp2_begin_step(comm.rank(r), st[r]);
            for (int ar = 0; ar < 80; ++ar) {
                tp2_allreduce_gr_write_norm(comm.rank(r), ar, T, d_inj[r], d_X[r], d_hc[r],
                                            nullptr, d_Xn[r], nullptr, st[r]);
            }
            CUDA_CHECK(cudaStreamEndCapture(st[r], &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec[r], g, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        }

        // Correctness check (1 graph launch = 80 ARs)
        auto run_both = [&](int iters) {
            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            double ms = 0.0;
            std::thread t1([&] {
                CUDA_CHECK(cudaSetDevice(1));
                ready.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) {}
                for (int it = 0; it < iters; ++it) {
                    CUDA_CHECK(cudaGraphLaunch(exec[1], st[1]));
                }
                CUDA_CHECK(cudaStreamSynchronize(st[1]));
            });
            CUDA_CHECK(cudaSetDevice(0));
            while (ready.load() < 1) {}
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0, st[0]));
            go.store(true, std::memory_order_release);
            for (int it = 0; it < iters; ++it) {
                CUDA_CHECK(cudaGraphLaunch(exec[0], st[0]));
            }
            CUDA_CHECK(cudaEventRecord(e1, st[0]));
            CUDA_CHECK(cudaStreamSynchronize(st[0]));
            t1.join();
            float fms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&fms, e0, e1));
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            ms = fms / iters;
            return ms;
        };

        // Reset X and run 1 exactness iter
        run_both(1);
        std::vector<float> out0(T * kW), out1(T * kW);
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpy(out0.data(), d_X[0], T * kW * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaMemcpy(out1.data(), d_X[1], T * kW * sizeof(float), cudaMemcpyDeviceToHost));
        float max_diff = 0.0f, max_ref_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < 4; ++s) {
                const float w = h_inj[t * 4 + s];
                for (int d = 0; d < kH; ++d) {
                    const int idx = t * kW + s * kH + d;
                    const float y = __bfloat162float(__float2bfloat16(h_a[t * kH + d])) +
                                    __bfloat162float(__float2bfloat16(h_b[t * kH + d]));
                    float ref = h_X[idx];
                    for (int k = 0; k < 80; ++k) ref = std::fma(w, y, ref);
                    if (!std::isfinite(out0[idx]) || !std::isfinite(out1[idx])) return 1;
                    max_diff = std::max(max_diff, std::fabs(out0[idx] - out1[idx]));
                    max_ref_err = std::max(max_ref_err, std::fabs(out0[idx] - ref));
                }
            }
        }

        // Warmup + timed 200 graph launches (16,000 AllReduces!)
        run_both(10);
        const double ms_80 = run_both(200);
        std::printf("TP2 NVLink4 FUSED_AR_MHC (80x/step, CUDA Graph) T=%2d: %.3f ms/step (%.2f us/AR) | r0-r1 diff=%.2e ref_err=%.2e\n",
                    T, ms_80, (ms_80 * 1000.0) / 80.0, max_diff, max_ref_err);
        if (max_diff != 0.0f || max_ref_err > 1e-4f) {
            std::fprintf(stderr, "FAIL!\n");
            return 1;
        }
        if (T <= kTp2Ll16MaxT) {
            unsigned* errors[2]{};
            for (int r = 0; r < 2; ++r) {
                CUDA_CHECK(cudaSetDevice(r));
                CUDA_CHECK(cudaGraphExecDestroy(exec[r]));
                CUDA_CHECK(cudaMalloc(&errors[r], sizeof(unsigned)));
                CUDA_CHECK(cudaMemsetAsync(errors[r], 0, sizeof(unsigned), st[r]));
                CUDA_CHECK(cudaStreamSynchronize(st[r]));
                cudaGraph_t g{};
                CUDA_CHECK(cudaStreamBeginCapture(st[r], cudaStreamCaptureModeGlobal));
                const auto& c = comm.rank(r);
                tp2_begin_step(c, st[r]);
                for (int ar = 0; ar < 16; ++ar) {
                    ll_fill<<<T * 8, 256, 0, st[r]>>>(c.partial_buf(ar), c.step_seq, ar, r);
                    CUDA_CHECK(cudaGetLastError());
                    tp2_allreduce_bf16_ll16(c, ar, T, d_Xn[r], st[r]);
                    ll_check<<<T * 8, 256, 0, st[r]>>>(d_Xn[r], c.step_seq, ar, errors[r]);
                    CUDA_CHECK(cudaGetLastError());
                }
                CUDA_CHECK(cudaStreamEndCapture(st[r], &g));
                CUDA_CHECK(cudaGraphInstantiate(&exec[r], g, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
            }
            run_both(256);
            for (int r = 0; r < 2; ++r) {
                CUDA_CHECK(cudaSetDevice(r));
                unsigned bad = 0;
                CUDA_CHECK(cudaMemcpy(&bad, errors[r], sizeof(bad), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaFree(errors[r]));
                std::printf("LL16 changing payload T=%d rank=%d mismatches=%u\n", T, r, bad);
                if (bad) return 1;
            }
        }
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaGraphExecDestroy(exec[r]));
            CUDA_CHECK(cudaStreamDestroy(st[r]));
            CUDA_CHECK(cudaFree(d_inj[r]));
            CUDA_CHECK(cudaFree(d_X[r]));
            CUDA_CHECK(cudaFree(d_hc[r]));
            CUDA_CHECK(cudaFree(d_Xn[r]));
        }
    }
    std::printf("PASS\n");
    return 0;
}
