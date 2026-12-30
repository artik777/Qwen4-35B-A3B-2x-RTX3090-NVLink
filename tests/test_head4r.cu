#include "core/device.h"
#include "kernels/head/lm_head_q4.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using namespace qwengine::kernels;

int main() {
    constexpr int N = 124160;
    constexpr int K = 2048;
    constexpr int MaxT = 32;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.05f);

    // Build realistic BF16 weights + inputs, quantize to FP8 row-scaled (exact production format)
    std::vector<__nv_bfloat16> h_w(std::size_t(N) * K);
    for (auto& v : h_w) v = __float2bfloat16_rn(dist(rng));

    // Inject realistic peaked logit structure for every test token
    std::vector<__nv_bfloat16> h_x(std::size_t(MaxT) * K);
    for (auto& v : h_x) v = __float2bfloat16_rn(dist(rng) * 20.0f);

    // Make a few rows correlate strongly with each token (like real vocab top-K logits)
    for (int t = 0; t < MaxT; ++t) {
        int base_row = (t * 3791 + 137) % (N - 10);
        for (int c = 0; c < K; ++c) {
            float xv = __bfloat162float(h_x[std::size_t(t) * K + c]);
            h_w[std::size_t(base_row) * K + c]     = __float2bfloat16_rn(xv * 0.06f + dist(rng) * 0.3f);
            h_w[std::size_t(base_row + 1) * K + c] = __float2bfloat16_rn(xv * 0.059f + dist(rng) * 0.3f);
            h_w[std::size_t(base_row + 2) * K + c] = __float2bfloat16_rn(xv * 0.058f + dist(rng) * 0.3f);
        }
    }

    __nv_bfloat16 *d_w_bf16 = nullptr, *d_x = nullptr, *d_fp8_scales = nullptr;
    std::uint8_t* d_fp8_codes = nullptr;
    float* d_logits = nullptr;
    uint4* d_xpack = nullptr;
    float* d_cand_v = nullptr;
    std::int32_t* d_cand_i = nullptr;
    std::uint64_t* d_keys = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w_bf16, std::size_t(N) * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x, std::size_t(MaxT) * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_fp8_codes, std::size_t(N) * K));
    CUDA_CHECK(cudaMalloc(&d_fp8_scales, std::size_t(N) * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_logits, std::size_t(MaxT) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xpack, kHead4XPackBytes));
    CUDA_CHECK(cudaMalloc(&d_cand_v, std::size_t(MaxT) * kHead4CandPerTok * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cand_i, std::size_t(MaxT) * kHead4CandPerTok * sizeof(std::int32_t)));
    CUDA_CHECK(cudaMalloc(&d_keys, std::size_t(MaxT) * sizeof(std::uint64_t)));

    CUDA_CHECK(cudaMemcpy(d_w_bf16, h_w.data(), std::size_t(N) * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), std::size_t(MaxT) * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    quantize_bf16_to_fp8_row(d_w_bf16, N, K, d_fp8_codes, d_fp8_scales, st);
    CUDA_CHECK(cudaFree(d_w_bf16));

    // Quantize FP8 -> Q4 g128 MMA
    const std::size_t q4_bytes = lm_head_q4_bytes(N, K);
    const std::size_t q_off    = (lm_head_q4_q_bytes(N, K) + 255u) & ~std::size_t(255u);
    void* d_q4_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q4_buf, q4_bytes));
    auto* d_q4_q = static_cast<uint4*>(d_q4_buf);
    auto* d_q4_s = reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(d_q4_buf) + q_off);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, st));
    quantize_fp8_to_lm_head_q4(d_fp8_codes, d_fp8_scales, N, K, d_q4_q, d_q4_s, st);
    CUDA_CHECK(cudaEventRecord(ev1, st));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float q_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&q_ms, ev0, ev1));
    std::printf("Quantize FP8->Q4 [124160x2048] (%.2f MiB): %.2f ms\n", q4_bytes / (1024.0 * 1024.0), q_ms);

    LmHeadQ4Weight q4{d_q4_q, d_q4_s, N, K};

    // Reference full FP8 lm_head_local
    auto ep = linear_store_f32(d_logits);
    Fp8RowWeight fw{d_fp8_codes, d_fp8_scales, N, K};
    linear_fp8(d_x, MaxT, fw, ep, nullptr, 0, st, Fp8LinearPath::A16);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_logits(std::size_t(MaxT) * N);
    CUDA_CHECK(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<int> ref_ids(MaxT);
    std::vector<float> ref_vals(MaxT);
    for (int t = 0; t < MaxT; ++t) {
        const float* row = h_logits.data() + std::size_t(t) * N;
        int bi = 0;
        float bv = row[0];
        for (int i = 1; i < N; ++i) {
            if (row[i] > bv) { bv = row[i]; bi = i; }
        }
        ref_ids[t] = bi;
        ref_vals[t] = bv;
    }

    int failures = 0;
    for (int T : {1, 2, 4, 8, 12, 16, 24, 32}) {
        lm_head_q4_screen_rescore_argmax(q4, d_fp8_codes, d_fp8_scales, d_x, T, d_xpack, d_cand_v, d_cand_i, d_keys, st);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<std::uint64_t> h_keys(T);
        CUDA_CHECK(cudaMemcpy(h_keys.data(), d_keys, T * sizeof(std::uint64_t), cudaMemcpyDeviceToHost));

        int match = 0;
        float max_vdiff = 0.0f;
        for (int t = 0; t < T; ++t) {
            const std::uint32_t ord = static_cast<std::uint32_t>(h_keys[t] >> 32);
            const std::uint32_t bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
            float val;
            std::memcpy(&val, &bits, 4);
            const int id = static_cast<int>(0xffffffffu - static_cast<std::uint32_t>(h_keys[t]));
            if (id == ref_ids[t]) ++match;
            else {
                std::printf("  MISMATCH T=%d tok=%d: got id=%d (v=%.5f) vs ref id=%d (v=%.5f)\n",
                            T, t, id, val, ref_ids[t], ref_vals[t]);
                ++failures;
            }
            max_vdiff = std::max(max_vdiff, std::fabs(val - ref_vals[t]));
        }

        // Benchmark both paths (200 iters)
        constexpr int Iters = 20;
        for (int i = 0; i < 10; ++i) {
            linear_fp8(d_x, T, fw, ep, nullptr, 0, st, Fp8LinearPath::A16);
        }
        CUDA_CHECK(cudaEventRecord(ev0, st));
        for (int i = 0; i < Iters; ++i) {
            linear_fp8(d_x, T, fw, ep, nullptr, 0, st, Fp8LinearPath::A16);
        }
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float fp8_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&fp8_ms, ev0, ev1));

        for (int i = 0; i < 10; ++i) {
            lm_head_q4_screen_rescore_argmax(q4, d_fp8_codes, d_fp8_scales, d_x, T, d_xpack, d_cand_v, d_cand_i, d_keys, st);
        }
        CUDA_CHECK(cudaEventRecord(ev0, st));
        for (int i = 0; i < Iters; ++i) {
            lm_head_q4_screen_rescore_argmax(q4, d_fp8_codes, d_fp8_scales, d_x, T, d_xpack, d_cand_v, d_cand_i, d_keys, st);
        }
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float q4_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&q4_ms, ev0, ev1));

        std::printf("T=%2d: match=%d/%d max_vdiff=%.2e | FP8=%.1f us vs Q4+rescore=%.1f us (delta=%+.1f us, %.2fx)\n",
                    T, match, T, max_vdiff,
                    fp8_ms * 1000.0f / Iters, q4_ms * 1000.0f / Iters,
                    (q4_ms - fp8_ms) * 1000.0f / Iters, fp8_ms / q4_ms);
    }

    return failures == 0 ? 0 : 1;
}
