#include "kernels/head/lm_head_b1.h"
#include "kernels/head/lm_head_q4.h"
#include "core/device.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace qwengine::kernels;

__global__ void ref_fp8_argmax(const uint8_t* codes, const __nv_bfloat16* scales,
                               const __nv_bfloat16* x, int N, int K, int T,
                               uint64_t* out_keys) {
    // Simple exact reference per token
    extern __shared__ float sm[];
    int tok = blockIdx.x;
    int tid = threadIdx.x;
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (int r = tid; r < N; r += blockDim.x) {
        float acc = 0.0f;
        const uint8_t* rp = codes + (int64_t)r * K;
        const __nv_bfloat16* xp = x + (int64_t)tok * K;
        for (int c = 0; c < K; ++c) {
            __nv_fp8_e4m3 f; f.__x = rp[c];
            acc = fmaf(__bfloat162float(__float2bfloat16_rn((float)f)), __bfloat162float(xp[c]), acc);
        }
        float v = acc * __bfloat162float(scales[r]);
        if (v > bv || (v == bv && r < bi)) { bv = v; bi = r; }
    }
    sm[tid] = bv;
    int* smi = (int*)(sm + blockDim.x);
    smi[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (sm[tid + s] > sm[tid] || (sm[tid + s] == sm[tid] && smi[tid + s] < smi[tid])) {
                sm[tid] = sm[tid + s]; smi[tid] = smi[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        uint32_t bits = __float_as_uint(sm[0]);
        uint32_t ord  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        out_keys[tok] = ((uint64_t)ord << 32) | (uint64_t)(0xffffffffu - (uint32_t)smi[0]);
    }
}

int main(int argc, char** argv) {
    constexpr int N = 124160, K = 2048, MAXT = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.017f);
    std::vector<uint8_t> h_codes((size_t)N * K);
    std::vector<__nv_bfloat16> h_scales(N);
    std::vector<float> h_w_row(K);
    for (int r = 0; r < N; ++r) {
        float am = 0.0f;
        for (int c = 0; c < K; ++c) { h_w_row[c] = nd(rng); am = std::max(am, std::fabs(h_w_row[c])); }
        float sc = am / 448.0f;
        h_scales[r] = __float2bfloat16(sc);
        float inv = sc > 0 ? 1.0f / sc : 0.0f;
        for (int c = 0; c < K; ++c) {
            __nv_fp8_e4m3 f(h_w_row[c] * inv);
            h_codes[(size_t)r * K + c] = f.__x;
        }
    }
    // Realistic x vectors correlated with a winning vocab row (margin ~12-25)
    std::vector<__nv_bfloat16> h_x((size_t)MAXT * K);
    for (int t = 0; t < MAXT; ++t) {
        int win = (t * 1931 + 77) % N;
        float sc = __bfloat162float(h_scales[win]);
        for (int c = 0; c < K; ++c) {
            __nv_fp8_e4m3 f; f.__x = h_codes[(size_t)win * K + c];
            float v = 25.0f * ((float)f * sc) + 0.4f * nd(rng) * 30.0f;
            h_x[(size_t)t * K + c] = __float2bfloat16(v);
        }
    }

    uint8_t* d_codes; __nv_bfloat16 *d_scales, *d_x;
    uint64_t *d_ref, *d_q4k, *d_b1k;
    cudaMalloc(&d_codes, (size_t)N * K);
    cudaMalloc(&d_scales, N * 2);
    cudaMalloc(&d_x, (size_t)MAXT * K * 2);
    cudaMalloc(&d_ref, MAXT * 8);
    cudaMalloc(&d_q4k, MAXT * 8);
    cudaMalloc(&d_b1k, MAXT * 8);
    cudaMemcpy(d_codes, h_codes.data(), (size_t)N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, h_scales.data(), N * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), (size_t)MAXT * K * 2, cudaMemcpyHostToDevice);

    // Build Q4 and B1 weights
    void *d_q4_buf, *d_b1_buf, *d_xpack;
    float *d_cv; int32_t *d_ci;
    cudaMalloc(&d_q4_buf, lm_head_q4_bytes(N, K));
    cudaMalloc(&d_b1_buf, lm_head_b1_bytes(N, K));
    cudaMalloc(&d_xpack, std::max(kHead4XPackBytes, kHeadB1XPackBytes));
    cudaMalloc(&d_cv, MAXT * kHead4CandPerTok * 4);
    cudaMalloc(&d_ci, MAXT * kHead4CandPerTok * 4);

    LmHeadQ4Weight q4{(const uint4*)d_q4_buf, (const __nv_bfloat16*)((char*)d_q4_buf + ((lm_head_q4_q_bytes(N,K)+255)&~255)), N, K};
    quantize_fp8_to_lm_head_q4(d_codes, d_scales, N, K, (uint4*)q4.q, (__nv_bfloat16*)q4.s, 0);

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    LmHeadB1Weight b1{(const uint4*)d_b1_buf, (const __half2*)((char*)d_b1_buf + ((lm_head_b1_planes_bytes(N,K)+255)&~255)), N, K};
    quantize_fp8_to_lm_head_b1(d_codes, d_scales, N, K, (uint4*)b1.planes, (__half2*)b1.scales, 0);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float qms = 0; cudaEventElapsedTime(&qms, e0, e1);
    printf("B1 quantize [124160x2048] (%.2f MiB vs Q4 %.2f MiB): %.2f ms\n",
           lm_head_b1_bytes(N,K)/(1024.0*1024.0), lm_head_q4_bytes(N,K)/(1024.0*1024.0), qms);

    // Wave C strict contract witness. Use production N, K and the real full FP8 reference.
    // Adjacent +/- pairs make every column mean zero. All four rows share one warp.
    if (argc == 2 && std::strcmp(argv[1], "--strict-b1") == 0) {
        std::fill(h_codes.begin(), h_codes.end(), uint8_t(0));
        std::fill(h_scales.begin(), h_scales.end(), __float2bfloat16(1.0f));
        std::fill(h_x.begin(), h_x.end(), __float2bfloat16(1.0f));
        for (int c = 0; c < K; ++c) {
            h_codes[c] = c < 256 ? 0x50 : 0x28; // 8, 0.25 (E4M3)
            h_codes[K+c] = h_codes[c] ^ 0x80;
            h_codes[2*K+c] = 0x30;              // 0.5
            h_codes[3*K+c] = 0xb0;              // -0.5
        }
        CUDA_CHECK(cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scales, h_scales.data(), N * sizeof(h_scales[0]), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(h_x[0]), cudaMemcpyHostToDevice));
        quantize_fp8_to_lm_head_b1(d_codes, d_scales, N, K, (uint4*)b1.planes, (__half2*)b1.scales, 0);
        ref_fp8_argmax<<<1, 256, 256*8>>>(d_codes, d_scales, d_x, N, K, 1, d_ref);
        CUDA_CHECK(cudaGetLastError());
        uint64_t ref = 0;
        CUDA_CHECK(cudaMemcpy(&ref, d_ref, sizeof(ref), cudaMemcpyDeviceToHost));
        if (uint32_t(ref) != 0xffffffffu) { std::fprintf(stderr, "invalid FP8 witness\n"); return 2; }
        int mismatches = 0;
        for (int T : {1, 8, 16, 31, 32, 33, 63, 64, 65, 96, 127, 128}) {
            CUDA_CHECK(cudaMemset(d_b1k, 0, T * sizeof(uint64_t)));
            lm_head_b1_screen_rescore_argmax(b1, d_codes, d_scales, d_x, T,
                d_xpack, d_cv, d_ci, d_b1k, 0);
            std::vector<uint64_t> got(T);
            CUDA_CHECK(cudaMemcpy(got.data(), d_b1k, T * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            int bad = 0;
            for (auto key : got) bad += uint32_t(key) != uint32_t(ref);
            std::printf("WaveC strict B1 T=%d ref_id=0 first_id=%u mismatches=%d\n",
                        T, unsigned(0xffffffffu - uint32_t(got[0])), bad);
            mismatches += bad;
        }
        return mismatches != 0;
    }

    ref_fp8_argmax<<<MAXT, 256, 256*8>>>(d_codes, d_scales, d_x, N, K, MAXT, d_ref);
    cudaDeviceSynchronize();
    std::vector<uint64_t> h_ref(MAXT), h_q4(MAXT), h_b1(MAXT);
    cudaMemcpy(h_ref.data(), d_ref, MAXT * 8, cudaMemcpyDeviceToHost);

    for (int T : {1, 2, 4, 8, 12, 16, 24, 32, 64}) {
        // Warmup
        for (int i = 0; i < 5; ++i) {
            lm_head_q4_screen_rescore_argmax(q4, d_codes, d_scales, d_x, T, (uint4*)d_xpack, d_cv, d_ci, d_q4k, 0);
            lm_head_b1_screen_rescore_argmax(b1, d_codes, d_scales, d_x, T, d_xpack, d_cv, d_ci, d_b1k, 0);
        }
        cudaDeviceSynchronize();
        cudaMemcpy(h_q4.data(), d_q4k, T * 8, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_b1.data(), d_b1k, T * 8, cudaMemcpyDeviceToHost);
        int m_q4 = 0, m_b1 = 0;
        for (int t = 0; t < T; ++t) {
            if ((uint32_t)(0xffffffffu - (uint32_t)h_q4[t]) == (uint32_t)(0xffffffffu - (uint32_t)h_ref[t])) ++m_q4;
            if ((uint32_t)(0xffffffffu - (uint32_t)h_b1[t]) == (uint32_t)(0xffffffffu - (uint32_t)h_ref[t])) ++m_b1;
        }
        constexpr int ITERS = 40;
        cudaEventRecord(e0);
        for (int i = 0; i < ITERS; ++i)
            lm_head_q4_screen_rescore_argmax(q4, d_codes, d_scales, d_x, T, (uint4*)d_xpack, d_cv, d_ci, d_q4k, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float t_q4 = 0; cudaEventElapsedTime(&t_q4, e0, e1); t_q4 = t_q4 * 1000.0f / ITERS;

        cudaEventRecord(e0);
        for (int i = 0; i < ITERS; ++i)
            lm_head_b1_screen_rescore_argmax(b1, d_codes, d_scales, d_x, T, d_xpack, d_cv, d_ci, d_b1k, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float t_b1 = 0; cudaEventElapsedTime(&t_b1, e0, e1); t_b1 = t_b1 * 1000.0f / ITERS;

        printf("T=%2d: Q4=%5.1f us (%2d/%2d) | B1=%5.1f us (%2d/%2d) | delta=%+6.1f us (%.2fx)\n",
               T, t_q4, m_q4, T, t_b1, m_b1, T, t_b1 - t_q4, t_q4 / t_b1);
    }
    return 0;
}
