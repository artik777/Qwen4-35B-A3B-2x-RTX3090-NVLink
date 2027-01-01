# Credits & Upstream Lineage

This repository is a pure **C++20 / CUDA (`sm_86`, CUDA `13.5.79`)** TP=2 + NVLink inference engine for **`Qwen4-35B-A3B`** on **2× NVIDIA RTX 3090 (24 GiB each, NVLink `NV4`, strictly 250.00 W/card)**, built upon the Apache-2.0 `qwengine` codebase with dedicated Ampere SM86 TP=2 + NVLink collectives, DP=2 sharded DFlash-2 drafting, and unified `INT8_H64` + FP16-acc NVFP4 MoE kernels.

## Upstream Engine Lineage (Apache License 2.0)

Every file adapted from upstream retains its original provenance header and license notice. The full Apache-2.0 license text is preserved unchanged in [`LICENSE`](LICENSE) and full upstream attributions are preserved in [`NOTICE`](NOTICE):

- **[`satellitedown/qwengine`](https://github.com/satellitedown/qwengine)** (Apache-2.0) — base single-GPU C++20/CUDA inference engine for Qwen4-35B-A3B (GDN, QSA, NVFP4 MoE, PLE, FP8/INT8 linear registry, DFlash-2 integration, and OpenAI-compatible HTTP/SSE server).
- **[`satellitedown/fngine`](https://github.com/satellitedown/fngine)** (Apache-2.0) — upstream kernel & runtime foundations.
- **[`satellitedown/ingine-batch`](https://github.com/satellitedown/ingine-batch)** & **[`satellitedown/inkling-2-mini-abliterated-ingine`](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine)** (Apache-2.0) — continuous batching & speculative verification foundations.
- **[`satellitedown/cinference`](https://github.com/satellitedown/cinference)** (Apache-2.0) — FP8/INT8 GEMV, K-split, and MMA linear schedules.
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** (Apache-2.0) — upstream lineage of Cinference.

## Additional Algorithmic & Kernel Credits (MIT License)

- **[`bpx03/QEngine`](https://github.com/bpx03/QEngine)** (Copyright (c) 2026 Krzysztof Jagus, MIT License) — INT4-g128 MMA-aligned nibble dequantization (`dequant_w4`), B-fragment activation packing (`xpack`), and two-stage `head4r` LM-head screening concept adapted for GPU-VRAM exact FP8 top-32 rescoring in `src/kernels/head/lm_head_q4.{h,cu}` (1-barrier warp-level top-4 screen, zero full-vocab logits writeout); and the Two-Half Context-Parallel Prefill ("D3") concept adapted for NVLink4 P2P with bidirectional CUDA VMM access, resident peer NVFP4 expert caching, 2-slot async P2P expert streaming, fused INT8-H64 A8 pre-quantization (`v2.6.0`); and the FP16 (`__half`) GDN recurrent state storage with FP32 register recurrence concept (`FLASH_STATE16`) adapted for bit-exact deferred fold in `src/kernels/gdn/` (`v2.11.0`).

## Models, Quantization & Speculative Drafter

- **Base Model Architecture:** Qwen4-35B-A3B (40 layers: 30 Gated DeltaNet + 10 Qwen Sparse Attention, 4 gated-residual streams, 256 NVFP4 routed experts + 1 shared expert, 19.07 GiB FP8/INT4 PLE n-gram table).
- **Target Weights:** NVIDIA ModelOpt `MIXED_PRECISION` QAD (`NVFP4 group_size=16` routed experts + FP8 PLE + BF16 dense/QSA) converted for SM86 with Pi-adapter merge and surgical rank-1/2 SVD abliteration (`Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc`).
- **Speculative Drafter:** Wave-7 on-policy **DFlash-2** block-diffusion drafter (`qwen4-dflash2-dari-d10-w7-onpolicy`, 5 layers, `block=8`, `taps=[19,23,27,31,35]`, `window=2048`).

## Vendored Third-Party Libraries (MIT License)

All vendored dependencies in `third_party/` retain their original copyright and license texts:

- **cpp-httplib** (`third_party/cpp-httplib/LICENSE`) — Copyright (c) 2017 yhirose, MIT License.
- **llama-jinja** (`third_party/llama-jinja/LICENSE`) — Copyright (c) 2023–2026 The ggml authors, MIT License.
- **nlohmann/json** (`third_party/nlohmann/LICENSE.MIT`) — Copyright (c) 2013–2025 Niels Lohmann, MIT License.
- **spdlog** & bundled **fmt** (`third_party/spdlog/LICENSE`) — Copyright (c) 2016–present Gabi Melman and spdlog contributors, MIT License.

## License

This repository is distributed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)), honoring the upstream license and [`NOTICE`](NOTICE) requirements of `qwengine` and its lineage.

- **`bpx03/QEngine` (MIT License)** — tagged low-latency LL16 NVLink AllReduce concept (`comm_ll16.cuh`), adapted as the zero-SMEM `uint4+uint2` LL16 path in `src/kernels/comm/nvlink_tp2.cu` (v2.12.0).
- **`bpx03/QEngine` (MIT License)** — single-read activation MoE Down prefill concept (`k_moe_dn_q2` in `moe_prefill_quant.cuh`), adapted as `wgemm_i8_down_single_act_kernel` in `src/kernels/moe/moe_prefill.cu` (v3.0.0).
