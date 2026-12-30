# Qwen4-35B-A3B on 2× NVIDIA RTX 3090 NVLink (Pure C++20/CUDA `sm_86` · TP=2 + Hybrid DP=2 DFlash-2 · `16.2K` Prefill · `731` C1 Code · `3,357` C32-Code · `152–154/164` HumanEval)

> **Verified Production Release (`v2.3.0` · Wave 32B/D/E + Wave 33A/C: Per-Token W4A8 MoE Up + Startup 4K Prefill Warmup + Relaxed-Spin SP-GR Barriers + W4A8 INT8 Tensor-Core MoE Prefill + 8-Token INT8-TC QSA Sparse/Dense Prefill + Direct-BF16 NVFP4 Decode + SM86 `redux.sync` O(1) Compact MoE + Deterministic Split-U `moe_down` + 1-Hop LL16 NVLink4 Push `4.00–4.56 us/AR`, CUDA `13.5.79`, 2× RTX 3090 strictly capped at `250.00 W/card`, NVLink `NV4`):**
> - 🏆 **Zero Quality Loss — `152 / 164` (`92.7%`) C=1 & **`154 / 164` (`93.9%`)** C=8 Official HumanEval-164 (`v2.2.0`: `153/164` both) · Smoke `math/code/uncensored = PASS`:** Verified live on `:8020` using the exact read-only NVIDIA ModelOpt QAD + Pi-adapter + surgical SVD abliteration weights (`Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc`) and Wave-7 on-policy DFlash-2 drafter (`qwen4-dflash2-dari-d10-w7-onpolicy`).
> - 🏆 **DeepSeek-Style 5-Pillar Live OpenAI HTTP Benchmark (`scripts/bench_5pillar.py`, completely diverse cold prompts, `cached=0`, `512` out, 3 rounds):**
>   - **Pillar 1 — C1 Single-Stream:** **Code** peak **`731.1 tok/s`** (**+9.5%** vs v2.1, mean `571.0`, median `491.5`, TTFT `22.6 ms`) · **Structured (JSON)** **`516.7 tok/s`** (**+3.6%**, peak **`690.5`**, TTFT `22.9 ms`) · **Prose** **`324.2 tok/s`** (peak **`344.8`**, TTFT `21.1 ms`) · CUDA-graph step `T=1`: **`4.69 ms` (`213.3 tok/s`)**, `T=8` verify+DFlash2: **`6.17 ms` (`162.1 steps/s`)**
>   - **Pillar 2 — Cold Prefill (`cached=0`, `250 W/card`):** Engine `qwengine-bench`: **`pp4096` `16,178 tok/s`** (+8.2% vs v2.1) · **`pp8192` `15,584 tok/s`** (+7.9%) · **`pp16384` `15,198 tok/s`** (+8.8%) · Live OpenAI HTTP: **4K** **`11,901.6 tok/s`** (`0.319 s`, **+24.0%**) · **8K** **`13,772.3 tok/s`** (`0.555 s`, **+8.2%**) · **16K** **`14,168.3 tok/s`** (`1.081 s`, **+2.5%**) · **32K** **`13,959.3 tok/s`** (`2.199 s`, **+4.7%**)
>   - **Pillar 3 — Cold Concurrency (`Barrier(N)`):** **C4-Code** **`1,125.2 tok/s`** (**+13.7%**, peak `1,159.7`, TTFT `53 ms`) · **C8-Code** **`1,511.6 tok/s`** (**+2.3%**, peak `1,534.6`, TTFT `99 ms`) · **C16-Code** **`2,350.3 tok/s`** (**+3.3%**, peak **`2,476.6`**, TTFT `199 ms`) · **C32-Code** **`3,304.0 tok/s`** (**+1.6%**, peak **`3,357.1`**, TTFT `307 ms`) · **C32-Structured** `3,036.7` (peak `3,122.2`) · **C32-Prose** `2,047.3` (peak `2,079.2`) · **C32-Mixed** `2,088.6` (peak `2,161.1`)
> - 🏆 **1-to-1 Head-to-Head vs Prior Optimized vLLM `D11` (`qwen4-fast-screen.py`, identical prompts, weights, drafter & `250.00 W/card` cap):**
>   - **C1:** `484.7` → **`937.1 tok/s`** (peak **`1,019.9`**, **+93.3% / 1.93×**)
>   - **C4:** `1,102.0` → **`1,327.5 tok/s`** (peak **`1,455.0`**, **+20.5%**)
>   - **C8:** `1,628.0` → **`1,999.3 tok/s`** (peak **`2,151.8`**, **+22.8%**)
>   - **C16:** `2,563.0` → **`3,194.5 tok/s`** (peak **`3,241.0`**, **+24.6%**)
>   - **C32:** `3,002.5` → **`4,249.0 tok/s`** (peak **`4,267.4`**, **+41.5% / 1.42×**)
> - ⚡ **Zero-Dependency Native Binary (`qwengine-serve`):** Loads full TP=2 weights + Hybrid DP=2 DFlash-2 (`0.60 GiB`) + dual-GPU CUDA graphs in **`~9.3 s`**, fits cleanly inside **`12.5 GiB / 24 GiB`** per RTX 3090 (`32` concurrent VMM slots, `19.07 GiB` HugePage mmap PLE table in host RAM, zero Python/PyTorch/vLLM runtime overhead).

## Architecture & Key Engineering Highlights (`v2.3.0`)

This is a **complete, self-contained, reproducible C++20/CUDA (`sm_86`) release** for serving `Qwen4-35B-A3B` (35B MoE / 3B active + 19.07 GiB PLE + 5-layer DFlash-2) across **2× NVIDIA RTX 3090 over NVLink (`NV4`)** at **250.00 W/card**.

- **W4A8 INT8 Tensor-Core (`m16n8k32`, 284 TOPS) NVFP4 MoE Prefill (`src/kernels/moe/moe_prefill.cu`, `nvfp4_codec.cuh`, `mma.cuh`):** Exact `E2M1 × 20` integer LUT dequantization + biased `0x4B400000` `mma_s8_bias` (`REG:125–127`, `STACK:0 LOCAL:0`), slashing `11_moe_experts_x40` **`-18.6%`** (`80.34 → 65.43 ms`, `-14.91 ms`).
- **8-Token INT8-TC QSA Sparse & Dense Prefill (`src/kernels/qsa/attention.cu`):** Upfront 32 KB union bitmap (`u_list` up to 128K ctx), 1-`HFMA2` constant-scale `E4M3 → INT8` key unpack, permanent `Q` register preload, warp-shuffle softmax + `movmatrix.m8n8.trans.b16`, lossless `-24.0` log2 tile-skip, and exact FP16-TC `PV` (`qsa_attention_oct_sparse`: **`2.20×` faster**, `2,345 → 1,066 us/layer`, `STACK:0 LOCAL:0`; verified 100% exact on 8.4K needle-in-haystack + `153/164` HumanEval-164).
- **Direct-BF16 NVFP4 Decode + SM86 `redux.sync` O(1) Compact MoE + Split-U `moe_down` (`src/kernels/moe/moe_decode.cu`, `src/kernels/dflash/dflash.cu`):** Native `sm_86` `HFMA2.BF16_V2` (`__hmul2`) bit-exact NVFP4 decode (`1.94e-7` RMSE), hardware `__reduce_max_sync` / `__reduce_min_sync` exact Top-8 + single-CTA O(1) parallel expert compaction (`uexp/umask/nuniq`), pre-compacted `moe_up` (`-26.0%`, `1,212 → 896 us`), and deterministic Split-U TP2 `moe_down` (`-40.9%`, `985 → 582 us`, hitting theoretical DRAM BW floor, `REG:90 STACK:0`).
- **1-Hop LL16 NVLink4 Push (`src/kernels/comm/nvlink_tp2.{h,cu}`):** Eliminates the 2-hop flag + remote-read RTT for `T ≤ 16`: each thread pushes 4 atomic 64-bit `{bf16x2, tag}` packets over NVLink4 via `st.relaxed.sys.global.u64`, overlaps flight with loading `X`/`next_hc_norm` and prefetching `next_inject`, then polls local L2 via `ld.relaxed.sys.global.u64` (**`4.00–4.56 us/AR`**, `-27% to -32%` vs 2-hop, **`0.00e+00`** r0/r1 & ref diff, `STACK:0`).
- **`sm_86` PDL Coherency Fix, Hybrid `NVFP4/FP8` DP=2 DFlash-2, `SP-GR` + Direct P2P (`T ≤ 512`), 8-CTA/SM Streaming GDN, and Lossless Tree Verify:** Preserved and integrated from `v2.0.0–v2.1.0`.

## Hardware & Software Environment

| Component | Specification |
|---|---|
| GPUs | 2× NVIDIA GeForce RTX 3090 (`sm_86`, 24 GiB GDDR6X each, strictly power-capped at **`250.00 W/card`**) |
| Interconnect | NVLink Bridge (`NV4`, `~56 GB/s` unidirectional / `~112 GB/s` bidirectional P2P) |
| Host CPU / RAM | AMD Ryzen Threadripper PRO 3975WX (32C/64T), 125 GiB DDR4 (HugePage NUMA-interleaved PLE) |
| Toolchain | CUDA `13.5.79`, GCC/C++20, CMake + Ninja (`tp2-sm86` preset) |
| Target Weights | `Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc` (read-only) |
| Drafter Weights | `qwen4-dflash2-dari-d10-w7-onpolicy` (Wave-7 on-policy DFlash-2, 5 layers, `block=8`, read-only) |

## Quick Start

### 1. Build (`CUDA 13.5+`, 2× RTX 3090 `sm_86`)

```bash
./scripts/build.sh
```

Produces in `build-tp2-sm86/`:
- `apps/qwengine-serve` — OpenAI-compatible HTTP/SSE server (TP=2 + Hybrid DP=2 DFlash-2)
- `apps/qwengine-bench` — C1 & prefill throughput benchmark
- `apps/qwengine-profile` — per-stage CUDA timing profiler
- `tests/test_nvlink_tp2`, `tests/test_nvfp4_moe`, `tests/test_ple_and_kernels` — kernel verification suites

### 2. Launch Unified Production Server (`:8020`)

```bash
MODEL_DIR=/path/to/Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc DFLASH_DIR=/path/to/qwen4-dflash2-dari-d10-w7-onpolicy ./launch/start.sh
```

### 3. Run Kernel Tests & 5-Pillar Live Benchmark

```bash
./build-tp2-sm86/tests/test_nvlink_tp2
./build-tp2-sm86/tests/test_nvfp4_moe
./build-tp2-sm86/tests/test_ple_and_kernels

python3 scripts/bench_5pillar.py --base http://127.0.0.1:8020 --model qwen4-35b-a3b --rounds 3
```

See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the complete optimization wave log and reverted negative results, and [`CREDITS.md`](CREDITS.md) / [`NOTICE`](NOTICE) for full upstream licensing and attribution.
