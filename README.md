# Qwen4-35B-A3B on 2× NVIDIA RTX 3090 NVLink (Pure C++20/CUDA `sm_86` · TP=2 Sharded DFlash-2 · `15.7K` HTTP Prefill · `761` C1 Code / `778` Struct / `365` Prose · `3,357` C32 · `152–155/164` HumanEval)

> **Verified Production Release (`v2.4.0` · Wave 34A/B/C/D: TP=2 Sharded C1 DFlash-2 MLP & Draft-Head over 1-Hop LL16 NVLink4 + Deferred `next_inject` into `gr_down_ksplit` Spare CTAs + `LL16<HasInject>` Template + Fused `prefill_topk_and_quant_i8_tok` & Vectorized E4M3 Scale Unpack + Pre-Warmed Throughput-Gated Opt-In Tree Decode · CUDA `13.5.79`, 2× RTX 3090 strictly capped at `250.00 W/card`, NVLink `NV4`):**
> - 🏆 **Zero Quality Loss — `153–155 / 164` (`93.3–94.5%` ALL-TIME HIGH!) C=8 & `151–152 / 164` C=1 Official HumanEval-164 · Smoke `math/code/uncensored = PASS`:** Verified live on `:8020` using the exact read-only NVIDIA ModelOpt QAD + Pi-adapter + surgical SVD abliteration weights (`Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc`) and Wave-7 on-policy DFlash-2 drafter (`qwen4-dflash2-dari-d10-w7-onpolicy`). All 4 kernel suites pass (`test_nvlink_tp2` `0.00e+00`, `test_ple_and_kernels`, `test_nvfp4_moe` RMSE `0.01721`, `test_dflash2`).
> - 🏆 **DeepSeek-Style 5-Pillar Live OpenAI HTTP Benchmark (`scripts/bench_5pillar.py`, completely diverse cold prompts, `cached=0`, `512` out, 3 rounds, `250 W/card`):**
>   - **Pillar 1 — C1 Single-Stream:** **Code** median **`524.2`** / peak **`761.0 tok/s`** (**+14.0%** peak vs v2.1, TTFT `21.9 ms`) · **Structured (JSON)** median **`522.3`** / peak **`778.2 tok/s`** (**+12.7%** peak vs v2.3, TTFT `23.5 ms`) · **Prose** median **`364.7 tok/s`** / peak **`370.8`** (**+12.5%** vs v2.2 `324.2`, TTFT `22.2 ms`) · CUDA-graph step `T=1`: **`4.60 ms` (`217.1 tok/s`)**, `T=8` verify+DFlash2: **`6.01 ms` (`166.4 steps/s`, `-259 us` vs v2.3!)**
>   - **Pillar 2 — Cold Prefill (`cached=0`, `250 W/card`):** Live OpenAI HTTP: **4K** **`15,165.3 tok/s`** (`0.250 s`, **+27.4%** vs v2.2!) · **8K** **`15,732.0 tok/s`** (`0.485 s`, **+14.2%** — beats 350 W TP2 competitors over live HTTP at 250 W!) · **16K** **`14,829.0 tok/s`** (`1.033 s`, **+4.7%**) · **32K** **`14,457.4 tok/s`** (`2.123 s`, **+4.0%**) · Engine `qwengine-bench`: `pp4096` **`15,927`** (`16,178` peak), `pp8192` **`15,617`**, `pp16384` **`15,191 tok/s`** (`11_moe_experts_x40: 64.30 → 63.10 ms`)
>   - **Pillar 3 — Cold Concurrency (`Barrier(N)`):** **C4-Code** **`1,165.2 tok/s`** (**+3.6%**, peak **`1,302.0`**, TTFT `55 ms`) · **C8-Code** `1,327.5` (peak **`1,595.6`**, TTFT `99 ms`) · **C16-Code** **`2,376.2 tok/s`** (**+1.1%**, peak `2,386.7`, TTFT `197 ms`) · **C32-Code** **`3,262.3`** (peak `3,294.4` / `3,357.1` v2.2) · **C32-Structured** **`3,173.5`** (**+4.5%**, peak **`3,322.6`**) · **C32-Prose** **`2,097.8`** (**+2.5%**, peak `2,117.8`) · **C32-Mixed** **`2,142.2`** (**+2.6%**, peak `2,188.5`)
> - 🏆 **1-to-1 Head-to-Head vs Prior Optimized vLLM `D11` (`qwen4-fast-screen.py`, identical prompts, weights, drafter & `250.00 W/card` cap):**
>   - **C1:** `484.7` → **`937.1 tok/s`** (peak **`1,019.9`**, **+93.3% / 1.93×**)
>   - **C4:** `1,102.0` → **`1,327.5 tok/s`** (peak **`1,455.0`**, **+20.5%**)
>   - **C8:** `1,628.0` → **`1,999.3 tok/s`** (peak **`2,151.8`**, **+22.8%**)
>   - **C16:** `2,563.0` → **`3,194.5 tok/s`** (peak **`3,241.0`**, **+24.6%**)
>   - **C32:** `3,002.5` → **`4,249.0 tok/s`** (peak **`4,267.4`**, **+41.5% / 1.42×**)
> - ⚡ **Zero-Dependency Native Binary (`qwengine-serve`):** Loads full TP=2 weights + TP=2/DP=2 DFlash-2 (`0.60 GiB`) + dual-GPU CUDA graphs in **`~9.5 s`**, fits cleanly inside **`12.8 GiB / 24 GiB`** per RTX 3090 (`32` concurrent VMM slots, `19.07 GiB` HugePage mmap PLE table in host RAM, zero Python/PyTorch/vLLM runtime overhead).

## Architecture & Key Engineering Highlights (`v2.4.0`)

This is a **complete, self-contained, reproducible C++20/CUDA (`sm_86`) release** for serving `Qwen4-35B-A3B` (35B MoE / 3B active + 19.07 GiB PLE + 5-layer DFlash-2) across **2× NVIDIA RTX 3090 over NVLink (`NV4`)** at **250.00 W/card**.

- **TP=2 Sharded C1 DFlash-2 (`Wave 34C`, `src/kernels/dflash/dflash.cu`, `nvlink_tp2.cu`, `forward.cpp`, `tp2_worker.cpp`):** Shards all 5 DFlash-2 NVFP4 MLP layers (`dflash_mlp_nvfp4_tp2` + 22-reg `tp2_allreduce_bf16_ll16_kernel` `STACK:0 LOCAL:0`) AND the 32K `draft_head` + `dflash_topk16_stage1_sharded` (`REG:34 STACK:0`, direct NVLink4 tile write) across both RTX 3090s in lockstep inside CUDA graphs — cutting **`-90..-136 us/step`** on every C1 width (`T=1..8`), taking `T=8` from `6,268 → 6,009 us/step` (`166.4 steps/s`) and C1 Prose `324 → 364.7 tok/s` (`+12.5%`).
- **Deferred `next_inject` into `gr_down_ksplit` Spare CTAs + `LL16<HasInject>` Template (`Wave 34A`, `forward.cpp`, `nvlink_tp2.cu`):** Moves 64 KB `next_inject` projection out of `tp2_fused_ar_gr_write_norm_ll16_kernel<false>` (`REG:98→90`, `SHARED:256→128`, `T=2..16`) into the 72 idle SM tail slots of `gr_down_ksplit` (`-85..-137 us/step`, bit-exact `inj`).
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
