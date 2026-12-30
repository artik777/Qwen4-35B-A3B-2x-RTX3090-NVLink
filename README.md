# Qwen4-35B-A3B on 2× NVIDIA RTX 3090 NVLink (Pure C++20/CUDA `sm_86` · TP=2 + Hybrid DP=2 DFlash-2 · `1,097` C1 · `15.0K` Prefill · `3,252–4,267` C32 · `152–153/164` HumanEval)

> **Verified Production Release (`v2.1.0` · Wave 31A–D: Bit-Exact PRMT INT8 Codec + SMEM-Staged H64 GR + `5.68 us` NVLink AR + Worker-Published PLE + INT8-H64 DFlash-2 + `TM=32` Zero-Spill MoE + QSA Sparse Overlap + Fused `gdn_out_norm_a8` + Native `block=16` Support, CUDA `13.5.79`, 2× RTX 3090 strictly capped at `250.00 W/card`, NVLink `NV4`):**
> - 🏆 **Zero Quality Loss (`152 / 164` HumanEval-164 C=1 & C=8 · `92.7%` · `153/164` per-kernel parity · Uncensored / Code / Math PASS):** Verified live on `:8020` using the exact read-only NVIDIA ModelOpt QAD + Pi-adapter + surgical SVD abliteration weights (`Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc`) and Wave-7 on-policy DFlash-2 drafter (`qwen4-dflash2-dari-d10-w7-onpolicy`).
> - 🏆 **DeepSeek-Style 5-Pillar Live OpenAI HTTP Benchmark (`scripts/bench_5pillar.py`, completely diverse cold prompts, `cached=0`, `512` out, 3 rounds):**
>   - **C1 Single-Stream:** **Code** **`559.9 tok/s`** (**+9.9%** vs v2.0, peak **`667.6`**, TTFT `20.9 ms`) · **Structured (JSON)** **`498.6 tok/s`** (**+4.1%**, peak **`708.8`**, TTFT `22.3 ms`) · **Prose** **`320.3 tok/s`** (**+4.8%**, peak **`380.3`**, TTFT `21.9 ms`) · `qwengine-bench coding-turn1`: **`1,097.3 tok/s`** (`coding-turn2`: **`795.0 tok/s`**, **+13.4%**)
>   - **Cold Prefill (`cached=0`, `250 W/card`):** Engine `pp4096`: **`14,948–15,012 tok/s`** (peak **`15.7K`**) · `pp8192`: **`14,449 tok/s`** · `pp16384`: **`13,965 tok/s`** · Live HTTP **16K** **`13,825.3 tok/s`** (`1.108 s`, **+3.5%**) · **32K** **`13,335.9 tok/s`** (`2.302 s`)
>   - **Cold Concurrency (`Barrier(N)`):** **C4-Code** `989.7` (peak `1,167.0`) · **C8-Code** **`1,477.4`** (peak `1,546.5`) · **C16-Code** `2,274.4` (peak `2,316.7`) · **C32-Code** **`3,251.8 tok/s`** (**+5.0%**, peak **`3,334.4`**) · **C32-Structured** **`3,136.0 tok/s`** (**+2.8%**, peak **`3,235.7`**) · **C32-Prose** `2,050.8` (peak `2,116.6`) · **C32-Mixed** `2,224.1`
> - 🏆 **1-to-1 Head-to-Head vs Prior Optimized vLLM `D11` (`qwen4-fast-screen.py`, identical prompts, weights, drafter & `250.00 W/card` cap):**
>   - **C1:** `484.7` → **`937.1 tok/s`** (peak **`1,019.9`**, **+93.3% / 1.93×**)
>   - **C4:** `1,102.0` → **`1,327.5 tok/s`** (peak **`1,455.0`**, **+20.5%**)
>   - **C8:** `1,628.0` → **`1,999.3 tok/s`** (peak **`2,151.8`**, **+22.8%**)
>   - **C16:** `2,563.0` → **`3,194.5 tok/s`** (peak **`3,241.0`**, **+24.6%**)
>   - **C32:** `3,002.5` → **`4,249.0 tok/s`** (peak **`4,267.4`**, **+41.5% / 1.42×**)
> - ⚡ **Zero-Dependency Native Binary (`qwengine-serve`):** Loads full TP=2 weights + Hybrid DP=2 DFlash-2 (`0.60 GiB`) + dual-GPU CUDA graphs in **`~9.2 s`**, fits cleanly inside **`12.5 GiB / 24 GiB`** per RTX 3090 (`32` concurrent VMM slots, `19.07 GiB` HugePage mmap PLE table in host RAM, zero Python/PyTorch/vLLM runtime overhead).

## Architecture & Key Engineering Highlights (`v2.1.0`)

This is a **complete, self-contained, reproducible C++20/CUDA (`sm_86`) release** for serving `Qwen4-35B-A3B` (35B MoE / 3B active + 19.07 GiB PLE + 5-layer DFlash-2) across **2× NVIDIA RTX 3090 over NVLink (`NV4`)** at **250.00 W/card**.

- **`sm_86` PDL Coherency & Uniformity Fix (`src/kernels/common/pdl.cuh`):** Guarded Hopper-only `pdl_load_settled` / `pdl_coherent` PTX (`ld.relaxed.gpu.global` / inline-asm provenance barriers) behind `#if __CUDA_ARCH__ >= 900`, restoring L1 caching and `nvcc` warp-uniformity proofs across all Ampere kernels (**`-665 us/step`** on C1 decode).
- **Hybrid `NVFP4 / FP8` DP=2 DFlash-2 Drafting (`QWENGINE_DFLASH_FP4=2`):** Loads both NVFP4 (`167.9 MiB`) and FP8 (`255.2 MiB`) drafter weights across both GPUs (`611.7 MiB` total). Single-stream C1 uses ultra-fast NVFP4 DFlash-2 (`+7–10%` on C1 Code/Structured), while batched concurrency (`C4–C32`) uses higher-acceptance FP8 DFlash-2 sharded 50/50 over DP=2 (`+7–10%` across C4–C32).
- **Single-Process NVLink TP=2 + BF16 Partial Exchange (`src/kernels/comm/nvlink_tp2.*`):** Dedicated GPU-1 lockstep worker with fused `AllReduce + GR residual write + next-layer RMSNorm` (`7.52 us/AR` @ T=1, `7.55 us/AR` @ T=8, `0.00e+00` r0/r1 diff), fused Block-Argmax directly inside `lm_head_local`, and **Direct P2P NVLink scatter (`T ≤ 512`)** with L2-coherent `ld.global.cg.v4.u32` peer reads (`+6%` on C32).
- **Sequence-Parallel Gated Residuals (`SP-GR`) + `allgather_x` Skip + Odd-Chunk Alignment:** Halves GR compute and HBM traffic across layers 1..39, fuses in-register `H64 + per-token INT8` quantization into Reduce-Scatter, replaces full `67.11 MB` `tp2_allgather_x_f32` with `32 KB` last-row gather (or zero on intermediate chunks / `prefill_only`), and splits odd-length prompts (`T-1` + `1`) so `SP-GR` stays active on 100% of real-world prompts.
- **8-CTA/SM Streaming `gdn_staged_batched_kernel` (`src/kernels/gdn/recurrent.{cuh,cu}`):** Halves shared memory (`9.0 KB → 4.5 KB`) via `MaxTokens=8` + `IdentityColMap=true`, hits `REG:64 / STACK:0 / LOCAL:0` (8 CTAs/SM on `sm_86`), uses `.cs` streaming state/record stores to protect L2, overlaps `cp_async(query_raw)` with the 33.55 MB state load, and coalesces output stores to 64-bit `uint2`.
- **Full Lossless Tree Verify Engine (Opt-In `QWENGINE_TREE_MODE=1`):** Complete DFS tree-verify support across GDN (`s_ckpt[3]` SMEM stack + `col_map_lo/hi`), PLE (dilation-3 ancestor walk), QSA (ancestor mask + in-place KV compaction), and DFlash-2 (`100.000%` character-exact parity vs linear verify).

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
