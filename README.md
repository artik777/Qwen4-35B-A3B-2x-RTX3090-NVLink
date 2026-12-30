# Qwen4-35B-A3B on 2× NVIDIA RTX 3090 NVLink (Pure C++20/CUDA `sm_86` · TP=2 + Hybrid DP=2 DFlash-2 · `1,071` C1 · `14.8K` Prefill · `4,195–4,310` C32 · `153/164` HumanEval)

> **Verified Production Release (`v2.0.0` · Unified `INT8_H64` + `SP-GR` + Hybrid `NVFP4/FP8` DP2-DFlash2 + `sm_86` PDL Fix + 8-CTA/SM GDN Batched + Direct P2P `T ≤ 512`, CUDA `13.5.79`, 2× RTX 3090 strictly capped at `250.00 W/card`, NVLink `NV4`):**
> - 🏆 **Zero Quality Loss (`153 / 164` HumanEval-164 · `93.3%` · Uncensored / Code / Math PASS):** Verified live on `:8020` using the exact read-only NVIDIA ModelOpt QAD + Pi-adapter + surgical SVD abliteration weights (`Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc`) and Wave-7 on-policy DFlash-2 drafter (`qwen4-dflash2-dari-d10-w7-onpolicy`).
> - 🏆 **1-to-1 Head-to-Head vs Prior Optimized vLLM `D11` (`qwen4-fast-screen.py`, identical prompts, weights, drafter & `250.00 W/card` cap):**
>   - **`SWARM_C1`:** `484.7` → **`899.1 tok/s`** (peak **`918.0`**, **+85.5% / 1.86×**)
>   - **`SWARM_C4`:** `1,102.0` → **`1,329.7 tok/s`** (peak **`1,531.3`**, **+20.7%**)
>   - **`SWARM_C8`:** `1,628.0` → **`1,904.8 tok/s`** (peak **`2,041.5`**, **+17.0%**)
>   - **`SWARM_C16`:** `2,563.0` → **`3,157.3 tok/s`** (peak **`3,238.6`**, **+23.2%**)
>   - **`SWARM_C32`:** `3,002.5` → **`4,195.1 tok/s`** (peak **`4,310.3`**, **+39.7% / 1.40×**)
> - 🏆 **5-Pillar Live OpenAI HTTP Benchmark (`scripts/bench_5pillar.py`, completely diverse cold prompts, `cached=0`, `512` out, 3 rounds):**
>   - **C1 Single-Stream:** **Code** `509.4 tok/s` (peak **`662.3`**, TTFT `21.9 ms`) · **Structured (JSON)** `479.1 tok/s` (peak **`631.0`**, TTFT `23.2 ms`) · **Prose** `305.7 tok/s` (peak `315.1`, TTFT `21.7 ms`) · `qwengine-bench coding-turn1`: **`1,042–1,071 tok/s`** (peak `1,108`)
>   - **Cold Prefill (`cached=0`, odd-chunk `SP-GR` aligned):** **4K** **`13,871.4 tok/s`** (`0.274 s`) · **8K** **`13,939.2 tok/s`** (`0.548 s`) · **16K** **`13,356.6 tok/s`** (`1.147 s`) · **32K** **`13,323.7 tok/s`** (`2.304 s`) · Engine `pp4096`: **`14,401–14,804 tok/s`**
>   - **Cold Concurrency (`Barrier(N)`):** **C4-Code** `1,082.8` (peak `1,220.8`) · **C8-Code** `1,427.5` (peak `1,518.6`) · **C16-Code** `2,388.9` (peak `2,467.1`) · **C32-Code** **`3,096.0`** (peak **`3,283.7`**) · **C32-Structured** **`3,051.9`** (peak **`3,165.3`**) · **C32-Prose** `2,051.3` · **C32-Mixed** `2,276.1` (peak `2,340.6`)
> - ⚡ **Zero-Dependency Native Binary (`qwengine-serve`):** Loads full TP=2 weights + Hybrid DP=2 DFlash-2 (`0.60 GiB`) + dual-GPU CUDA graphs in **`~9.2 s`**, fits cleanly inside **`12.5 GiB / 24 GiB`** per RTX 3090 (`32` concurrent VMM slots, `19.07 GiB` HugePage mmap PLE table in host RAM, zero Python/PyTorch/vLLM runtime overhead).

## Architecture & Key Engineering Highlights (`v2.0.0`)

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
