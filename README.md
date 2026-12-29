# Qwen4-35B-A3B on 2× NVIDIA RTX 3090 NVLink (Pure C++20/CUDA `sm_86` · TP=2 + DP=2 DFlash-2 · `1,052–1,082` C1 · `15.4K` Prefill · `3,421` C32 · `152/164` HumanEval)

> **Verified Production Release (`v1.1.0` · Unified `INT8_H64` + `SP-GR` + `DP2-DFlash2` + Fused Block-Argmax `lm_head`, CUDA `13.5.79`, 2× RTX 3090 strictly capped at `250.00 W/card`, NVLink `NV4`):**
> - 🏆 **Zero Quality Loss (`152 / 164` HumanEval-164 in `20.1 s` · `10 / 10` Code · `8 / 8` Uncensored):** Verified live on `:8020` using the exact read-only NVIDIA ModelOpt QAD + Pi-adapter + surgical SVD abliteration weights (`Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc`) and Wave-7 on-policy DFlash-2 drafter (`qwen4-dflash2-dari-d10-w7-onpolicy`).
> - 🏆 **C1 Single-Stream Decode (`250 W/card`):** **`1,051.58 ± 8.63 tok/s`** unified `INT8_H64` `coding-turn1` (CUDA-graph `T=1`: **`4,947 us` / `202.2 tok/s`**, `T=8`: **`6,668 us` / `150.0 steps/s`**; `1,073.7` w/ 16K draft vocab, `1,081.6` FP8) · Live OpenAI HTTP (`512` out, 3-run median): **`741.9 tok/s` Structured JSON** (peak **`809.7`**, `+21.2%` vs v1.0) · **`577.1 tok/s` Code Fenwick** (peak **`605.4`**, `+16.5%`) · **`573.1 tok/s` Code LRU** (peak **`766.0`**, `+12.3%`) · **`330.4 tok/s` Prose Essay** (`+10.5%`) · **`24.2–27.4 ms` TTFT**!
> - 🏆 **Prefill (`250 W/card`):** **`15,435 tok/s`** (`265.37 ms`) warm `T=4096` (`qwengine-profile`) · Cold live HTTP E2E (`unique salt`, `chunk=4096`, `ctx=32768`, double-buffered async TP2 PLE): **`4K 12,534 tok/s`** (`0.303 s`) · **`8K 11,793 tok/s`** (`0.649 s`) · **`16K 12,632 tok/s`** (`1.219 s`) · **`32K 12,183 tok/s`** (`2.533 s`)!
> - 🏆 **Cold Concurrency (`Barrier(N)`, `512` out, `32` VRAM slots):** **`C4 827.0`** (peak `864.2`) · **`C8 1,287.3`** (peak `1,402.4`) · **`C16 2,280.4`** (peak `2,357.3`) · **`C32 Fenwick 3,109–3,177 tok/s` E2E** at 32K ctx (peak **`3,221.2`**, up to **`3,420.7 tok/s`** at 8K ctx, steady `B=32` **`4,229 tok/s`**, peak step **`6,689 tok/s`**) · **`C32 Mixed-Code 2,893.3 tok/s` E2E** at 32K ctx (peak **`3,075.6`**, `TTFT p50 = 0.354 s`, `+8.0%` & `-92 ms` TTFT vs v1.0; **`2,961.7` median / `3,117.6` peak** at 8K ctx)!
> - ⚡ **Zero-Dependency Native Binary (`qwengine-serve`):** Loads full TP=2 weights + DP=2 DFlash-2 + dual-GPU verify & prefill CUDA graphs in **`~5.1 s`**, fits cleanly inside **`12.5 GiB / 24 GiB`** per RTX 3090 (`32` concurrent VMM slots, `19.07 GiB` mmap PLE table in host RAM, zero Python/PyTorch/vLLM runtime overhead).

This is a **complete, self-contained, reproducible C++20/CUDA (`sm_86`) release** for serving `Qwen4-35B-A3B` (35B MoE / 3B active + 19.07 GiB PLE + 5-layer DFlash-2) across **2× NVIDIA RTX 3090 over NVLink (`NV4`)** at **250.00 W/card**. Key architectural additions over single-GPU `qwengine`:

- **Single-Process NVLink TP=2 Engine (`src/model/tp2_worker.*`, `src/kernels/comm/nvlink_tp2.*`):** Dedicated GPU-1 lockstep worker with direct NVLink P2P fused `AllReduce + GR residual write + next-layer RMSNorm` (`7.67 us/AR` @ T=1, `8.16 us/AR` @ T=8, `0.00e+00` r0/r1 diff) and **fused Block-Argmax directly inside `lm_head_local`** (`fp8_a16_gemm_mma.cuh` + `ld.acquire.sys.global.u64` key exchange) eliminating 95–127 MB FP32 logit write/read roundtrips on batched greedy verify.
- **Sequence-Parallel Gated Residuals (`SP-GR`) + Fused `H64 + INT8` Quantization:** Halves GR compute and HBM traffic across layers 1..39 (`tp2_reduce_scatter_gr_write_norm` + `tp2_allgather_mix_bf16`) and fuses in-register `H64 + per-token INT8` quantization directly into the Reduce-Scatter kernel, eliminating 78 quantization passes and `2.68 GB` of HBM traffic at `T=4096`.
- **Zero-Spill Exact-FP32 H64 + Fused `gdn_out_norm` H64 (`src/kernels/gr/gr.cu`, `src/kernels/gdn/norm.cu`):** Fully scalar-unrolled exact 23-bit FP32 `h64_u4_pair` (`STACK:0`, `LOCAL:0`) + in-register H64 fused into `gdn_out_norm` (`30×`/step) + fixed `T=1` H64 dispatch, cutting unified `INT8_H64` `T=1` step latency `-23.5%` and `T=8` `-16.6%` with zero accuracy drift.
- **DP=2 Sharded DFlash-2 Batched Speculative Drafting:** Replicates the `0.49 GiB` FP8 Wave-7 DFlash-2 drafter onto GPU 1, keeps all 32 slot KV rings synchronized in lockstep, shards `dflash_draft_block_batched` 50/50 across GPU 0 (`0..B/2-1`) and GPU 1 (`B/2..B-1`), and writes drafts directly into GPU 0 VRAM over NVLink P2P (bit-identical acceptance).
- **Lockstep Batch Prefill Scheduler + Padded Bucket CUDA Graphs + Double-Buffered TP2 PLE Overlap:** Lockstep `batch_prefill_round` + startup pre-warm of both `verify_graph(B, W)` and `prefill_graph(B, 8)` across `{2,4,8,12,16,20,24,28,32}` on **both** GPUs + double-buffered async `host_ple_gather` overlap across multi-chunk `8K/16K/32K` TP2 prefills + instant `mincore` page-cache residency check in `PleStore`.
- **Ampere SM86 Tensor Core Kernels:** FP16-accumulate NVFP4 grouped (`TM=16` default for batched verify `T=65..256`, 6 CTAs/SM) and tiled (`TM=128, TN=128, BK=64, 8 warps, 48 KiB SMEM, REG:128, STACK:0`) MoE kernels (`src/kernels/moe/moe_prefill.cu`), plus `64×64` SM86 DFlash-2 batched tiles (`N >= 2048`).

> **Upstream Lineage & Licensing:** Built upon the **Apache-2.0** [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) C++/CUDA engine (derived from `fngine`, `ingine`, `Cinference`, and `Neroued/ninfer`, all Apache-2.0), with MIT-licensed vendored dependencies (`cpp-httplib`, `llama-jinja`, `nlohmann/json`, `spdlog`/`fmt`). All original copyright notices, file headers, [`LICENSE`](LICENSE), and [`NOTICE`](NOTICE) attributions are preserved intact. See [`CREDITS.md`](CREDITS.md).

---

## Transparency & Exact Configuration Disclosure

| Parameter | Value |
|---|---|
| **Hardware** | 2× NVIDIA GeForce RTX 3090 (`Ampere sm_86`, 24 GiB GDDR6X each, **NVLink `NV4`**, strictly power-capped at **`250.00 W/card`**) · AMD Threadripper PRO 3975WX (32C/64T) · 125 GiB DDR4 RAM |
| **CUDA / Compiler** | **CUDA `13.5.79`** (`/usr/local/cuda-13.5`), C++20, CMake preset `tp2-sm86` (`sm_86`, `QWENGINE_TP_SIZE=2`) |
| **Target Model** | `Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc` (ModelOpt `MIXED_PRECISION` NVFP4 `group_size=16` routed experts + FP8 PLE + BF16 dense/QSA + Pi-adapter + surgical rank-1/2 SVD abliteration) |
| **Speculative Drafter** | `qwen4-dflash2-dari-d10-w7-onpolicy` (Wave-7 on-policy DFlash-2, 5 layers, `block=8`, `taps=[19,23,27,31,35]`, `window=2048`, FP8 weights, `0.49 GiB` VRAM-resident on both GPUs) |
| **Unified Serving Config** | `QWENGINE_TP=2 QWENGINE_DENSE_INT8=1 QWENGINE_DENSE_INT8_H64=1 QWENGINE_INT8_A8_MIN_T=96 QWENGINE_DFLASH_FP4=0 QWENGINE_TP2_SP_GR=1 QWENGINE_TP2_DP_DFLASH=1 QWENGINE_PAD_BATCH_GRAPHS=1` |
| **KV / PLE / Context** | KV cache `k8v8` (`32` VMM slots, `--ctx 32768`, `--prefill-chunk 4096`), PLE table `19.07 GiB` mmap host RAM (`--snapshots 0`, `--no-vision --no-thinking`) |

---

## Verified Scoreboard (`v1.1.0` · `2× RTX 3090 NVLink · 250.00 W/card · CUDA 13.5.79`)

All receipts are committed directly in [`results/`](results/):

### 1. Quality & Abliteration Verification (Live `:8020`, Unified `INT8_H64`)

| Benchmark | Result | Wall Time | Receipt |
|---|---:|---:|---|
| **Official HumanEval-164 (`pass@1`, greedy)** | 🏆 **`152 / 164` (`92.7%`)** | `20.1 s` | [`results/humaneval164_v11.json`](results/humaneval164_v11.json) |
| **Official Code & Abliteration / Refusal Gate** | 🏆 **`10 / 10` Code · `8 / 8` Uncensored** | `4.2 s` | [`results/quality_refusal_v11.json`](results/quality_refusal_v11.json) |
| **Kernel Unit Tests (`TP2 NVLink`, `NVFP4 MoE`, `PLE/INT8_H64`)** | **`3 / 3` PASS** (`0.00e+00` TP2 diff, `16/16` MoE bitwise) | `< 3 s` | `test_nvlink_tp2`, `test_nvfp4_moe`, `test_ple_and_kernels` |

### 2. C1 Decode, Prefill & Cold Concurrency (5-Pillar Suite)

| Pillar / Workload | `v1.0.0` | **`v1.1.0` (`ctx=32768`, 32 slots)** | Peak / Reference | Receipt |
|---|---:|---:|---:|---|
| **C1 `coding-turn1` (`qwengine-bench`, 3 reps)** | `1,037.4 tok/s` | 🏆 **`1,051.6 ± 8.6 tok/s`** (`mtp a/r 6.30`) | `1,073.7` (16K draft) / `1,081.6` (FP8) | [`results/bench_coding_chat_final.txt`](results/bench_coding_chat_final.txt) |
| **C1 CUDA-graph `T=1` / `T=8` (`INT8_H64`)** | `6,111 / 7,773 us` | 🏆 **`4,947 / 6,668 us`** (`202.2 / 150.0 steps/s`) | `+23.5% / +16.6%` | `qwengine-profile --T 8 --pos 512` |
| **C1 Live HTTP — Structured JSON (`512` out)** | `611.9 tok/s` | 🏆 **`741.9 tok/s`** (`TTFT 24.2 ms`, **`+21.2%`**) | peak **`809.7 tok/s`** | [`results/bench_5pillar_v11.json`](results/bench_5pillar_v11.json) |
| **C1 Live HTTP — Code Fenwick (`512` out)** | `495.2 tok/s` | 🏆 **`577.1 tok/s`** (`TTFT 27.1 ms`, **`+16.5%`**) | peak **`605.4 tok/s`** | [`results/bench_5pillar_v11.json`](results/bench_5pillar_v11.json) |
| **C1 Live HTTP — Code LRU (`512` out)** | `510.2 tok/s` | 🏆 **`573.1 tok/s`** (`TTFT 26.4 ms`, **`+12.3%`**) | peak **`766.0 tok/s`** | [`results/bench_5pillar_v11.json`](results/bench_5pillar_v11.json) |
| **C1 Live HTTP — Prose Essay (`512` out)** | `299.0 tok/s` | 🏆 **`330.4 tok/s`** (`TTFT 27.4 ms`, **`+10.5%`**) | peak **`333.2 tok/s`** | [`results/bench_5pillar_v11.json`](results/bench_5pillar_v11.json) |
| **Prefill Warm `T=4096` (`qwengine-profile`)** | `15,164–15,435 tok/s` | **`15,161–15,435 tok/s`** (`265.4–270.2 ms`) | `host_ple_gather 7.64 ms` | [`results/profile_prefill4096_final.txt`](results/profile_prefill4096_final.txt) |
| **Cold Live HTTP Prefill (`4K / 8K / 16K / 32K`)** | `12.3K / 11.7K / 12.5K / 12.0K` | 🏆 **`12,534 / 11,793 / 12,632 / 12,183 tok/s`** | `30.9K` tok in **`2.533 s`** | [`results/bench_5pillar_v11.json`](results/bench_5pillar_v11.json) |
| **Cold Concurrency `C4 / C8 / C16` Fenwick** | `786 / 1,285 / 2,299` | 🏆 **`827.0 / 1,287.3 / 2,280.4 tok/s`** | peaks `864 / 1,402 / 2,357` | [`results/bench_5pillar_v11.json`](results/bench_5pillar_v11.json) |
| **Cold Concurrency `C32` Fenwick (`16,384` out)** | `3,176.6 tok/s` | **`3,108.9–3,176.6 tok/s` E2E** (peak **`3,221.2`**) | **`3,420.7 tok/s`** (`ctx=8192`, steady **`4,229`**) | [`results/bench_5pillar_v11.json`](results/bench_5pillar_v11.json) |
| **Cold Concurrency `C32` Mixed-Code (`16,384` out)** | `2,679.5 tok/s` | 🏆 **`2,893.3 tok/s` E2E** (`TTFT 0.354 s`, **`+8.0%`**) | peak **`3,075.6`** (`3,117.6` @ 8K ctx) | [`results/bench_5pillar_v11.json`](results/bench_5pillar_v11.json) |

---

## Quick Start

### 1. Build (`CUDA 13.5+`, 2× RTX 3090 `sm_86`)

```bash
./scripts/build.sh
```

Produces in `build-tp2-sm86/`:
- `apps/qwengine-serve` — OpenAI-compatible HTTP/SSE server (TP=2 + DP=2 DFlash-2)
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

python3 scripts/bench_5pillar.py --base http://127.0.0.1:8020 --model qwen4-35b-a3b
```

See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the complete optimization wave log and reverted negative results, and [`CREDITS.md`](CREDITS.md) / [`NOTICE`](NOTICE) for full upstream licensing and attribution.
