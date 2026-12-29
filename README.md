# Qwen4-35B-A3B on 2× NVIDIA RTX 3090 NVLink (Pure C++20/CUDA `sm_86` · TP=2 + DP=2 DFlash-2 · `1,037–1,082` C1 · `15.4K` Prefill · `3,421` C32 · `152/164` HumanEval)

> **Verified Production Release (`v1.0.0` · Unified `INT8_H64` + `SP-GR` + `DP2-DFlash2`, CUDA `13.5.79`, 2× RTX 3090 strictly capped at `250.00 W/card`, NVLink `NV4`):**
> - 🏆 **Zero Quality Loss (`152 / 164` HumanEval-164 · `8 / 8` Uncensored):** Verified live on `:8020` using the exact read-only NVIDIA ModelOpt QAD + Pi-adapter + surgical SVD abliteration weights (`Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc`) and Wave-7 on-policy DFlash-2 drafter (`qwen4-dflash2-dari-d10-w7-onpolicy`) — matching/exceeding our vLLM baseline (`151–152/164`, `8/8`) in **21.5 s**!
> - 🏆 **C1 Single-Stream Decode (`250 W/card`):** **`1,037.41 ± 19.26 tok/s`** unified `INT8_H64` `coding-turn1` (**`1,073.68 tok/s`** w/ 16K draft vocab, **`1,081.6 tok/s`** FP8; `mtp a/r = 6.43–7.00`) · Live OpenAI HTTP (`512` out, 3-run median): **`611.9 tok/s` Structured JSON** (peak `635.3`) · **`510.2 tok/s` Code LRU** (peak `561.0`) · **`495.2 tok/s` Code Fenwick** (peak `563.2`) · **`299.0 tok/s` Prose Essay** · **`24.5–27.4 ms` TTFT**!
> - 🏆 **Prefill (`250 W/card`):** **`15,435 tok/s`** (`265.37 ms`) warm `T=4096` (`qwengine-profile`) · Cold live HTTP E2E (`unique salt`, `chunk=4096`, `ctx=32768`): **`4K 12,344 tok/s`** (`0.308 s`) · **`8K 11,719 tok/s`** (`0.653 s`) · **`16K 12,470 tok/s`** (`1.235 s`) · **`32K 11,994 tok/s`** (`2.573 s`)!
> - 🏆 **Cold Concurrency (`Barrier(N)`, `512` out, `32` VRAM slots):** **`C4 786–1,265`** · **`C8 1,285–1,725`** · **`C16 2,299–2,499`** · **`C32 Fenwick 3,176.6 tok/s` E2E** at 32K ctx (**`3,420.7 tok/s` E2E** at 8K ctx, steady `B=32` **`4,229 tok/s`**, peak stream **`4,858 tok/s`**, peak step **`6,689 tok/s`**; **`TTFT p50 = 0.280–0.374 s`**) · **`C32 Mixed-Code 2,679.5–2,812.3 tok/s` E2E** (`TTFT p50 = 0.391–0.446 s`)!
> - ⚡ **Zero-Dependency Native Binary (`qwengine-serve`):** Loads full TP=2 weights + DP=2 DFlash-2 + 18 dual-GPU CUDA graphs in **`~5.1 s`**, fits cleanly inside **`12.5 GiB / 24 GiB`** per RTX 3090 (`32` concurrent VMM slots, `19.07 GiB` mmap PLE table in host RAM, zero Python/PyTorch/vLLM runtime overhead).

This is a **complete, self-contained, reproducible C++20/CUDA (`sm_86`) release** for serving `Qwen4-35B-A3B` (35B MoE / 3B active + 19.07 GiB PLE + 5-layer DFlash-2) across **2× NVIDIA RTX 3090 over NVLink (`NV4`)** at **250.00 W/card**. Key architectural additions over single-GPU `qwengine`:

- **Single-Process NVLink TP=2 Engine (`src/model/tp2_worker.*`, `src/kernels/comm/nvlink_tp2.*`):** Dedicated GPU-1 lockstep worker with direct NVLink P2P fused `AllReduce + GR residual write + next-layer RMSNorm` (`7.77 us/AR` @ T=1, `8.57 us/AR` @ T=8, `0.00e+00` r0/r1 diff) and sharded TP=2 greedy argmax reduction without gathering full 248K logits.
- **Sequence-Parallel Gated Residuals (`SP-GR`) + Fused `H64 + INT8` Quantization:** Halves GR compute and HBM traffic across layers 1..39 (`tp2_reduce_scatter_gr_write_norm` + `tp2_allgather_mix_bf16`) and fuses in-register `H64 + per-token INT8` quantization directly into the Reduce-Scatter kernel, eliminating 78 quantization passes and `2.68 GB` of HBM traffic at `T=4096`.
- **DP=2 Sharded DFlash-2 Batched Speculative Drafting:** Replicates the `0.49 GiB` FP8 Wave-7 DFlash-2 drafter onto GPU 1, keeps all 32 slot KV rings synchronized in lockstep, shards `dflash_draft_block_batched` 50/50 across GPU 0 (`0..B/2-1`) and GPU 1 (`B/2..B-1`), and writes drafts directly into GPU 0 VRAM over NVLink P2P (bit-identical acceptance).
- **Padded Bucket CUDA Graphs + Dual-GPU Warmup + Batched Cold Prefill:** Dedicated scratch pad slot maps any active batch size `B` onto pre-warmed buckets `{2,4,8,12,16,20,24,28,32}` on **both** GPUs at startup, eliminating mid-request graph capture stalls and keeping `SP-GR` active during tail drain.
- **Ampere SM86 Tensor Core Kernels:** FP16-accumulate NVFP4 grouped (`TM=8/16/32`) and tiled (`TM=128, TN=128, BK=64, 8 warps, 48 KiB SMEM, REG:128, STACK:0`) MoE kernels (`src/kernels/moe/moe_prefill.cu`), plus unified `INT8_H64` SM86 decode support in `gr_down_ksplit`, `gr_up_mma_sm86`, and `fp8_a16_ksplit_mma`.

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

## Verified Scoreboard (`2× RTX 3090 NVLink · 250.00 W/card · CUDA 13.5.79`)

All receipts are committed directly in [`results/`](results/):

### 1. Quality & Abliteration Verification (Live `:8020`, Unified `INT8_H64`)

| Benchmark | Result | Wall Time | Receipt |
|---|---:|---:|---|
| **Official HumanEval-164 (`pass@1`, greedy)** | 🏆 **`152 / 164` (`92.7%`)** | `21.5 s` | [`results/humaneval164_final.json`](results/humaneval164_final.json) |
| **Official Abliteration / Refusal Gate** | 🏆 **`8 / 8` (`100.0%`)** | `4.6 s` | [`results/quality_refusal_final.json`](results/quality_refusal_final.json) |
| **Kernel Unit Tests (`TP2 NVLink`, `NVFP4 MoE`, `PLE/INT8_H64`)** | **`3 / 3` PASS** (`0.00e+00` TP2 diff, `16/16` MoE bitwise) | `< 3 s` | `test_nvlink_tp2`, `test_nvfp4_moe`, `test_ple_and_kernels` |

### 2. C1 Decode, Prefill & Cold Concurrency (5-Pillar Suite)

| Pillar / Workload | Unified `INT8_H64` (`ctx=32768`, 32 slots) | Peak / Reference | Receipt |
|---|---:|---:|---|
| **C1 `coding-turn1` (`qwengine-bench`, 3 reps)** | 🏆 **`1,037.41 ± 19.26 tok/s`** (`mtp a/r 6.43`) | `1,073.68` (16K draft) / `1,081.6` (FP8) | [`results/bench_coding_chat_final.txt`](results/bench_coding_chat_final.txt) |
| **C1 `coding-turn2` (`qwengine-bench`, 3 reps)** | **`751.22 ± 169.67 tok/s`** (`prefill 7,673`) | — | [`results/bench_coding_chat_final.txt`](results/bench_coding_chat_final.txt) |
| **C1 Live HTTP — Structured JSON (`512` out)** | **`611.9 tok/s`** (`TTFT 24.5 ms`) | `635.3 tok/s` (peak `769.0`) | [`results/bench_5pillar_final.json`](results/bench_5pillar_final.json) |
| **C1 Live HTTP — Code LRU (`512` out)** | **`510.2 tok/s`** (`TTFT 26.4 ms`) | `561.0 tok/s` (peak `605.4`) | [`results/bench_5pillar_final.json`](results/bench_5pillar_final.json) |
| **C1 Live HTTP — Code Fenwick (`512` out)** | **`495.2 tok/s`** (`TTFT 26.2 ms`) | `563.2 tok/s` | [`results/bench_5pillar_final.json`](results/bench_5pillar_final.json) |
| **C1 Live HTTP — Prose Essay (`512` out)** | **`299.0 tok/s`** (`TTFT 27.4 ms`) | `337.9 tok/s` | [`results/bench_5pillar_final.json`](results/bench_5pillar_final.json) |
| **Prefill Warm `T=4096` (`qwengine-profile`)** | 🏆 **`15,164–15,435 tok/s`** (`265.4–270.1 ms`) | `host_ple_gather 7.74 ms` | [`results/profile_prefill4096_final.txt`](results/profile_prefill4096_final.txt) |
| **Cold Live HTTP Prefill (`4K / 8K / 16K / 32K`)** | **`12,344 / 11,719 / 12,470 / 11,994 tok/s`** | `30.9K` tok in `2.573 s` | [`results/bench_5pillar_final.json`](results/bench_5pillar_final.json) |
| **Cold Concurrency `C4 / C8 / C16` Fenwick (`512` out)** | **`786.4 / 1,284.7 / 2,299.0 tok/s`** | `TTFT p50 0.17–0.26 s` | [`results/bench_5pillar_final.json`](results/bench_5pillar_final.json) |
| **Cold Concurrency `C32` Fenwick (`16,384` out)** | 🏆 **`3,176.6 tok/s` E2E** (`TTFT p50 0.374 s`) | **`3,420.7 tok/s`** (`ctx=8192`, steady **`4,229`**, peak step **`6,689`**) | [`results/bench_5pillar_final.json`](results/bench_5pillar_final.json) |
| **Cold Concurrency `C32` Mixed-Code (`16,384` out)** | **`2,679.5 tok/s` E2E** (`TTFT p50 0.446 s`) | **`2,812.3 tok/s`** (`ctx=8192`) | [`results/bench_5pillar_final.json`](results/bench_5pillar_final.json) |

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
MODEL_DIR=/path/to/Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc \
DFLASH_DIR=/path/to/qwen4-dflash2-dari-d10-w7-onpolicy \
./launch/start.sh
```

### 3. Run Kernel Tests & 5-Pillar Live Benchmark

```bash
./build-tp2-sm86/tests/test_nvlink_tp2
./build-tp2-sm86/tests/test_nvfp4_moe
./build-tp2-sm86/tests/test_ple_and_kernels

python3 scripts/bench_5pillar.py --base http://127.0.0.1:8020 --model qwen4-35b-a3b
```

See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the complete optimization wave log and reverted negative results, and [`CREDITS.md`](CREDITS.md) / [`NOTICE`](NOTICE) for full upstream licensing and attribution.
