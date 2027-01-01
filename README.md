# Qwen4-35B-A3B on 2× NVIDIA RTX 3090 NVLink (Pure C++20/CUDA `sm_86` · `v3.0.0 Final` · `3,711–3,764` C32 @ 250 W / **`4,614–4,793` C32 & `20,309` 8K Prefill @ 350 W** · `153–155/164` HumanEval)

> **Verified Production Release (`v2.11.0` · Wave 42A/42B: FP16 GDN Recurrent State Storage (`+480 MiB/GPU`, `STACK:0`, Bit-Exact Deferred Fold) + `w.ab` Aux-Stream Prefill Overlap + 4-Warp Unified 8-Query Adaptive Split-K DFlash-2 SWA (`2.7×` faster) · CUDA `13.5.79`, 2× RTX 3090 strictly capped at `250.00 W/card`, NVLink `NV4`):**
> - 🏆 **Zero Quality Loss — `155 / 164` (`94.5%` ALL-TIME HIGH!) C=8 (`18.6s`) & `152 / 164` (`92.7%`) C=1 (`35.7s`) Official HumanEval-164 · Smoke `math/code/uncensored = PASS`:** Verified live on `:8020` using the exact read-only NVIDIA ModelOpt QAD + Pi-adapter + surgical SVD abliteration weights (`Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc`) and Wave-7 on-policy DFlash-2 drafter (`qwen4-dflash2-dari-d10-w7-onpolicy`). All 5 kernel suites pass (`test_nvlink_tp2` `0.00e+00`, `test_ple_and_kernels`, `test_nvfp4_moe` RMSE `0.01721`, `test_dflash2`, `test_head4r` **100% exact top-1 match across `T=1..32`**).
> - 🏆 **DeepSeek-Style 5-Pillar Live OpenAI HTTP Benchmark (`scripts/bench_5pillar.py`, completely diverse cold prompts, `cached=0`, `512` out, 3 rounds, `250 W/card`):**
>   - **Pillar 1 — C1 Single-Stream:** **Code** median **`614.6 tok/s`** (**ALL-TIME HIGH**, peak `696.4` / `761.0`, **Code-Edit `901.9 tok/s`**, TTFT **`21.9 ms`**) · **Structured (JSON)** median **`561.6 tok/s`** (peak **`763.1`** / `778.2`) · **Prose** median **`386.5 tok/s`** (**ALL-TIME HIGH**, `runs=[391.8, 379.0, 386.5]`, **peak `410.6 tok/s`**!) · CUDA-graph step `T=1`: **`4.33 ms` (`230.85 tok/s`, `-273 us` vs v2.4!)**, `T=8` verify+DFlash2: **`5.73 ms` (`174.61 steps/s`, `-151 us` vs v2.6 / `-541 us` vs v2.3!)**
>   - **Pillar 2 — Cold Prefill (`cached=0`, `250 W/card`):** Live OpenAI HTTP (`v2.11.0`): **4K** **`15,019.3`** (`0.253 s`, **+2.1%**) · **8K** **`14,979.7`** (`0.510 s`, **+4.0%**, peak `16,463`) · **16K** **`15,377.6 tok/s`** (**`0.996 s` sub-1s ALL-TIME HIGH!**, **+4.4%**) · **32K** **`15,097.6 tok/s`** (`2.033 s`, **+5.0% ALL-TIME HIGH!**) · Engine `qwengine-bench` AUTO-CP2 (`--prefill-chunk 8192`, `250 W/card`): `pp4096` **`16,991–17,001`**, `pp8192` **`16,123`**, `pp16384` **`16,661 tok/s`**, `pp28672` **`16,314 tok/s`**, warm TP2 `4K` **`18,497 tok/s`** (`221.4 ms`)
>   - **Pillar 3 — Cold Concurrency (`Barrier(N)`):** **C4-Code** **`1,240.3–1,343.3 tok/s`** (peak **`1,346.7`**, TTFT `46 ms`) · **C8-Code** **`1,679.8–1,913.9 tok/s`** (peak **`1,972.1`**, TTFT `84 ms`) · **C16-Code** **`2,580.7 tok/s`** (**ALL-TIME HIGH**, peak **`2,697.6`**, TTFT `183 ms`) · **C32-Code** **`3,402.3 tok/s`** (**ALL-TIME HIGH median**, peak **`3,516.8`**, TTFT `290 ms`) · **C32-Structured** **`3,295.8`** (**ALL-TIME HIGH**, peak **`3,533.6` ALL-TIME HIGH!**) · **C32-Prose** **`2,414.7 tok/s`** (**`+6.4%` ALL-TIME HIGH**, peak **`2,427.1`**) · **C32-Mixed** **`2,541.5 tok/s`** (**`+8.7%` ALL-TIME HIGH**, peak **`2,551.3`**)
> - 🏆 **1-to-1 Head-to-Head vs Prior Optimized vLLM `D11` (`qwen4-fast-screen.py`, identical prompts, weights, drafter & `250.00 W/card` cap):**
>   - **C1:** `484.7` → **`937.1 tok/s`** (peak **`1,019.9`**, **+93.3% / 1.93×**)
>   - **C4:** `1,102.0` → **`1,327.5 tok/s`** (peak **`1,455.0`**, **+20.5%**)
>   - **C8:** `1,628.0` → **`1,999.3 tok/s`** (peak **`2,151.8`**, **+22.8%**)
>   - **C16:** `2,563.0` → **`3,194.5 tok/s`** (peak **`3,241.0`**, **+24.6%**)
>   - **C32:** `3,002.5` → **`4,249.0 tok/s`** (peak **`4,267.4`**, **+41.5% / 1.42×**)
> - ⚡ **Zero-Dependency Native Binary (`qwengine-serve`):** Loads full TP=2 weights + TP=2/DP=2 DFlash-2 (`0.60 GiB`) + dual-GPU CUDA graphs in **`~9.5 s`**, fits cleanly inside **`12.8 GiB / 24 GiB`** per RTX 3090 (`32` concurrent VMM slots, `19.07 GiB` HugePage mmap PLE table in host RAM, zero Python/PyTorch/vLLM runtime overhead).

## Latest Release: `v3.0.0` Final (Wave C + Single-Read W4A8 MoE Down)

Live 5-Pillar OpenAI HTTP (`scripts/bench_5pillar.py`, 32 slots, cold diverse prompts, `cached=0`, `512` out, 3 rounds, canonical `w7-b8` drafter):

| Metric | `v2.12.0` (`250 W`) | **`v3.0.0` Final (`250 W` primary)** | **`v3.0.0` Final (`350 W` stock TDP)** |
|---|---:|---:|---:|
| **HumanEval-164 C=1 / C=8 / C=32** | 154 / 155 / — | **153 / 153 / 153** (`31.3s` / `15.7s` / `11.7s`) | — |
| **16K Dual-Needle / `ctest`** | PASS / 5/5 | **PASS / 17/17 PASS (`STACK:0 LOCAL:0`)** | PASS |
| **C1 Code** (med / peak) | 552.4 / 750.8 | **611.9 / 772.8** | 586.6 / **786.3** |
| **C1 Prose** (med / peak) | 361.9 / 374.5 | 352.1 / 383.0 | **393.6 / 439.4** |
| **C1 Structured** (med / peak) | 551.8 / 744.3 | **566.6** / 613.0 | 558.5 / 571.7 |
| **Prefill 4K** (`cached=0`) | 15,040.3 | 14,802.7 *(cool: **15,409.1**)* | **19,857.5** (`0.191 s`) |
| **Prefill 8K** (`cached=0`) | 16,478.7 | 15,934.7 *(cool: **16,723.1**)* | **20,309.3** (`0.376 s`) |
| **Prefill 16K** (`cached=0`) | 15,303.6 | 15,158.8 *(cool: **15,639.1**)* | **19,695.5** (`0.778 s`) |
| **Prefill 32K** (`cached=0`) | 15,015.4 | 14,826.2 *(cool: **15,258.9**)* | **19,344.8** (`1.587 s`) |
| **C4-Code** (med / peak) | 1,185.0 / 1,190.3 | **1,226.0 / 1,281.9** | **1,408.1 / 1,462.1** |
| **C8-Code** (med / peak) | 1,723.9 / 1,926.2 | 1,653.1 / **1,962.2** | **1,947.0 / 1,959.5** |
| **C16-Code** (med / peak) | 2,669.9 / 2,728.2 | **2,708.1 / 2,809.3** | **3,158.4 / 3,409.0** |
| **C32-Code** (med / peak) | 3,420.5 / 3,431.4 | **3,711.3 / 3,763.5** (**+8.5%!**) | **4,614.3 / 4,793.1** |
| **C32-Structured** (med / peak) | 3,288.2 / 3,424.6 | **3,385.8 / 3,527.6** | **4,452.4 / 4,586.7** |
| **C32-Prose** (med / peak) | 2,389.2 / 2,398.0 | 2,361.1 / 2,376.0 | **2,949.1 / 2,957.5** |
| **C32-Mixed** (med / peak) | 2,437.7 / 2,471.1 | **2,544.2 / 2,558.1** | **3,128.5 / 3,304.8** |

Raw JSONs: [`results/bench_5pillar_v300_250w.json`](results/bench_5pillar_v300_250w.json), [`results/bench_5pillar_v300_350w.json`](results/bench_5pillar_v300_350w.json), [`results/humaneval164_v300_c1.json`](results/humaneval164_v300_c1.json), [`results/humaneval164_v300_c8.json`](results/humaneval164_v300_c8.json), [`results/humaneval164_v300_c32.json`](results/humaneval164_v300_c32.json). Full wave history & rejected experiments: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md#v300-final-wave-c--single-read-w4a8-moe-down).

## Latest Release: `v2.12.0` (Wave A + B1)

Live 5-Pillar HTTP (`results/bench_5pillar_v212.json`, 2× RTX 3090 NVLink @ 250 W/card, 32 slots, cold prompts, `cached=0`):

| Metric | v2.12.0 | v2.11.0 |
|---|---|---|
| HumanEval-164 C=8 | **155/164 (94.5%)** | 152/164 |
| HumanEval-164 C=1 | **154/164 (93.9%)** | 150/164 |
| 16K Dual-Needle | PASS | PASS |
| Prefill 4K / 8K / 16K / 32K | 15,040 / **16,479** / 15,304 / 15,015 | 15,019 / 14,980 / 15,378 / 15,098 |
| C1 Code / Prose / Struct (median) | 552 / 362 / 552 | 605 / — / — |
| C4 / C8 / C16 / C32-Code | 1,185 / 1,724 / **2,670** / **3,421** | 1,240 / — / 2,581 / 3,402 |
| C32 Struct / Prose / Mixed | 3,288 / 2,389 / 2,438 | 3,296 / 2,415 / 2,542 |

Details and rejected experiments: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md#v2120-wave-a--b1).

## Architecture & Key Engineering Highlights (`v2.9.0`)

This is a **complete, self-contained, reproducible C++20/CUDA (`sm_86`) release** for serving `Qwen4-35B-A3B` (35B MoE / 3B active + 19.07 GiB PLE + 5-layer DFlash-2) across **2× NVIDIA RTX 3090 over NVLink (`NV4`)** at **250.00 W/card**.

- **Two-Stage `head4r` INT4-g128 + Exact GPU FP8 Top-32 Rescore LM Head (`Wave 36B`, `src/kernels/head/lm_head_q4.{h,cu}`, `tests/test_head4r.cu`, adapted from MIT `bpx03/QEngine`):** Quantizes each GPU's `[124160, 2048]` FP8 `lm_head` shard to MMA-aligned INT4-g128 (`125 MiB/GPU`, `1.32 ms` at load time, zero checkpoint changes), runs a persistent-grid 24-warp/SM Tensor Core screen with B-fragment `xpack` + 1-barrier warp-level top-4 reduction (zero 4 MB full-vocab logits writeout, `STACK:0 LOCAL:0`), and rescores the top-32 candidates directly against GPU-resident FP8 `lm_head` weights into `tp2_sharded_argmax_keys_reduce` (`T=1..63`). Cuts LM-head latency **`1.64×..2.66×`** (`T=1: 280→171 us`, `T=8: 380→206 us`, `T=16: 459→224 us`, `T=32: 799→301 us`) with **100.00% exact top-1 match** — dropping full CUDA-graph `T=1` to **`4.43 ms` (`225.9 tok/s`)** and `T=8` to **`5.87 ms` (`170.4 steps/s`)** at `250 W/card`.
- **1-Warp Small-Grid `h64_bf16` + Branchless `pack_s8x4` + Extended `DEFER_INJ` (`T=2..64`) (`Wave 35A/B/C`, `fp8_a8.cu`, `nvlink_tp2.cu`, `forward.cpp`):** 64-CTA 1-warp `h64_bf16_kernel<4>` (`REG:23 STACK:0`), branchless `12582912.0f + prmt` `pack_s8x4` (`REG:23 STACK:0`), and templated `tp2_fused_ar_gr_write_norm_kernel<bool HasInject>` (`REG:88 SHARED:128 STACK:0`) extending deferred `next_inject` across C4/C8/C16/C32 (`T=2..64`).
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
- `tests/test_nvlink_tp2`, `tests/test_nvfp4_moe`, `tests/test_ple_and_kernels`, `tests/test_dflash2`, `tests/test_head4r` — kernel verification suites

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
