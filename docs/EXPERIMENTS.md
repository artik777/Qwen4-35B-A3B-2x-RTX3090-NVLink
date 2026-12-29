# Optimization Chronology & Negative Results (`2× RTX 3090 SM86 · NVLink NV4 · 250.00 W/card`)

Every change below was tested directly on **2× NVIDIA RTX 3090 (`sm_86`, 24 GiB × 2, NVLink `NV4`, strictly locked at `250.00 W/card`, CUDA `13.5.79`)** using the exact read-only `Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc` weights and `qwen4-dflash2-dari-d10-w7-onpolicy` drafter. Regressions or quality drops were immediately reverted.

## Winning Waves

| Wave | Optimization | Primary Metric Before → After | Verification |
|---|---|---|---:|
| **Wave 0** | Single-process TP=2 + NVLink P2P worker (`tp2_worker.*`) + custom fused `AR + GR Write + Next RMSNorm` (`7.77 us/AR` @ T=1, `8.57 us/AR` @ T=8) + sharded TP=2 greedy argmax (`flag_idx=80`) | Pure single-GPU SM86 → **TP=2 NVLink4** (`1,081.6 tok/s` FP8 C1 coding-turn1; `10,435 tok/s` prefill 4K) | `test_nvlink_tp2` `0.00e+00` diff |
| **Wave 1** | Sequence-Parallel GR (`SP-GR`) across layers 1..39 (`tp2_allgather_mix_bf16`, `tp2_reduce_scatter_gr_write_norm`, `tp2_allgather_x_f32`) + lift `kBatchRows`/`kBatchMaxVerifyRows` `160 → 256` (unlocks `B=32, W=8`) + `INT8_H64` (`A8_MIN_T=96`, `DFLASH_FP4=0`) | Prefill `T=4096` warm `10,435 → 14,500+ tok/s`; C32 `B=32` unlocked | HumanEval-164 **`153/164`**, Uncensored **`8/8`** |
| **Wave 2** | Batched cold prefill (`prefill_batch` + `batch_prefill_round`) + `batch_verify_graphs_` bank OOB fix (`[2] → [3]`) + async `ModelState::reset` & `Tp2Worker Op::ResetSeq` + `--snapshots 0` | Cold C32 TTFT **`1.45 s → 0.360 s`**; C32 Cold E2E `2,617 → 3,248 tok/s` | Live `:8020` verified |
| **Wave 3** | SM86 FP16-accumulate NVFP4 MoE (`moe_grouped_up/down_f16acc_kernel<1,2,4>` with `K=64` flush & generic `kInter=256/512`, plus `wgemm_f16acc_tm128_kernel` `TM=128, TN=128, BK=64, 8 warps, 48 KiB SMEM`, `REG:128, STACK:0`) | `T=256` warm `28.34 → 27.14 ms`; `T=4096` warm `→ 270.88 ms` (`15,121 tok/s`) | `test_nvfp4_moe` 16/16 bitwise PASS |
| **Wave 4** | Fused in-register `H64 + per-token INT8 quant` inside `tp2_rs_gr_write_norm_kernel` (`EmitA8=true`, `prequant_a8` epilogue skip) — eliminates 78× `int8_a8_quantize_h64_token_kernel<8192>` (`2.68 GB` HBM traffic at 4K) | `T=4096` warm **`269.82 → 265.37 ms` (`15,435 tok/s`)** | `test_nvlink_tp2` PASS |
| **Wave 5** | Dedicated `pad_slot` + Padded Bucket CUDA Graphs `{2,4,8,12,16,20,24,28,32}` warmed up on **both** GPU 0 & GPU 1 + disable one-shot graph captures (`W=1`, `prefill_batch W<8`) | Mixed-Code R1 `1,818 → 2,614 tok/s`, TTFT p95 **`2.675 s → 0.310 s`** | Live `:8020` verified |
| **Wave 6** | **DP=2 Sharded DFlash-2 Drafting** (`dp_dflash`): GPU 1 loads DFlash-2 (`0.49 GiB`), syncs all slot rings in lockstep, drafts entries `B/2..B-1` in parallel with GPU 0 (`0..B/2-1`), and writes drafts/dists directly over NVLink P2P (`flag_idx=82`) + VRAM-resident codebook reservation at 32K ctx | C32 Fenwick E2E up to **`3,420.7 tok/s`** (`ttft p50 = 0.280–0.305 s`, steady `4,229 tok/s`, peak stream `4,858 tok/s`); C32 Mixed **`2,812.3 tok/s`** | Bit-exact draft acceptance (`426/589` across both ranks) |
| **Wave 7** | Unified `INT8_H64` SM86 C1 decode (`gr_down_ksplit` & `gr_up_mma_sm86` with exact FP32 `h64_inplace<16>`, `INT8_H64` `fp8_a16_ksplit_mma` option, prequant A8 priority over ksplit for batched `T_half >= 96`) | Unified `INT8_H64` C1 `coding-turn1` **`652 → 1,037.41 ± 19.26 tok/s`** (`1,073.7 tok/s` w/ 16K draft vocab) | **HumanEval-164 `152/164 (92.7%)`**, **Uncensored `8/8`** |

## Negative / Abandoned Results (Reverted)

| Experiment | Observed Result | Reason Reverted |
|---|---|---|
| **BF16x2 6-stage butterfly H64 in `gr.cu`** | Eliminated `STACK:64` (`1,046.9 tok/s` C1), but HumanEval-164 dropped `153 → 149/164` | 6 sequential BF16 (7-bit mantissa) butterfly stages accumulated rounding drift; restored exact FP32 `h64_inplace<16>` (`152/164` PASS) |
| **`Fp8A8Large128GroupedSchedule` (`128×128×128`, 96 KiB, 1 CTA/SM)** | `04a/04c/06/08` slowed by `+4.6 ms` at `T=4096` (`265.37 → 266.66 ms`) | 1 CTA/SM hurt latency hiding vs `64×128×128` 2 CTAs/SM |
| **`QWENGINE_H64_INREG_MAX_T=8` (in-CTA H64 on ksplit)** | `coding-turn1` `931.6 → 841.4 tok/s` (`-90 tok/s`) | Redundantly recomputed H64 per CTA and serialized `cp.async`; single `h64_bf16_kernel` + async `cp.async` is faster |
| **`QWENGINE_DFLASH_INT8=1` (INT8 DFlash-2 weights)** | Faster step (`-2.3 ms`), but Fenwick acceptance dropped `165 → 115 tok/round` (`3,248 → 2,157 tok/s` E2E) | Kept FP8 DFlash-2 default; sharded across both GPUs via DP=2 instead |
| **Split-Dest 16B `OutF32/MoE` NVLink push (`local_peer_inbox=true`)** | `T=4096` warm regressed `+13.3 ms` (`271.3 → 284.6 ms`) | Extra P2P write contention inside GEMM epilogue |
| **`gdn/prefill.cu` FP16-acc `chunk_scan_kernel`** | `04b_gdn` regressed `21.1 → 22.25 ms` | 2 extra `__syncthreads()` in memory-bound scan outweighed MMA gain |
| **`wgemm_f16acc_tm128` `TM=128, TN=64, 4 warps`** | `11_moe_experts` `83.3 → 100.5 ms` | Only 8 warps/SM + doubled activation reads; replaced with `TM=128, TN=128, 8 warps` |
| **`OutGrMix` 4B P2P dual-write / `async_ple_chunk` PCIe spinlock / `atomicAdd` MoE combine** | `+10.3 ms` / `-500 tok/s` / `+14 ms` | Uncoalesced 4B P2P TLPs, PCIe spin contention, and atomic contention |
