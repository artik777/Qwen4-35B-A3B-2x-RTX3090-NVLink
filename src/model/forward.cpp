#include "model/forward.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/dflash/dmtp.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/head/lm_head_b1.h"
#include "kernels/head/lm_head_q4.h"
#include "kernels/linear/fp8/fp8_a8.h"
#include "kernels/loop/loop_ops.h"
#include "kernels/mtp/mtp.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "kernels/vision/vision.h"
#include "model/batch_state.h"
#include "model/step_kernels.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace qwengine::model {
namespace {
bool defer_inj_enabled() {
    static const bool en = [] {
        const char* v = std::getenv("QWENGINE_DEFER_INJ");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return en;
}
bool tp2_shard_dflash_enabled() {
    static const bool en = [] {
        // The sharded MLP calls the LL16-only BF16 reduction directly.
        const char* ll = std::getenv("QWENGINE_TP2_LL16");
        if (ll && *ll && std::atoi(ll) == 0) return false;
        const char* v = std::getenv("QWENGINE_TP2_SHARD_DFLASH");
        return v ? (std::atoi(v) != 0) : true;
    }();
    return en;
}
}  // namespace

namespace k = qwengine::kernels;

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

k::Fp8RowWeight fp8(const Fp8Weight& w) { return {w.codes, w.scales, w.n, w.k, w.is_int8, w.is_h64}; }
k::Bf16Weight bf16(const Bf16Weight& w) { return {w.data, w.n, w.k}; }

}  // namespace

Forward::Forward(const ForwardContext& ctx) : ctx_(ctx) {
    if (!ctx_.weights || !ctx_.state || !ctx_.ws || !ctx_.cublas) {
        throw std::invalid_argument("Forward: weights, state, workspace and cublas are required");
    }
    if (ctx_.dense_bf16 && !ctx_.weights->has_bf16()) {
        throw std::invalid_argument("Forward: dense_bf16 requires BF16 weight copies");
    }
    if (ctx_.bg_stream) {
        check(cudaEventCreateWithFlags(&bg_fork_, cudaEventDisableTiming), "bg fork event");
        check(cudaEventCreateWithFlags(&bg_join_, cudaEventDisableTiming), "bg join event");
    }
    if (ctx_.aux_stream && !ctx_.dense_bf16 && ctx_.fp8_path != k::Fp8LinearPath::A8) {
        check(cudaEventCreateWithFlags(&aux_fork_, cudaEventDisableTiming), "aux fork event");
        check(cudaEventCreateWithFlags(&aux_mid_, cudaEventDisableTiming), "aux mid event");
        check(cudaEventCreateWithFlags(&aux_join_, cudaEventDisableTiming), "aux join event");
    }
}

Forward::~Forward() {
    if (bg_fork_) cudaEventDestroy(bg_fork_);
    if (bg_join_) cudaEventDestroy(bg_join_);
    if (aux_fork_) cudaEventDestroy(aux_fork_);
    if (aux_mid_) cudaEventDestroy(aux_mid_);
    if (aux_join_) cudaEventDestroy(aux_join_);
}

cudaStream_t Forward::fork_background(cudaStream_t s) {
    if (!bg_fork_) return nullptr;
    check(cudaEventRecord(bg_fork_, s), "bg fork");
    check(cudaStreamWaitEvent(ctx_.bg_stream, bg_fork_, 0), "bg fork wait");
    bg_pending_ = true;
    return ctx_.bg_stream;
}

void Forward::join_background(cudaStream_t s) {
    if (!bg_pending_) return;
    check(cudaEventRecord(bg_join_, ctx_.bg_stream), "bg join");
    check(cudaStreamWaitEvent(s, bg_join_, 0), "bg join wait");
    bg_pending_ = false;
}

cudaStream_t Forward::fork_aux_stream(cudaStream_t s) {
    if (!aux_fork_ || !ctx_.aux_stream || ctx_.aux_stream == s) return nullptr;
    check(cudaEventRecord(aux_fork_, s), "aux fork");
    check(cudaStreamWaitEvent(ctx_.aux_stream, aux_fork_, 0), "aux fork wait");
    return ctx_.aux_stream;
}

cudaStream_t Forward::fork_aux(const StepIo& io, cudaStream_t s, AuxWork work) {
    if (io.pass == Pass::Prefill) return nullptr;
    // A BF16 projection of more than kLinearBf16GemvMaxTokens rows runs on cuBLASLt, which needs
    // more workspace than aux_stream's slice: batched verify steps of > 16 rows (StepRunner's
    // decode/verify steps have <= 8) keep such projections on the main stream. FP8 projections
    // (A16 below 256 rows) and the batched BF16 K-split take no workspace.
    if (io.T > k::kLinearBf16GemvMaxTokens) {
        const bool no_workspace =
            (work == AuxWork::Fp8 && !ctx_.dense_bf16 && io.T <= 64) ||
            (work == AuxWork::SmallBf16 && batched_dense_ &&
             io.T <= k::kLinearBf16BatchedMaxTokens &&
             k::linear_bf16_batched_mma(dims::kHidden, k::LinearEpilogue::StoreF32));
        if (!no_workspace) return nullptr;
    }
    return fork_aux_stream(s);
}

void Forward::join_aux_stream(cudaStream_t s) { join_aux(s); }
void Forward::join_aux(cudaStream_t s) {
    check(cudaEventRecord(aux_join_, ctx_.aux_stream), "aux join");
    check(cudaStreamWaitEvent(s, aux_join_, 0), "aux join wait");
}

namespace {
void slice_linear_ws(const Workspace& ws, const ForwardContext& ctx, int32_t T, cudaStream_t s,
                     void*& ptr, std::size_t& bytes) {
    ptr   = ws.linear_ws;
    bytes = ws.linear_ws_bytes;
    if (ptr == nullptr || bytes < 1024) return;
    // Always carve a disjoint top slice for bg_stream (DFlash2 context fc/kv_proj on bg_stream
    // overlaps with main-stream layers 37..39 + lm_head at both T<=64 and T>64!).
    const std::size_t bg_slice =
        std::min<std::size_t>(std::size_t(6) << 20, (bytes / 4) & ~std::size_t(255));
    if (s != nullptr && s == ctx.bg_stream && bg_slice > 0) {
        const std::size_t off = (bytes - bg_slice) & ~std::size_t(255);
        ptr   = static_cast<char*>(ws.linear_ws) + off;
        bytes = bytes - off;
        return;
    }
    const std::size_t rem = (bytes - bg_slice) & ~std::size_t(255);
    if (T > 64) {
        // Reserve a disjoint 32 MiB slice below bg_slice for aux_stream (cuBLASLt BF16 idx_qk / shared).
        constexpr std::size_t kAuxPrefillSlice = std::size_t(32) << 20;
        if (rem >= kAuxPrefillSlice + (std::size_t(16) << 20)) {
            if (s != nullptr && s == ctx.aux_stream) {
                const std::size_t off = (rem - kAuxPrefillSlice) & ~std::size_t(255);
                ptr   = static_cast<char*>(ws.linear_ws) + off;
                bytes = rem - off;
            } else {
                bytes = (rem - kAuxPrefillSlice) & ~std::size_t(255);
            }
        } else {
            bytes = rem;
        }
        return;
    }
    const std::size_t aux_slice =
        std::min<std::size_t>(std::size_t(2) << 20, (rem / 3) & ~std::size_t(255));
    if (aux_slice == 0) {
        bytes = rem;
        return;
    }
    if (s != nullptr && s == ctx.aux_stream) {
        const std::size_t off = (rem - aux_slice) & ~std::size_t(255);
        ptr   = static_cast<char*>(ws.linear_ws) + off;
        bytes = rem - off;
    } else {
        bytes = (rem - aux_slice) & ~std::size_t(255);
    }
}
} // namespace

void Forward::dense(const __nv_bfloat16* x, int32_t T, const Fp8Weight& w,
                    const k::LinearEpilogueParams& ep, cudaStream_t s) {
    void* ws_ptr = nullptr;
    std::size_t ws_bytes = 0;
    slice_linear_ws(*ctx_.ws, ctx_, T, s, ws_ptr, ws_bytes);
    if (ctx_.dense_bf16) {
        k::linear_bf16(x, T, {w.bf16, w.n, w.k}, ep, ctx_.cublas, ws_ptr, ws_bytes, s);
    } else {
        const k::Fp8LinearPath path = w.n == dims::kVocab ? k::Fp8LinearPath::Auto : ctx_.fp8_path;
        k::linear_fp8(x, T, fp8(w), ep, ws_ptr, ws_bytes, s, path, batched_dense_);
    }
}

void Forward::dense(const __nv_bfloat16* x, int32_t T, const Bf16Weight& w,
                    const k::LinearEpilogueParams& ep, cudaStream_t s) {
    void* ws_ptr = nullptr;
    std::size_t ws_bytes = 0;
    slice_linear_ws(*ctx_.ws, ctx_, T, s, ws_ptr, ws_bytes);
    k::linear_bf16(x, T, bf16(w), ep, ctx_.cublas, ws_ptr, ws_bytes, s, batched_dense_);
}

void Forward::embed(const StepIo& io, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::embed_gather(ctx_.weights->embedding().device, io.tokens, io.T, ws.X, nullptr, s);
    if (io.vision_count > 0 && io.vision_embeds != nullptr && io.vision_chunk_pos != nullptr) {
        k::vision_embed_scatter(io.vision_embeds, io.vision_chunk_pos, io.vision_count, ws.X, s);
    }
}

void Forward::gr_front(const float* X, int32_t T, const float* hc_norm,
                       const __nv_bfloat16* inject, const Fp8Weight& down, cudaStream_t s,
                       bool batched) {
    Workspace& ws = *ctx_.ws;
    // Hopper/Blackwell uses 4-CTA cluster gr_norm_down for T <= 16. Pre-sm_90 GPUs without
    // clusters use single-CTA gr_norm_down for T <= 2 (saves 80 launches/step) and unfused
    // gr_norm + kFp8N256K8192 for T >= 3 (avoids multi-token register/L2 pressure).
    // Batched steps of 13..64 rows: gr_norm + the K-split GR down (measured faster than the fused
    // cluster kernel from 13 rows on, and than the tiled GEMM everywhere above 16).
    constexpr int32_t kKsplitMinBatchedRows = 13;
    if (batched && T >= kKsplitMinBatchedRows && gr_down_ksplit_ok(T, down)) {
        // Xn first (one CTA per token and stream); inj from Xn in the K-split's spare CTAs.
        k::gr_norm(X, T, hc_norm, nullptr, ws.Xn, nullptr, s, /*pdl=*/true, /*split=*/true);
        k::gr_down_ksplit(ws.Xn, T, down.codes, down.scales, ws.gr_down_ws, ws.r, s, inject,
                          inject ? ws.inj : nullptr, down.is_int8, down.is_h64);
        return;
    }
    const int32_t max_fused = current_device_supports_cluster() ? k::kGrNormDownMaxTokens : 2;
    if (!ctx_.dense_bf16 && ctx_.fp8_path != k::Fp8LinearPath::A8 && T <= max_fused) {
        k::gr_norm_down(X, T, hc_norm, inject, down.codes, down.scales, ws.Xn,
                        inject ? ws.inj : nullptr, ws.r, s, down.is_int8, down.is_h64);
        return;
    }
    k::gr_norm(X, T, hc_norm, inject, ws.Xn, inject ? ws.inj : nullptr, s);
    if (!current_device_supports_cluster() && T >= 3 && T <= k::kGrDownKSplitMaxTokens &&
        gr_down_ksplit_ok(T, down)) {
        k::gr_down_ksplit(ws.Xn, T, down.codes, down.scales, ws.gr_down_ws, ws.r, s, nullptr,
                          nullptr, down.is_int8, down.is_h64);
        return;
    }
    dense(ws.Xn, T, down, k::linear_silu_quarter(ws.r), s);
}

// Batched steps above the fused gr_norm_down widths: the 256-row GR down as a 16-way K-split
// (256 CTAs) instead of the tiled GEMM, whose 8 CTAs each walk all of K = 8192. Prefill keeps
// 2.1's path.
bool Forward::gr_down_ksplit_ok(int32_t T, const Fp8Weight& down) const {
    if (down.is_int8 &&
        k::linear_fp8_will_use_int8_a8(down.n, down.k, T, ctx_.fp8_path)) {
        return false;
    }
    const int32_t cap      = k::kGrDownKSplitMaxTokens;
    const int32_t max_rows = std::min<int32_t>(
        std::max<int32_t>({ctx_.ws->options.batch_rows, dims::kMaxStepTokens, 16}), cap);
    return ctx_.ws->gr_down_ws != nullptr && T >= 2 && T <= max_rows &&
           !ctx_.dense_bf16 && ctx_.fp8_path != k::Fp8LinearPath::A8;
}

void Forward::gr_read(const GrWeights& w, const float* X, int32_t T, cudaStream_t s,
                      bool skip_norm, bool batched) {
    gr_read(w, X, T, ctx_.ws->mix, s, skip_norm, batched);
}

void Forward::rs_gr_write_norm_prequant(int ar_idx, int32_t T, const float* inj_half,
                                        float* X_half, const GrWeights& next_gr, cudaStream_t s,
                                        bool local_peer_inbox) {
    Workspace& ws        = *ctx_.ws;
    const int32_t T_half = T >> 1;
    std::uint8_t* a8_c   = nullptr;
    float* a8_s          = nullptr;
    xn_a8_prequant_      = false;
    if (!ctx_.dense_bf16 && next_gr.down.is_int8 && next_gr.down.is_h64 &&
        k::linear_fp8_will_use_int8_a8(next_gr.down.n, next_gr.down.k, T_half, ctx_.fp8_path)) {
        void* ws_ptr         = nullptr;
        std::size_t ws_bytes = 0;
        slice_linear_ws(ws, ctx_, T_half, s, ws_ptr, ws_bytes);
        if (ws_ptr != nullptr &&
            ws_bytes >= k::detail::fp8_a8_workspace_bytes(T_half, dims::kStreamHidden)) {
            auto a8         = k::detail::fp8_a8_workspace(ws_ptr, ws_bytes, T_half,
                                                          dims::kStreamHidden);
            a8_c            = a8.codes;
            a8_s            = a8.scales;
            xn_a8_prequant_ = true;
        }
    }
    k::tp2_reduce_scatter_gr_write_norm(*ctx_.tp2, ar_idx, T, inj_half, X_half,
                                        next_gr.hc_norm.data, next_gr.inject.data, ws.Xn, ws.inj,
                                        s, local_peer_inbox, a8_c, a8_s);
}

void Forward::gr_read(const GrWeights& w, const float* X, int32_t T, __nv_bfloat16* mix_out,
                      cudaStream_t s, bool skip_norm, bool batched, __nv_bfloat16* peer_mix_out) {
    Workspace& ws        = *ctx_.ws;
    const bool prequant  = skip_norm && xn_a8_prequant_;
    const bool do_inj    = skip_norm && inj_deferred_;
    xn_a8_prequant_      = false;
    inj_deferred_        = false;
    if (skip_norm) {
        static const bool use_a8_ksplit = [] {
            const char* v = std::getenv("QWENGINE_GRDOWN_A8_KSPLIT");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (prequant && use_a8_ksplit && !current_device_supports_cluster() &&
            ws.gr_down_ws != nullptr && T >= 32 && T <= k::kGrDownKSplitMaxTokens &&
            w.down.is_int8 && w.down.is_h64) {
            void* ws_ptr         = nullptr;
            std::size_t ws_bytes = 0;
            slice_linear_ws(ws, ctx_, T, s, ws_ptr, ws_bytes);
            if (ws_ptr != nullptr &&
                ws_bytes >= k::detail::fp8_a8_workspace_bytes(T, dims::kStreamHidden)) {
                auto a8 = k::detail::fp8_a8_workspace(ws_ptr, ws_bytes, T, dims::kStreamHidden);
                k::gr_down_int8_a8_ksplit(a8.codes, a8.scales, T, w.down.codes, w.down.scales,
                                          ws.gr_down_ws, ws.r, s);
            } else {
                auto ep        = k::linear_silu_quarter(ws.r);
                ep.prequant_a8 = prequant;
                dense(ws.Xn, T, w.down, ep, s);
            }
        } else if (!prequant && ((!current_device_supports_cluster() && T >= 2) || (batched && T >= 13)) &&
                   gr_down_ksplit_ok(T, w.down)) {
            k::gr_down_ksplit(ws.Xn, T, w.down.codes, w.down.scales, ws.gr_down_ws, ws.r, s,
                              do_inj ? w.inject.data : nullptr, do_inj ? ws.inj : nullptr,
                              w.down.is_int8, w.down.is_h64);
        } else {
            auto ep        = k::linear_silu_quarter(ws.r);
            ep.prequant_a8 = prequant;
            dense(ws.Xn, T, w.down, ep, s);
        }
    } else {
        gr_front(X, T, w.hc_norm.data, w.inject.data, w.down, s, batched);
    }
    mix_h64_valid_ = false;
    if (peer_mix_out == nullptr && !current_device_supports_cluster() && T >= 3 && T <= 16 &&
        !ctx_.dense_bf16 && ctx_.fp8_path != k::Fp8LinearPath::A8) {
        const bool emit_h64 = false;
        k::gr_up_mma_sm86(ws.r, T, w.up.codes, w.up.scales, ws.Xn, mix_out, s, w.up.is_int8,
                          w.up.is_h64, emit_h64 ? ws.mix_h64 : nullptr);
        mix_h64_valid_ = emit_h64;
    } else {
        dense(ws.r, T, w.up, k::linear_gr_mix(mix_out, ws.Xn, peer_mix_out), s);
    }
}

void Forward::final_mixer(const MixerWeights& w, const float* X, int32_t rows,
                          __nv_bfloat16* mix_out, cudaStream_t s, bool batched) {
    Workspace& ws = *ctx_.ws;
    const BatchedDenseScope batched_scope(batched_dense_, batched);
    gr_front(X, rows, w.hc_norm.data, nullptr, w.down, s, batched);
    mix_h64_valid_ = false;
    if (!current_device_supports_cluster() && rows >= 3 && rows <= 16 && !ctx_.dense_bf16 &&
        ctx_.fp8_path != k::Fp8LinearPath::A8) {
        const bool emit_h64 = false;
        k::gr_up_mma_sm86(ws.r, rows, w.up.codes, w.up.scales, ws.Xn, mix_out, s, w.up.is_int8,
                          w.up.is_h64, emit_h64 ? ws.mix_h64 : nullptr);
        mix_h64_valid_ = emit_h64;
    } else {
        dense(ws.r, rows, w.up, k::linear_gr_mix(mix_out, ws.Xn), s);
    }
}

void Forward::lm_head_local(const __nv_bfloat16* mix, int32_t rows, float* local_out, cudaStream_t s,
                            bool batched) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("lm_head_local: too many rows");
    const BatchedDenseScope batched_scope(batched_dense_, batched);
    const Fp8Weight& lw = ctx_.weights->lm_head();
    auto ep = k::linear_store_f32(local_out);
    const bool use_h64 = mix_h64_valid_ && (mix == ctx_.ws->mix) && lw.is_int8 && lw.is_h64 &&
                         !ctx_.dense_bf16 && rows <= 8 &&
                         !k::linear_fp8_will_use_int8_a8(lw.n, lw.k, rows, ctx_.fp8_path);
    ep.pre_h64 = use_h64;
    dense(use_h64 ? ctx_.ws->mix_h64 : mix, rows, lw, ep, s);
}

void Forward::lm_head_local_argmax(const __nv_bfloat16* mix, int32_t rows,
                                   std::uint64_t* argmax_keys, cudaStream_t s, bool batched) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("lm_head_local_argmax: too many rows");
    const BatchedDenseScope batched_scope(batched_dense_, batched);
    auto ep        = k::linear_store_f32(ctx_.ws->logits_half);
    ep.argmax_keys = argmax_keys;
    const Fp8Weight& lh = (rows >= 64 && ctx_.weights->lm_head_int8().codes != nullptr)
                              ? ctx_.weights->lm_head_int8()
                              : ctx_.weights->lm_head();
    dense(mix, rows, lh, ep, s);
}

bool Forward::lm_head_q4_active(int32_t rows) const noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("QWENGINE_HEAD4R");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool has_screen = (ctx_.weights->lm_head_b1().planes != nullptr) ||
                            (ctx_.weights->lm_head_q4().q != nullptr);
    static const int max_rows = [] {
        const char* v = std::getenv("QWENGINE_HEAD4R_MAX_ROWS");
        return (v != nullptr && *v != 0) ? std::atoi(v) : 256;
    }();
    return enabled && !ctx_.dense_bf16 && has_screen &&
           ctx_.ws->head4_xpack != nullptr &&
           rows >= 1 && rows <= max_rows;
}

void Forward::lm_head_local_head4r(const __nv_bfloat16* mix, int32_t rows,
                                   std::uint64_t* argmax_keys, cudaStream_t s) {
    const auto& lw = ctx_.weights->lm_head();
    const auto& b1 = ctx_.weights->lm_head_b1();
    if (b1.planes != nullptr) {
        k::lm_head_b1_screen_rescore_argmax(b1, lw.codes, lw.scales, mix, rows,
                                            ctx_.ws->head4_xpack, ctx_.ws->head4_cand_v,
                                            ctx_.ws->head4_cand_i, argmax_keys, s);
        return;
    }
    const auto& q4 = ctx_.weights->lm_head_q4();
    k::lm_head_q4_screen_rescore_argmax(q4, lw.codes, lw.scales, mix, rows,
                                        ctx_.ws->head4_xpack, ctx_.ws->head4_cand_v,
                                        ctx_.ws->head4_cand_i, argmax_keys, s);
}

void Forward::lm_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s,
                      bool batched) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("lm_head: too many rows");
    const BatchedDenseScope batched_scope(batched_dense_, batched);
    const Fp8Weight& lh = (rows >= 64 && ctx_.weights->lm_head_int8().codes != nullptr)
                              ? ctx_.weights->lm_head_int8()
                              : ctx_.weights->lm_head();
    if (ctx_.tp2 != nullptr) {
        dense(mix, rows, lh, k::linear_store_f32(ctx_.ws->logits_half), s);
        float* full_dst = ctx_.tp2_full_logits_r0 ? ctx_.tp2_full_logits_r0 : logits;
        k::tp2_gather_logits_half(*ctx_.tp2, /*flag_idx=*/80, rows, dims::kLocalVocab, dims::kVocab,
                                  ctx_.ws->logits_half, full_dst, s);
    } else {
        dense(mix, rows, lh, k::linear_store_f32(logits), s);
    }
}

void Forward::draft_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("draft_head: too many rows");
    if (!ctx_.weights->draft_head().codes) throw std::logic_error("draft_head: no draft vocabulary");
    dense(mix, rows, ctx_.weights->draft_head(), k::linear_store_f32(logits), s);
}

void Forward::ple(const StepIo& io, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const PleWeights& w = ctx_.weights->ple();
    if (ctx_.ple_device_table.data != nullptr && io.batch != nullptr) {
        k::ple_gather_dequant_batched(ctx_.ple_device_table, io.tokens, io.batch->ple_history,
                                      io.batch->seqs, io.batch->B, io.batch->W, ws.E, s);
    } else if (ctx_.ple_device_table.data != nullptr) {
        k::ple_gather_dequant(ctx_.ple_device_table, io.tokens, io.T, io.ple_history_dev,
                              io.ple_prev1, io.ple_prev2, ws.E, s, io.tree_parent);
    } else if (ctx_.ple_int4) {
        const uint8_t* rows = io.ple_rows ? io.ple_rows : ctx_.ple_rows;
        k::ple_dequant_int4(rows, io.T, ctx_.ple_weight_scale, ws.E, s, io.ple_ready_flag,
                            io.ple_expected_seq);
        if (io.ple_done) check(cudaEventRecord(io.ple_done, s), "ple_done record");
    } else {
        const uint8_t* rows = io.ple_rows ? io.ple_rows : ctx_.ple_rows;
        k::ple_dequant(rows, io.T, ctx_.ple_weight_scale, ws.E, s, io.ple_ready_flag,
                       io.ple_expected_seq);
        if (io.ple_done) check(cudaEventRecord(io.ple_done, s), "ple_done record");
    }
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        dense(ws.E, io.T, w.value, k::linear_store_bf16(ws.V), aux);
    }
    dense(ws.E, io.T, w.key, k::linear_store_bf16(ws.K), s);
    if (aux) {
        join_aux(s);
    } else {
        dense(ws.E, io.T, w.value, k::linear_store_bf16(ws.V), s);
    }
    const k::PleMixWeights mw{w.norm_key.data, w.norm_query.data, w.norm_conv.data, w.conv.data};
    if (io.batch != nullptr) {
        k::ple_mix_batched(ws.X, ws.K, ws.V, mw, io.batch->views->ple(), io.batch->seqs,
                           io.batch->B, io.batch->W, ws.c_record,
                           /*commit_state=*/io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s);
        return;
    }
    k::ple_mix(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state(), ws.c_record, io.T,
               /*commit_state=*/io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s,
               io.tree_parent, io.tree_depth);
}

void Forward::gdn(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass) {
    Workspace& ws       = *ctx_.ws;
    ModelState& st      = *ctx_.state;
    const GdnWeights& w = ctx_.weights->layer(l).gdn;
    const int32_t gi    = dims::gdn_index(l);
    const int32_t T     = io.T;
    static const bool gdn_fused_pf = [] {
        const char* v = std::getenv("QWENGINE_GDN_FUSED_PREFILL");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool pf_overlap_ab = (io.pass == Pass::Prefill) && gdn_fused_pf && (T > 64);
    const cudaStream_t aux =
        pf_overlap_ab ? fork_aux_stream(s) : fork_aux(io, s, AuxWork::SmallBf16);
    if (aux) {
        dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), aux);
    }
    {
        auto ep = k::linear_store_bf16(ws.qkvz);
        const bool use_h64 = mix_h64_valid_ && w.qkvz.is_int8 && w.qkvz.is_h64 && !ctx_.dense_bf16 &&
                             T <= 8 && !k::linear_fp8_will_use_int8_a8(w.qkvz.n, w.qkvz.k, T, ctx_.fp8_path);
        ep.pre_h64 = use_h64;
        dense(use_h64 ? ws.mix_h64 : ws.mix, T, w.qkvz, ep, s);
    }
    const k::GdnFusedGate fg{ws.ab, w.A_log.data, w.dt_bias.data};
    switch (io.pass) {
    case Pass::Prefill: {
        if (gdn_fused_pf && T >= 32) {
            if (pf_overlap_ab && aux) {
                join_aux(s);
            } else if (!aux) {
                dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
            }
            k::gdn_prefill_fused(ws.qkvz, w.conv.data, st.gdn_conv(gi, loop_pass),
                                 st.gdn_conv(gi, loop_pass), ws.ab, w.A_log.data, w.dt_bias.data,
                                 st.gdn_recurrent(gi, loop_pass), st.gdn_recurrent(gi, loop_pass),
                                 ws.core, T, ws.gdn_ws, ws.gdn_ws_bytes, ws.conv_out, ws.g,
                                 ws.beta, s);
            break;
        }
        const cudaStream_t pf_aux = (T > 64) ? fork_aux_stream(s) : nullptr;
        if (pf_aux) {
            dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), pf_aux);
            k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, pf_aux);
        } else {
            dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
        }
        k::gdn_conv_prefill(ws.qkvz, w.conv.data, st.gdn_conv(gi, loop_pass),
                            st.gdn_conv(gi, loop_pass), ws.conv_out, T, s);
        if (pf_aux) {
            join_aux(s);
        } else {
            k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
        }
        k::gdn_prefill(ws.conv_out, ws.g, ws.beta, st.gdn_recurrent(gi, loop_pass),
                       st.gdn_recurrent(gi, loop_pass), ws.core, T, ws.gdn_ws, ws.gdn_ws_bytes, s);
        break;
    }
    case Pass::Decode:
        if (!aux) dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
        if (io.batch != nullptr) {
            const k::GdnSlotView* views = io.batch->views->gdn(loop_pass);
            k::gdn_conv_decode_batched(ws.qkvz, w.conv.data, views, gi, io.batch->seqs,
                                       io.batch->B, ws.conv_out, s);
            if (aux) join_aux(s);
            k::gdn_recurrent_decode_batched(ws.conv_out, nullptr, nullptr, views, gi,
                                            io.batch->seqs, io.batch->B, ws.core, s, &fg);
            break;
        }
        k::gdn_conv_decode(ws.qkvz, w.conv.data, st.gdn_pool(loop_pass), gi, st.gdn_control(),
                           ws.conv_out, s, 1, &st.gdn_records(loop_pass));
        if (aux) join_aux(s);
        k::gdn_recurrent_decode(ws.conv_out, nullptr, nullptr, st.gdn_pool(loop_pass), gi,
                                st.gdn_control(), ws.core, s, 1, &st.gdn_records(loop_pass), &fg);
        break;
    case Pass::Verify:
        if (!aux) dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
        if (io.batch != nullptr) {
            const k::GdnSlotView* views = io.batch->views->gdn(loop_pass);
            k::gdn_conv_record_batched(ws.qkvz, w.conv.data, views, gi, io.batch->seqs,
                                       io.batch->B, io.batch->W, ws.conv_out, s);
            if (aux) join_aux(s);
            k::gdn_recurrent_record_batched(ws.conv_out, nullptr, nullptr, views, gi,
                                            io.batch->seqs, io.batch->B, io.batch->W, ws.core, s,
                                            &fg);
            break;
        }
        k::gdn_conv_record(ws.qkvz, w.conv.data, st.gdn_pool(loop_pass), gi, st.gdn_control(),
                           st.gdn_records(loop_pass), T, ws.conv_out, s, 1, io.tree_parent);
        if (aux) join_aux(s);
        k::gdn_recurrent_record(ws.conv_out, nullptr, nullptr, st.gdn_pool(loop_pass), gi,
                                st.gdn_control(), st.gdn_records(loop_pass), T, ws.core, s, 1,
                                &fg, io.tree_parent, io.tree_depth, io.tree_branch_mask);
        break;
    }
    const bool will_a8 =
        w.out.is_int8 && w.out.is_h64 && !ctx_.dense_bf16 && !proj_in_hook_ &&
        k::linear_fp8_will_use_int8_a8(w.out.n, w.out.k, T, ctx_.fp8_path);
    const bool fuse_gdn_h64 =
        w.out.is_int8 && w.out.is_h64 && !ctx_.dense_bf16 && !proj_in_hook_ && !will_a8;
    bool fuse_gdn_a8 = false;
    if (will_a8) {
        void* ws_ptr         = nullptr;
        std::size_t ws_bytes = 0;
        slice_linear_ws(ws, ctx_, T, s, ws_ptr, ws_bytes);
        if (ws_ptr != nullptr &&
            ws_bytes >= k::detail::fp8_a8_workspace_bytes(T, dims::kGdnValueDim)) {
            auto a8 = k::detail::fp8_a8_workspace(ws_ptr, ws_bytes, T, dims::kGdnValueDim);
            k::gdn_out_norm_a8(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows,
                               w.norm.data, a8.codes, a8.scales, T, s);
            fuse_gdn_a8 = true;
        }
    }
    if (!fuse_gdn_a8) {
        k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows, w.norm.data,
                        ws.normed, T, s, fuse_gdn_h64);
    }
    if (proj_in_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "proj_in_hook gdn");
        proj_in_hook_(l, 0, ws.normed, dims::kGdnValueDim, T);
    }
    const bool ablate_attn = ctx_.ablation && ctx_.ablation->dir_attn && ctx_.ablation->w_attn &&
                             (io.pass != Pass::Prefill || ((ctx_.ablation->attn_mask >> l) & 1ull));
    if (ablate_attn) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "gdn ablate zero");
        auto ep        = k::linear_gr_write(ws.X_mtp, ws.inj);
        ep.pre_h64     = fuse_gdn_h64;
        ep.prequant_a8 = fuse_gdn_a8;
        dense(ws.normed, T, w.out, ep, s);
        step_ablate_delta_add(
            ws.X, ws.X_mtp, ctx_.ablation->dir_attn + std::size_t(l) * dims::kHidden,
            ctx_.ablation->w_attn + l, T, s,
            ctx_.ablation->dir2_attn ? ctx_.ablation->dir2_attn + std::size_t(l) * dims::kHidden : nullptr,
            ctx_.ablation->w2_attn ? ctx_.ablation->w2_attn + l : nullptr);
    } else {
        if (ctx_.tp2 != nullptr) {
            const int ar_idx = 2 * l;
            const GrWeights& mgr = ctx_.weights->layer(l).mlp_gr;
            static const bool direct_p2p_env = [] {
                const char* v = std::getenv("QWENGINE_DIRECT_P2P");
                return v == nullptr || std::atoi(v) != 0;
            }();
            const bool direct_p2p = sp_gr_ && direct_p2p_env && (T <= 512) && !ctx_.dense_bf16;
            auto ep = direct_p2p
                          ? k::linear_store_bf16(ctx_.tp2->partial_buf(ar_idx),
                                                 ctx_.tp2->peer_partial_buf(ar_idx), T >> 1,
                                                 ctx_.tp2->rank)
                          : k::linear_store_bf16(ctx_.tp2->partial_buf(ar_idx));
            ep.pre_h64     = fuse_gdn_h64;
            ep.prequant_a8 = fuse_gdn_a8;
            if (sp_gr_) {
                dense(ws.normed, T, w.out, ep, s);
                float* X_half =
                    ws.X + std::size_t(ctx_.tp2->rank * (T >> 1)) * dims::kStreamHidden;
                rs_gr_write_norm_prequant(ar_idx, T, ws.inj, X_half, mgr, s, direct_p2p);
            } else {
                dense(ws.normed, T, w.out, ep, s);
                const bool def_inj = defer_inj_enabled() && !current_device_supports_cluster() &&
                                     T >= 2 && T <= 64 && gr_down_ksplit_ok(T, mgr.down);
                k::tp2_allreduce_gr_write_norm(*ctx_.tp2, ar_idx, T, ws.inj, ws.X,
                                               mgr.hc_norm.data,
                                               def_inj ? nullptr : mgr.inject.data,
                                               ws.Xn, def_inj ? nullptr : ws.inj, s);
                inj_deferred_ = def_inj;
            }
        } else {
            auto ep        = k::linear_gr_write(ws.X, ws.inj);
            ep.pre_h64     = fuse_gdn_h64;
            ep.prequant_a8 = fuse_gdn_a8;
            dense(ws.normed, T, w.out, ep, s);
        }
    }
}

void Forward::qsa_batched(const QsaWeights& w, int32_t cache, const StepIo& io, cudaStream_t s,
                          bool apply_h64) {
    Workspace& ws               = *ctx_.ws;
    const BatchStepIo& b        = *io.batch;
    const k::QsaSlotView* views = b.views->qsa(cache);
    const k::QsaKvFormat format = b.views->kv_format();
    const int32_t T             = io.T;
    const int32_t max_blocks    = b.views->max_blocks();
    const cudaStream_t aux      = fork_aux(io, s, AuxWork::SmallBf16);
    if (aux) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), aux);
        k::indexer_prepare_batched(ws.idx, views, b.seqs, b.B, b.W, w.idx_q_norm.data,
                                   w.idx_k_norm.data, ws.q_idx, aux, b.views->idx_keys());
        k::indexer_score_topk_batched(ws.q_idx, views, b.seqs, b.row_positions, b.B, b.W,
                                      max_blocks, ws.score_ws, ws.score_ws_bytes, ws.selected,
                                      ws.counts, aux, b.views->idx_keys());
    }
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    if (!aux) dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append_batched(format, views, b.seqs, b.B, b.W, ws.qkv, w.q_norm.data,
                                          w.k_norm.data, ws.q, s);
    if (aux) {
        join_aux(s);
    } else {
        k::indexer_prepare_batched(ws.idx, views, b.seqs, b.B, b.W, w.idx_q_norm.data,
                                   w.idx_k_norm.data, ws.q_idx, s, b.views->idx_keys());
        k::indexer_score_topk_batched(ws.q_idx, views, b.seqs, b.row_positions, b.B, b.W,
                                      max_blocks, ws.score_ws, ws.score_ws_bytes, ws.selected,
                                      ws.counts, s, b.views->idx_keys());
    }
    k::qsa_attention_batched(format, views, b.seqs, b.B, b.W, ws.q, ws.qkv, ws.selected, ws.counts,
                             ws.attn_ws, ws.attn_ws_bytes, ws.attn, s, apply_h64);
}

void Forward::qsa(const QsaWeights& w, int32_t cache, int32_t layer_idx, float* X, const StepIo& io,
                  cudaStream_t s) {
    const bool fuse_qsa_h64 =
        w.o.is_int8 && w.o.is_h64 && !ctx_.dense_bf16 && !proj_in_hook_ &&
        !k::linear_fp8_will_use_int8_a8(w.o.n, w.o.k, io.T, ctx_.fp8_path);
    if (io.batch != nullptr) {
        qsa_batched(w, cache, io, s, fuse_qsa_h64);
        qsa_output(w, layer_idx, X, io, s, fuse_qsa_h64);
        return;
    }
    Workspace& ws           = *ctx_.ws;
    const QsaLayerState& st = ctx_.state->qsa(cache);
    const int32_t T         = io.T;
    const int32_t max_blocks = io.pass == Pass::Prefill
                                   ? std::max<int32_t>(1, (io.last_position + 1) / 4)
                                   : ctx_.state->max_blocks();
    const bool is_tree = (io.tree_parent != nullptr && layer_idx >= 0);
    __nv_bfloat16* tree_idx_k_layer =
        is_tree ? (ws.qsa_tree_idx_k +
                   std::size_t(cache) * dims::kMaxStepTokens * dims::kIndexerHeadDim)
                : nullptr;
    const int32_t* tree_pos0_dev = is_tree ? &io.positions[0] : nullptr;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), aux);
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, aux, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev, st.idx_keys, tree_idx_k_layer);
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, aux, st.idx_keys);
    }
    const cudaStream_t pf_aux =
        (!aux && io.pass == Pass::Prefill && T > 64 && !ctx_.dense_bf16) ? fork_aux_stream(s) : nullptr;
    if (pf_aux) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), pf_aux);
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, pf_aux, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev, st.idx_keys, tree_idx_k_layer);
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, pf_aux, st.idx_keys);
    }
    {
        auto ep = k::linear_store_bf16(ws.qkv);
        const bool use_h64 = mix_h64_valid_ && w.qkv.is_int8 && w.qkv.is_h64 && !ctx_.dense_bf16 &&
                             T <= 8 && !k::linear_fp8_will_use_int8_a8(w.qkv.n, w.qkv.k, T, ctx_.fp8_path);
        ep.pre_h64 = use_h64;
        dense(use_h64 ? ws.mix_h64 : ws.mix, T, w.qkv, ep, s);
    }
    if (!aux && !pf_aux) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    }
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, io.mrope_pos, io.mrope_ld, io.rope_delta_dev,
                                  tree_pos0_dev);
    cudaEvent_t sparse_ready = nullptr;
    if (pf_aux && !qsa_index_hook_) {
        check(cudaEventRecord(aux_join_, pf_aux), "pf_aux sparse ready");
        sparse_ready = aux_join_;
    } else if (aux || pf_aux) {
        join_aux(s);
    } else {
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, s, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev, st.idx_keys, tree_idx_k_layer);
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, s, st.idx_keys);
    }
    if (qsa_index_hook_ && io.pass == Pass::Prefill && layer_idx >= 0) {
        check(cudaStreamSynchronize(s), "qsa_index_hook");
        qsa_index_hook_(layer_idx, ws.q_idx, st.block_keys, ws.selected, ws.counts, T);
    }
    const int32_t first_pos = (io.pass == Pass::Prefill) ? (io.last_position - T + 1) : -1;
    k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s, first_pos, fuse_qsa_h64, tree_pos0_dev,
                     is_tree ? io.tree_anc : nullptr, sparse_ready);
    qsa_output(w, layer_idx, X, io, s, fuse_qsa_h64);
}

void Forward::qsa_output(const QsaWeights& w, int32_t layer_idx, float* X, const StepIo& io,
                         cudaStream_t s, bool pre_h64) {
    Workspace& ws   = *ctx_.ws;
    const int32_t T = io.T;
    if (proj_in_hook_ && io.pass == Pass::Prefill && layer_idx >= 0) {
        check(cudaStreamSynchronize(s), "proj_in_hook qsa");
        proj_in_hook_(layer_idx, 0, ws.attn, dims::kQsaAttnOut, T);
    }
    const bool ablate_attn = layer_idx >= 0 && ctx_.ablation && ctx_.ablation->dir_attn &&
                             ctx_.ablation->w_attn &&
                             (io.pass != Pass::Prefill || ((ctx_.ablation->attn_mask >> layer_idx) & 1ull));
    if (ablate_attn) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "qsa ablate zero");
        auto ep = k::linear_gr_write(ws.X_mtp, ws.inj);
        ep.pre_h64 = pre_h64;
        dense(ws.attn, T, w.o, ep, s);
        step_ablate_delta_add(
            X, ws.X_mtp, ctx_.ablation->dir_attn + std::size_t(layer_idx) * dims::kHidden,
            ctx_.ablation->w_attn + layer_idx, T, s,
            ctx_.ablation->dir2_attn ? ctx_.ablation->dir2_attn + std::size_t(layer_idx) * dims::kHidden : nullptr,
            ctx_.ablation->w2_attn ? ctx_.ablation->w2_attn + layer_idx : nullptr);
    } else {
        if (ctx_.tp2 != nullptr && layer_idx >= 0) {
            const int ar_idx = 2 * layer_idx;
            const GrWeights& mgr = ctx_.weights->layer(layer_idx).mlp_gr;
            static const bool direct_p2p_env = [] {
                const char* v = std::getenv("QWENGINE_DIRECT_P2P");
                return v == nullptr || std::atoi(v) != 0;
            }();
            const bool direct_p2p = sp_gr_ && direct_p2p_env && (T <= 512) && !ctx_.dense_bf16;
            auto ep = direct_p2p
                          ? k::linear_store_bf16(ctx_.tp2->partial_buf(ar_idx),
                                                 ctx_.tp2->peer_partial_buf(ar_idx), T >> 1,
                                                 ctx_.tp2->rank)
                          : k::linear_store_bf16(ctx_.tp2->partial_buf(ar_idx));
            ep.pre_h64 = pre_h64;
            if (sp_gr_) {
                dense(ws.attn, T, w.o, ep, s);
                float* X_half = X + std::size_t(ctx_.tp2->rank * (T >> 1)) * dims::kStreamHidden;
                rs_gr_write_norm_prequant(ar_idx, T, ws.inj, X_half, mgr, s, direct_p2p);
            } else {
                dense(ws.attn, T, w.o, ep, s);
                const bool def_inj = defer_inj_enabled() && !current_device_supports_cluster() &&
                                     T >= 2 && T <= 64 && gr_down_ksplit_ok(T, mgr.down);
                k::tp2_allreduce_gr_write_norm(*ctx_.tp2, ar_idx, T, ws.inj, X,
                                               mgr.hc_norm.data,
                                               def_inj ? nullptr : mgr.inject.data,
                                               ws.Xn, def_inj ? nullptr : ws.inj, s);
                inj_deferred_ = def_inj;
            }
        } else {
            auto ep = k::linear_gr_write(X, ws.inj);
            ep.pre_h64 = pre_h64;
            dense(ws.attn, T, w.o, ep, s);
        }
    }
}

void Forward::moe(const MoeWeights& w, int32_t l, float* X, const StepIo& io, cudaStream_t s,
                  const GrWeights* next_attn_gr) {
    Workspace& ws = *ctx_.ws;
    const int32_t T = io.T;
    const bool mtp = l < 0;
    const k::Nvfp4Experts& exp = mtp ? ctx_.weights->mtp().experts : ctx_.weights->layer(l).experts;
    const bool ablate_mlp =
        !mtp && ctx_.ablation && ctx_.ablation->dir_mlp && ctx_.ablation->w_mlp &&
        (io.pass != Pass::Prefill || ((ctx_.ablation->mlp_mask >> l) & 1ull));
    float* target_X = X;
    if (ablate_mlp) {
        check(cudaMemsetAsync(ws.X_mtp, 0,
                              std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "moe ablate zero");
        target_X = ws.X_mtp;
    }
    static const int32_t moe_prefill_min_t = [] {
        const char* v = std::getenv("QWENGINE_MOE_PREFILL_MIN_T");
        return v ? std::atoi(v) : (k::kMoeGroupedMaxTokens + 1);
    }();
    static const int32_t moe_batch_prefill_min_t = [] {
        const char* v = std::getenv("QWENGINE_MOE_BATCH_PREFILL_MIN_T");
        return v ? std::atoi(v) : 48;
    }();
    const int32_t eff_moe_prefill_min_t =
        (io.batch != nullptr) ? std::min(moe_prefill_min_t, moe_batch_prefill_min_t)
                              : moe_prefill_min_t;
    if (io.pass == Pass::Prefill || T >= eff_moe_prefill_min_t) {
        const bool split_router256 = (T > 256) && !ctx_.dense_bf16;
        const int32_t router_ld    = split_router256 ? dims::kExperts : dims::kRouterStride;
        const float* shared_gate_p =
            split_router256 ? (ws.router + std::size_t(T) * dims::kExperts)
                            : (ws.router + dims::kExperts);
        const int32_t shared_gate_ld = split_router256 ? 1 : dims::kRouterStride;
        if (split_router256) {
            const Bf16Weight router256{w.router.data, dims::kExperts, dims::kHidden};
            dense(ws.mix, T, router256, k::linear_store_f32(ws.router), s);
        } else {
            dense(ws.mix, T, w.router, k::linear_store_f32(ws.router), s);
        }
        // Overlap shared-expert dense GEMMs on aux_stream with routed MoE prefill
        // (topk + route + NVFP4 Up/Down); moe_prefill does not touch ws.linear_ws,
        // and joins aux_join_ immediately before prefill_combine_gr_kernel reads ws.y_shared.
        const bool overlap_shared =
            aux_fork_ != nullptr && ctx_.aux_stream != nullptr && ctx_.aux_stream != s &&
            !proj_in_hook_ && T > 64;
        const cudaStream_t shared_s = overlap_shared ? fork_aux_stream(s) : s;
        if (split_router256) {
            step_shared_gate_dot_k2048(
                ws.mix, w.router.data + std::size_t(dims::kExperts) * dims::kHidden, T,
                const_cast<float*>(shared_gate_p), shared_s);
        }
        dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), shared_s);
        if (proj_in_hook_ && !mtp) {
            check(cudaStreamSynchronize(s), "proj_in_hook shared");
            proj_in_hook_(l, 1, ws.shared_h, dims::kSharedInter, T);
        }
        dense(ws.shared_h, T, w.shared_down,
              k::linear_shared_scale(ws.y_shared, shared_gate_p, shared_gate_ld),
              shared_s);
        cudaEvent_t y_shared_ready = nullptr;
        if (overlap_shared && shared_s != s) {
            check(cudaEventRecord(aux_join_, shared_s), "prefill shared ready");
            y_shared_ready = aux_join_;
        }
        k::MoeNextGrNorm next{};
        const k::MoeNextGrNorm* next_ptr = nullptr;
        if (next_attn_gr != nullptr && !ablate_mlp) {
            next.hc_norm = next_attn_gr->hc_norm.data;
            next.inject  = next_attn_gr->inject.data;
            next.Xn      = ws.Xn;
            next.inj_out = ws.inj;
            next_ptr     = &next;
        }
        if (ctx_.tp2 != nullptr && !mtp) {
            const int ar_idx = 2 * l + 1;
            static const bool direct_p2p_env = [] {
                const char* v = std::getenv("QWENGINE_DIRECT_P2P");
                return v == nullptr || std::atoi(v) != 0;
            }();
            const bool direct_p2p = sp_gr_ && direct_p2p_env && (T <= 512) && !ctx_.dense_bf16;
            k::moe_prefill_bf16_partial(
                ws.mix, ws.router, router_ld, T, exp, ws.y_shared,
                ctx_.tp2->partial_buf(ar_idx), ws.moe_prefill, s, y_shared_ready,
                direct_p2p ? ctx_.tp2->peer_partial_buf(ar_idx) : nullptr,
                direct_p2p ? (T >> 1) : 0, direct_p2p ? ctx_.tp2->rank : 0);
            if (sp_gr_) {
                float* X_half =
                    target_X + std::size_t(ctx_.tp2->rank * (T >> 1)) * dims::kStreamHidden;
                if (next_attn_gr != nullptr && !ablate_mlp) {
                    rs_gr_write_norm_prequant(ar_idx, T, ws.inj, X_half, *next_attn_gr, s, direct_p2p);
                } else {
                    k::tp2_reduce_scatter_gr_write(*ctx_.tp2, ar_idx, T, ws.inj, X_half, s, direct_p2p);
                }
            } else if (next_attn_gr != nullptr && !ablate_mlp) {
                k::tp2_allreduce_gr_write_norm(*ctx_.tp2, ar_idx, T, ws.inj, target_X,
                                               next_attn_gr->hc_norm.data, next_attn_gr->inject.data,
                                               ws.Xn, ws.inj, s);
            } else {
                k::tp2_allreduce_gr_write(*ctx_.tp2, ar_idx, T, ws.inj, target_X, s);
            }
        } else {
            k::moe_prefill(ws.mix, ws.router, router_ld, T, exp, ws.y_shared, ws.inj, target_X,
                           ws.moe_prefill, s, y_shared_ready, next_ptr);
        }
    } else {
        static const int env_fused_router = []() {
            const char* e = std::getenv("QWENGINE_FUSED_ROUTER");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        const bool fused_router = (env_fused_router != 0) && T >= 1 && T <= 8 &&
                                  ws.moe_decode.router_partials != nullptr &&
                                  ws.moe_decode.router_done != nullptr;
        auto shared_up_ep = k::linear_swiglu(ws.shared_h);
        const bool shared_use_h64 =
            mix_h64_valid_ && w.shared_gate_up.is_int8 && w.shared_gate_up.is_h64 &&
            !ctx_.dense_bf16 && T <= 8 &&
            !k::linear_fp8_will_use_int8_a8(w.shared_gate_up.n, w.shared_gate_up.k, T, ctx_.fp8_path);
        shared_up_ep.pre_h64 = shared_use_h64;
        const __nv_bfloat16* shared_x = shared_use_h64 ? ws.mix_h64 : ws.mix;
        cudaStream_t aux = nullptr;
        if (fused_router && (aux = fork_aux(io, s, AuxWork::Fp8)) != nullptr) {
            dense(shared_x, T, w.shared_gate_up, shared_up_ep, aux);
            k::moe_router_and_route_decode(ws.mix, w.router.data, T, ws.router, ws.moe_decode, s);
            check(cudaEventRecord(aux_mid_, s), "router ready");
            check(cudaStreamWaitEvent(aux, aux_mid_, 0), "shared_down wait router");
            dense(ws.shared_h, T, w.shared_down,
                  k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterStride),
                  aux);
        } else if (fused_router) {
            k::moe_router_and_route_decode(ws.mix, w.router.data, T, ws.router, ws.moe_decode, s);
            dense(shared_x, T, w.shared_gate_up, shared_up_ep, s);
            dense(ws.shared_h, T, w.shared_down,
                  k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterStride),
                  s);
        } else {
            dense(ws.mix, T, w.router, k::linear_store_f32(ws.router), s);
            aux                       = fork_aux(io, s, AuxWork::Fp8);
            const cudaStream_t shared = aux ? aux : s;
            dense(shared_x, T, w.shared_gate_up, shared_up_ep, shared);
            dense(ws.shared_h, T, w.shared_down,
                  k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterStride),
                  shared);
        }
        const k::MoeGroupedWorkspace& g = ws.moe_grouped;
        static const int32_t moe_grouped_min_t = [] {
            const char* v = std::getenv("QWENGINE_MOE_GROUPED_MIN_T");
            return (v && *v) ? std::atoi(v) : 9;
        }();
        if (T >= moe_grouped_min_t && g.act != nullptr && T <= k::kMoeGroupedMaxTokens) {
            // Batched verify step of B x W > 8 rows: group the rows by expert so each active
            // expert's weights are read once for all rows routed to it, instead of once per
            // 8-row chunk. Every row's result is bitwise the same as in the 8-row decode kernels
            // (same per-row arithmetic; rows are independent MMA columns), so batched rows still
            // match a decode/verify step of their own sequence.
            k::moe_route_grouped(ws.router, dims::kRouterStride, T, g, s);
            k::moe_up_grouped(ws.mix, T, exp, g, s);
            if (aux) join_aux(s);
            if (ctx_.tp2 != nullptr && !mtp) {
                const int ar_idx = 2 * l + 1;
                k::moe_down_combine_grouped(T, exp, g, ws.y_shared,
                                            ctx_.tp2->partial_buf(ar_idx), /*pdl=*/!ablate_mlp, s);
                if (next_attn_gr != nullptr && !ablate_mlp) {
                const bool def_inj = defer_inj_enabled() && !current_device_supports_cluster() &&
                                     T >= 2 && T <= 64 && gr_down_ksplit_ok(T, (*next_attn_gr).down);
                k::tp2_allreduce_gr_write_norm(*ctx_.tp2, ar_idx, T, ws.inj, target_X,
                                               (*next_attn_gr).hc_norm.data,
                                               def_inj ? nullptr : (*next_attn_gr).inject.data,
                                               ws.Xn, def_inj ? nullptr : ws.inj, s);
                inj_deferred_ = def_inj;
                } else {
                    k::tp2_allreduce_gr_write(*ctx_.tp2, ar_idx, T, ws.inj, target_X, s);
                }
            } else {
                k::moe_down_combine_grouped(T, exp, g, ws.y_shared, ws.inj, target_X,
                                            /*pdl=*/!ablate_mlp, s);
            }
        } else {
            // The decode kernels take up to kMaxStepTokens rows; more rows run as consecutive
            // 8-row chunks. The chunks share ws.moe_decode: each chunk's route/up write it only
            // after their pdl_wait, i.e. after the previous chunk's down_combine finished reading it.
            constexpr int32_t kChunk = 8;
            const bool tp2_moe = (ctx_.tp2 != nullptr && !mtp);
            for (int32_t r0 = 0; r0 < T; r0 += kChunk) {
                const int32_t M = std::min(kChunk, T - r0);
                const bool use_compact = !fused_router && ws.moe_decode.uexp != nullptr;
                if (!fused_router) {
                    if (use_compact) {
                        k::moe_route_decode(ws.router + std::size_t(r0) * dims::kRouterStride,
                                            dims::kRouterStride, M, ws.moe_decode, s);
                    } else {
                        k::moe_route_decode(ws.router + std::size_t(r0) * dims::kRouterStride,
                                            dims::kRouterStride, M, ws.moe_decode.idx, ws.moe_decode.wts, s);
                    }
                }
                if (use_compact) {
                    k::moe_up_decode(ws.mix + std::size_t(r0) * dims::kHidden, M, exp,
                                     ws.moe_decode, /*pdl=*/true, s);
                } else {
                    k::moe_up_decode(ws.mix + std::size_t(r0) * dims::kHidden, M, ws.moe_decode.idx, exp,
                                     ws.moe_decode.act, /*pdl=*/true, s);
                }
                if (aux && r0 == 0) join_aux(s);
                if (tp2_moe) {
                    if (use_compact) {
                        k::moe_down_combine_decode(M, exp, ws.moe_decode,
                                                   ws.y_shared + std::size_t(r0) * dims::kHidden,
                                                   ctx_.tp2->partial_buf(2 * l + 1) + std::size_t(r0) * dims::kHidden,
                                                   /*pdl=*/!ablate_mlp, s);
                    } else {
                        k::moe_down_combine_decode(ws.moe_decode.act, M, ws.moe_decode.idx, ws.moe_decode.wts,
                                                   exp, ws.y_shared + std::size_t(r0) * dims::kHidden,
                                                   ctx_.tp2->partial_buf(2 * l + 1) + std::size_t(r0) * dims::kHidden,
                                                   /*pdl=*/!ablate_mlp, s);
                    }
                } else {
                    k::moe_down_combine_decode(ws.moe_decode.act, M, ws.moe_decode.idx, ws.moe_decode.wts,
                                               exp, ws.y_shared + std::size_t(r0) * dims::kHidden,
                                               ws.inj + std::size_t(r0) * dims::kStreams,
                                               target_X + std::size_t(r0) * dims::kStreamHidden,
                                               /*pdl=*/!ablate_mlp, s);
                }
            }
            if (tp2_moe) {
                const int ar_idx = 2 * l + 1;
                if (next_attn_gr != nullptr && !ablate_mlp) {
                const bool def_inj = defer_inj_enabled() && !current_device_supports_cluster() &&
                                     T >= 2 && T <= 64 && gr_down_ksplit_ok(T, (*next_attn_gr).down);
                k::tp2_allreduce_gr_write_norm(*ctx_.tp2, ar_idx, T, ws.inj, target_X,
                                               (*next_attn_gr).hc_norm.data,
                                               def_inj ? nullptr : (*next_attn_gr).inject.data,
                                               ws.Xn, def_inj ? nullptr : ws.inj, s);
                inj_deferred_ = def_inj;
                } else {
                    k::tp2_allreduce_gr_write(*ctx_.tp2, ar_idx, T, ws.inj, target_X, s);
                }
            }
        }
    }
    if (ablate_mlp) {
        step_ablate_delta_add(
            X, ws.X_mtp, ctx_.ablation->dir_mlp + std::size_t(l) * dims::kHidden,
            ctx_.ablation->w_mlp + l, T, s,
            ctx_.ablation->dir2_mlp ? ctx_.ablation->dir2_mlp + std::size_t(l) * dims::kHidden : nullptr,
            ctx_.ablation->w2_mlp ? ctx_.ablation->w2_mlp + l : nullptr);
    }
}

void Forward::layer(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass,
                    bool capture_dflash, bool skip_attn_gr_norm, const GrWeights* next_attn_gr) {
    if (io.batch != nullptr &&
        (io.pass == Pass::Prefill || io.T != io.batch->B * io.batch->W ||
         (io.pass == Pass::Decode && io.batch->W != 1))) {
        throw std::invalid_argument(
            "Forward::layer: batched steps are W = 1 decode or B x W verify, T = B * W");
    }
    Workspace& ws       = *ctx_.ws;
    const LayerWeights& L = ctx_.weights->layer(l);
    const BatchedDenseScope batched_scope(batched_dense_, io.batch != nullptr);
    if (l == dims::kPleLayer && loop_pass == 0) ple(io, s);
    if (sp_gr_) {
        const int32_t T_half         = io.T >> 1;
        const int32_t t_off          = ctx_.tp2->rank * T_half;
        float* X_half                = ws.X + std::size_t(t_off) * dims::kStreamHidden;
        __nv_bfloat16* mix_half      = ws.mix + std::size_t(t_off) * dims::kHidden;
        static const int fused_gr_peer_max_t = [] {
            const char* v = std::getenv("QWENGINE_FUSED_GR_PEER");
            if (v == nullptr) return 512;
            const int x = std::atoi(v);
            return x <= 0 ? 0 : (x == 1 ? 1000000 : x);
        }();
        if (io.T <= fused_gr_peer_max_t && !ctx_.dense_bf16) {
            __nv_bfloat16* peer_mix_half = ctx_.tp2->mix_peer + std::size_t(t_off) * dims::kHidden;
            gr_read(L.attn_gr, X_half, T_half, mix_half, s, skip_attn_gr_norm, io.batch != nullptr,
                    peer_mix_half);
            k::tp2_barrier(*ctx_.tp2, 100 + 2 * l, s);
        } else {
            gr_read(L.attn_gr, X_half, T_half, mix_half, s, skip_attn_gr_norm, io.batch != nullptr);
            k::tp2_allgather_mix_bf16(*ctx_.tp2, 100 + 2 * l, io.T, s);
        }
    } else {
        gr_read(L.attn_gr, ws.X, io.T, s, skip_attn_gr_norm, io.batch != nullptr);
    }
    if (capture_dflash && ctx_.dflash && ctx_.dflash->loaded()) {
        const int32_t tap_slot = ctx_.dflash->tap_slot_for_layer(l);
        if (tap_slot >= 0) {
            const int32_t row_off = std::max<int32_t>(0, io.T - ws.dflash_max_ctx_rows);
            k::dflash_capture_tap(ws.mix, io.T, row_off, tap_slot, ws.dflash_feat, s);
        }
    } else if (capture_dflash && ctx_.dmtp && ctx_.dmtp->loaded()) {
        const int32_t tap_slot = DmtpWeights::tap_slot_for_layer(l);
        if (tap_slot >= 0) k::dflash_capture_tap(ws.mix, io.T, 0, tap_slot, ws.dflash_feat, s);
    }
    if (gr_read_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "gr_read_hook attn");
        gr_read_hook_(l, 0, io.T);
    }
    if (L.qsa) {
        qsa(L.attn, ctx_.state->qsa_cache_index(l, loop_pass), l, ws.X, io, s);
    } else {
        gdn(l, io, s, loop_pass);
    }
    if (sp_gr_) {
        const int32_t T_half         = io.T >> 1;
        const int32_t t_off          = ctx_.tp2->rank * T_half;
        float* X_half                = ws.X + std::size_t(t_off) * dims::kStreamHidden;
        __nv_bfloat16* mix_half      = ws.mix + std::size_t(t_off) * dims::kHidden;
        static const int fused_gr_peer_m_max_t = [] {
            const char* v = std::getenv("QWENGINE_FUSED_GR_PEER");
            if (v == nullptr) return 512;
            const int x = std::atoi(v);
            return x <= 0 ? 0 : (x == 1 ? 1000000 : x);
        }();
        if (io.T <= fused_gr_peer_m_max_t && !ctx_.dense_bf16) {
            __nv_bfloat16* peer_mix_half = ctx_.tp2->mix_peer + std::size_t(t_off) * dims::kHidden;
            gr_read(L.mlp_gr, X_half, T_half, mix_half, s, /*skip_norm=*/true, io.batch != nullptr,
                    peer_mix_half);
            k::tp2_barrier(*ctx_.tp2, 101 + 2 * l, s);
        } else {
            gr_read(L.mlp_gr, X_half, T_half, mix_half, s, /*skip_norm=*/true, io.batch != nullptr);
            k::tp2_allgather_mix_bf16(*ctx_.tp2, 101 + 2 * l, io.T, s);
        }
    } else {
        gr_read(L.mlp_gr, ws.X, io.T, s, /*skip_norm=*/ctx_.tp2 != nullptr, io.batch != nullptr);
    }
    if (gr_read_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "gr_read_hook mlp");
        gr_read_hook_(l, 1, io.T);
    }
    moe(L.moe, l, ws.X, io, s, next_attn_gr);
}

void Forward::apply_loop_workspace_entry(int32_t pass_idx, int32_t T, cudaStream_t s) {
    Workspace& ws        = *ctx_.ws;
    const LoopWeights& lw = *ctx_.loop;
    const LoopConfig& lc  = lw.config();
    const auto& pw        = lw.entry_pass(pass_idx);
    k::loop_workspace_entry_prep(ws.loop_anchor, ws.loop_s_prev, lw.entry_norm_s_1p(),
                                 lw.entry_norm_a_1p(), pw.gs_tanh, lc.mul_ref_rms, T, ws.loop_cat,
                                 ws.X, s);
    dense(ws.loop_cat, T, lw.entry_a(), k::linear_store_bf16(ws.loop_mid), s);
    dense(ws.loop_mid, T, lw.entry_b(), k::linear_store_bf16(ws.loop_delta), s);
    k::loop_workspace_entry_finish(ws.loop_anchor, ws.X, ws.loop_delta, pw.gm_eff,
                                   lc.delta_rms_match, T, ws.X, s);
}

void Forward::apply_loop_mixer(const LoopMixerLayerWeights& m, int32_t pass_idx, int32_t T,
                               cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const LoopConfig& lc = ctx_.loop->config();
    const auto& pw       = m.passes.at(std::size_t(pass_idx - 1));
    k::loop_mixer_norm(ws.loop_s_prev, m.norm_1p, T, ws.loop_cat, s);
    dense(ws.loop_cat, T, m.mix_a, k::linear_store_bf16(ws.loop_mid), s);
    dense(ws.loop_mid, T, m.mix_b, k::linear_store_bf16(ws.loop_delta), s);
    k::loop_mixer_finish(ws.X, ws.loop_delta, pw.one_plus_dkappa_eff, pw.gamma_eff,
                         lc.delta_rms_match, T, s);
}

void Forward::all_layers(const StepIo& io, cudaStream_t s,
                         const std::function<void(int32_t)>& after_layer,
                         const std::function<void()>& after_layer0) {
    if (ctx_.tp2 != nullptr) {
        k::tp2_begin_step(*ctx_.tp2, s);
    }
    if (!ctx_.loop || !ctx_.loop->loaded()) {
        static const bool sp_gr_env = [] {
            const char* v = std::getenv("QWENGINE_TP2_SP_GR");
            return v == nullptr || std::atoi(v) != 0;
        }();
        static const int sp_gr_min_t = [] {
            const char* v = std::getenv("QWENGINE_SP_GR_MIN_T");
            return (v != nullptr && *v != 0) ? std::atoi(v) : 96;
        }();
        const bool can_sp_gr =
            sp_gr_env && ctx_.tp2 != nullptr && ctx_.tp2->mix_peer != nullptr &&
            ctx_.tp2->x_peer != nullptr && io.T >= sp_gr_min_t && (io.T & 1) == 0 && !gr_read_hook_ &&
            !ctx_.ablation && (io.pass != Pass::Prefill || !after_layer);
        bool have_attn_norm = false;
        for (int32_t l = 0; l < dims::kLayers; ++l) {
            sp_gr_ = can_sp_gr && (l >= dims::kPleLayer);
            const bool ablate_mlp =
                ctx_.ablation && ctx_.ablation->dir_mlp && ctx_.ablation->w_mlp &&
                ((ctx_.ablation->mlp_mask >> l) & 1ull);
            const bool fuse_next =
                (ctx_.tp2 != nullptr
                     ? ((io.pass != Pass::Prefill || !after_layer) && !gr_read_hook_ && !ablate_mlp &&
                        (l + 1 < dims::kLayers) && (l + 1 != dims::kPleLayer))
                     : (io.pass == Pass::Prefill && !after_layer && !gr_read_hook_ && !ablate_mlp &&
                        io.T > k::kGrNormDownMaxTokens && (l + 1 < dims::kLayers) &&
                        (l + 1 != dims::kPleLayer)));
            const GrWeights* next_gr = fuse_next ? &ctx_.weights->layer(l + 1).attn_gr : nullptr;
            layer(l, io, s, /*loop_pass=*/0, /*capture_dflash=*/true, have_attn_norm, next_gr);
            have_attn_norm = fuse_next;
            if (l == 0 && after_layer0) after_layer0();
            if (after_layer) after_layer(l);
        }
        sp_gr_          = false;
        xn_a8_prequant_ = false;
        if (can_sp_gr) {
            if (io.x_gather == XGatherMode::AllRows) {
                k::tp2_allgather_x_f32(*ctx_.tp2, /*flag_idx=*/190, io.T, s);
            } else if (io.x_gather == XGatherMode::LastRowOnly) {
                k::tp2_gather_x_last_row_f32(*ctx_.tp2, /*flag_idx=*/190, io.T, s);
            }
        }
        return;
    }

    Workspace& ws         = *ctx_.ws;
    const LoopWeights& lw = *ctx_.loop;
    const LoopConfig& lc  = lw.config();
    const int32_t cs      = lc.core_start;
    const int32_t ce      = lc.core_end;
    const int32_t P       = lc.num_passes;
    const std::size_t x_bytes = std::size_t(io.T) * dims::kStreamHidden * sizeof(float);

    // 1. Prelude [0, core_start).
    for (int32_t l = 0; l < cs; ++l) {
        layer(l, io, s, /*loop_pass=*/0, /*capture_dflash=*/true);
        if (after_layer) after_layer(l);
    }

    // Save anchor = Prelude exit state.
    check(cudaMemcpyAsync(ws.loop_anchor, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
          "loop save anchor");

    // 2. Core pass 0 [core_start, core_end).
    for (int32_t l = cs; l < ce; ++l) {
        layer(l, io, s, /*loop_pass=*/0, /*capture_dflash=*/false);
    }
    check(cudaMemcpyAsync(ws.loop_s_prev, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
          "loop save s_prev 0");
    if (lc.loop_cd_omega != 0.0f && lc.loop_cd_ref_first && P > 2) {
        check(cudaMemcpyAsync(ws.loop_s_ref, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
              "loop save s_ref 0");
    }

    // 3. Extra core passes p = 1 .. P - 1.
    for (int32_t p = 1; p < P; ++p) {
        const bool last_pass = (p + 1 == P);
        apply_loop_workspace_entry(p, io.T, s);
        for (int32_t l = cs; l < ce; ++l) {
            if (const LoopMixerLayerWeights* m = lw.mixer_for_layer(l)) {
                apply_loop_mixer(*m, p, io.T, s);
            }
            layer(l, io, s, p, /*capture_dflash=*/last_pass);
            if (last_pass && after_layer) after_layer(l);
        }
        if (!last_pass) {
            check(cudaMemcpyAsync(ws.loop_s_prev, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
                  "loop save s_prev");
        }
    }

    // 4. Optional LoopCD-Hidden extrapolation right before Coda.
    if (lc.loop_cd_omega != 0.0f) {
        const float* s_ref = (lc.loop_cd_ref_first && P > 2) ? ws.loop_s_ref : ws.loop_s_prev;
        k::loop_cd_hidden(ws.X, s_ref, lc.loop_cd_omega, lc.loop_cd_rms_global, io.T, s);
    }

    // 5. Coda [core_end, kLayers).
    for (int32_t l = ce; l < dims::kLayers; ++l) {
        layer(l, io, s, /*loop_pass=*/0, /*capture_dflash=*/true);
        if (after_layer) after_layer(l);
    }
}

void Forward::all_layers_cp2(const StepIo& io, const Cp2RunContext& cp, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    const int32_t T = io.T;
    const bool is_last_chunk = (cp.chunk_idx + 1 == cp.num_chunks);
    const std::uint64_t exp_bytes = ModelWeights::expert_layer_bytes();

    const int32_t res_n = ctx_.weights->cp_peer_expert_res_layers();
    if (cp.layer_begin == 0) {
        // Pre-stage first 2 non-resident peer NVFP4 expert layers on copy_stream.
        for (int pre = res_n; pre < res_n + 2 && pre < dims::kLayers; ++pre) {
        check(cudaMemcpyAsync(cp.expert_ring[pre & 1], ctx_.weights->peer_expert_raw(pre),
                              exp_bytes, cudaMemcpyDeviceToDevice, cp.copy_stream),
              "cp2 pre-stage peer expert");
            check(cudaEventRecord(cp.expert_ready[pre & 1], cp.copy_stream), "cp2 pre-stage ready");
        }
    }

    auto run_gdn_half = [&](const GdnWeights& w, ModelState& st, int32_t gi, __nv_bfloat16* out_bf16) {
        static const bool gdn_fused_cp2 = [] {
            const char* v = std::getenv("QWENGINE_GDN_FUSED_PREFILL");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const cudaStream_t ab_aux = (gdn_fused_cp2 && T > 64) ? fork_aux_stream(s) : nullptr;
        if (ab_aux) {
            dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), ab_aux);
        }
        dense(ws.mix, T, w.qkvz, k::linear_store_bf16(ws.qkvz), s);
        if (gdn_fused_cp2 && T >= 32) {
            if (ab_aux) {
                join_aux(s);
            } else {
                dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
            }
            k::gdn_prefill_fused(ws.qkvz, w.conv.data, st.gdn_conv(gi, 0), st.gdn_conv(gi, 0),
                                 ws.ab, w.A_log.data, w.dt_bias.data, st.gdn_recurrent(gi, 0),
                                 st.gdn_recurrent(gi, 0), ws.core, T, ws.gdn_ws, ws.gdn_ws_bytes,
                                 ws.conv_out, ws.g, ws.beta, s);
        } else {
            const cudaStream_t pf_aux = (T > 64) ? fork_aux_stream(s) : nullptr;
            if (pf_aux) {
                dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), pf_aux);
                k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, pf_aux);
            } else {
                dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
            }
            k::gdn_conv_prefill(ws.qkvz, w.conv.data, st.gdn_conv(gi, 0),
                                st.gdn_conv(gi, 0), ws.conv_out, T, s);
            if (pf_aux) {
                join_aux(s);
            } else {
                k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s);
            }
            k::gdn_prefill(ws.conv_out, ws.g, ws.beta, st.gdn_recurrent(gi, 0),
                           st.gdn_recurrent(gi, 0), ws.core, T, ws.gdn_ws, ws.gdn_ws_bytes, s);
        }
        const bool will_a8 =
            w.out.is_int8 && w.out.is_h64 && !ctx_.dense_bf16 &&
            k::linear_fp8_will_use_int8_a8(w.out.n, w.out.k, T, ctx_.fp8_path);
        const bool fuse_gdn_h64 =
            w.out.is_int8 && w.out.is_h64 && !ctx_.dense_bf16 && !will_a8;
        bool fuse_gdn_a8 = false;
        if (will_a8) {
            void* ws_ptr = nullptr;
            std::size_t ws_bytes = 0;
            slice_linear_ws(ws, ctx_, T, s, ws_ptr, ws_bytes);
            if (ws_ptr != nullptr &&
                ws_bytes >= k::detail::fp8_a8_workspace_bytes(T, dims::kGdnValueDim)) {
                auto a8 = k::detail::fp8_a8_workspace(ws_ptr, ws_bytes, T, dims::kGdnValueDim);
                k::gdn_out_norm_a8(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows,
                                   w.norm.data, a8.codes, a8.scales, T, s);
                fuse_gdn_a8 = true;
            }
        }
        if (!fuse_gdn_a8) {
            k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows,
                            w.norm.data, ws.normed, T, s, fuse_gdn_h64);
        }
        auto ep        = k::linear_store_bf16(out_bf16);
        ep.pre_h64     = fuse_gdn_h64;
        ep.prequant_a8 = fuse_gdn_a8;
        dense(ws.normed, T, w.out, ep, s);
    };

    auto run_qsa_two_half = [&](const QsaWeights& w0, const QsaWeights& w1, int32_t cache,
                                __nv_bfloat16* out0, __nv_bfloat16* out1) {
        const QsaLayerState& qs0 = cp.st_self->qsa(cache);
        const QsaLayerState& qs1 = cp.st_peer->qsa(cache);
        const bool fuse_h64 =
            w0.o.is_int8 && w0.o.is_h64 && !ctx_.dense_bf16 &&
            !k::linear_fp8_will_use_int8_a8(w0.o.n, w0.o.k, T, ctx_.fp8_path);
        const int32_t max_blocks = std::max<int32_t>(1, (io.last_position + 1) / 4);
        const cudaStream_t pf_aux = (T > 64 && !ctx_.dense_bf16) ? fork_aux_stream(s) : nullptr;
        if (pf_aux) {
            dense(ws.mix, T, w0.idx_qk, k::linear_store_bf16(ws.idx), pf_aux);
            k::indexer_prepare(ws.idx, io.positions, T, w0.idx_q_norm.data, w0.idx_k_norm.data,
                               qs0.ring, qs0.block_keys, ws.q_idx, pf_aux, nullptr, 0,
                               io.rope_delta_dev, qs0.idx_keys, nullptr);
            k::indexer_score_topk(ws.q_idx, qs0.block_keys, io.positions, T, max_blocks,
                                  ws.score_ws, ws.score_ws_bytes, ws.selected, ws.counts, pf_aux,
                                  qs0.idx_keys);
        }
        // Half 0 (own weights, own KV)
        dense(ws.mix, T, w0.qkv, k::linear_store_bf16(ws.qkv), s);
        if (!pf_aux) {
            dense(ws.mix, T, w0.idx_qk, k::linear_store_bf16(ws.idx), s);
        }
        k::qsa_qk_norm_rope_kv_append(qs0.kv, ws.qkv, w0.q_norm.data, w0.k_norm.data, io.positions,
                                      T, ws.q, ws.k, s, nullptr, 0, io.rope_delta_dev, nullptr);
        cudaEvent_t sparse_ready = nullptr;
        if (pf_aux) {
            check(cudaEventRecord(aux_join_, pf_aux), "cp2 qsa sparse ready");
            sparse_ready = aux_join_;
        } else {
            k::indexer_prepare(ws.idx, io.positions, T, w0.idx_q_norm.data, w0.idx_k_norm.data,
                               qs0.ring, qs0.block_keys, ws.q_idx, s, nullptr, 0,
                               io.rope_delta_dev, qs0.idx_keys, nullptr);
            k::indexer_score_topk(ws.q_idx, qs0.block_keys, io.positions, T, max_blocks,
                                  ws.score_ws, ws.score_ws_bytes, ws.selected, ws.counts, s,
                                  qs0.idx_keys);
        }
        k::qsa_attention(qs0.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T, ws.attn_ws,
                         ws.attn_ws_bytes, ws.attn, s, cp.p0, fuse_h64, nullptr, nullptr,
                         sparse_ready);
        {
            auto ep = k::linear_store_bf16(out0);
            ep.pre_h64 = fuse_h64;
            dense(ws.attn, T, w0.o, ep, s);
        }
        // Half 1 (peer weights, peer KV, reusing ws.selected & ws.counts!)
        dense(ws.mix, T, w1.qkv, k::linear_store_bf16(ws.qkv), s);
        k::qsa_qk_norm_rope_kv_append(qs1.kv, ws.qkv, w1.q_norm.data, w1.k_norm.data, io.positions,
                                      T, ws.q, ws.k, s, nullptr, 0, io.rope_delta_dev, nullptr);
        k::qsa_attention(qs1.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T, ws.attn_ws,
                         ws.attn_ws_bytes, ws.attn, s, cp.p0, fuse_h64, nullptr, nullptr, nullptr);
        {
            auto ep = k::linear_store_bf16(out1);
            ep.pre_h64 = fuse_h64;
            dense(ws.attn, T, w1.o, ep, s);
        }
    };

    auto build_push_desc = [&](int32_t l, bool is_qsa) {
        k::CpLayerPushDesc desc{};
        if (!is_qsa) {
            const int32_t gi = dims::gdn_index(l);
            const std::size_t rec_b  = k::gdn_dims::kRecurrentLayerElems * sizeof(k::GdnStateScalar);
            const std::size_t conv_b = k::gdn_dims::kConvLayerElems * sizeof(__nv_bfloat16);
            desc.add(cp.st_peer->gdn_recurrent(gi, 0), cp.peer_active->gdn_recurrent(gi, 0), rec_b);
            desc.add(cp.st_peer->gdn_conv(gi, 0), cp.peer_active->gdn_conv(gi, 0), conv_b);
            if (!is_last_chunk) {
                desc.add(cp.st_self->gdn_recurrent(gi, 0), cp.peer_cp->gdn_recurrent(gi, 0), rec_b);
                desc.add(cp.st_self->gdn_conv(gi, 0), cp.peer_cp->gdn_conv(gi, 0), conv_b);
            }
            if (l == dims::kPleLayer) {
                const std::size_t ple_b = std::size_t(dims::kPleConvState) * dims::kStreamHidden * sizeof(__nv_bfloat16);
                desc.add(cp.st_self->ple_conv_state(), cp.peer_active->ple_conv_state(), ple_b);
            }
        } else {
            const int32_t qi = cp.st_self->qsa_cache_index(l, 0);
            const QsaLayerState& s0 = cp.st_self->qsa(qi);
            const QsaLayerState& s1 = cp.st_peer->qsa(qi);
            const QsaLayerState& pa = cp.peer_active->qsa(qi);
            const QsaLayerState& pc = cp.peer_cp->qsa(qi);
            const auto planes = k::qsa_kv_planes(s0.kv.format, s0.kv.capacity_tokens);
            const int32_t page0  = cp.p0 / k::kQsaKvPageTokens;
            const int32_t npages = (T + k::kQsaKvPageTokens - 1) / k::kQsaKvPageTokens;
            auto add_kv_pair = [&](const k::QsaKvCache& src_kv, const k::QsaKvCache& dst_kv) {
                const void* sp[4] = {src_kv.k, src_kv.k_scale, src_kv.v, src_kv.v_scale};
                void* dp[4]       = {dst_kv.k, dst_kv.k_scale, dst_kv.v, dst_kv.v_scale};
                if (src_kv.format == k::QsaKvFormat::BF16) {
                    sp[1] = src_kv.v; dp[1] = dst_kv.v;
                    sp[2] = nullptr;  dp[2] = nullptr;
                    sp[3] = nullptr;  dp[3] = nullptr;
                }
                const std::size_t cap = static_cast<std::size_t>(src_kv.capacity_tokens);
                for (int pi = 0; pi < 4; ++pi) {
                    if (planes[pi].bytes == 0 || sp[pi] == nullptr || dp[pi] == nullptr) continue;
                    const std::size_t bpt = planes[pi].bytes / cap;
                    const std::size_t off = std::size_t(page0) * k::kQsaKvPageTokens * bpt;
                    const std::size_t len = std::min(planes[pi].bytes - off,
                                                     std::size_t(npages) * k::kQsaKvPageTokens * bpt);
                    desc.add(static_cast<const std::uint8_t*>(sp[pi]) + off,
                             static_cast<std::uint8_t*>(dp[pi]) + off, len);
                }
            };
            add_kv_pair(s1.kv, pa.kv);
            if (!is_last_chunk) add_kv_pair(s0.kv, pc.kv);
            desc.add(s0.ring, pa.ring, 16 * 128 * sizeof(__nv_bfloat16));
            const std::size_t kb = k::indexer_key_bytes(s0.idx_keys);
            const int32_t b0 = cp.p0 / 4;
            const int32_t b1 = (cp.p0 + T) / 4;
            if (b1 > b0) {
                desc.add(reinterpret_cast<const std::uint8_t*>(s0.block_keys) + std::size_t(b0) * kb,
                         reinterpret_cast<std::uint8_t*>(pa.block_keys) + std::size_t(b0) * kb,
                         std::size_t(b1 - b0) * kb);
            }
        }
        return desc;
    };

    bool have_attn_norm = (cp.layer_begin > 0) && (T > k::kGrNormDownMaxTokens) &&
                          (cp.layer_begin != dims::kPleLayer);
    for (int32_t l = cp.layer_begin; l < cp.layer_end; ++l) {
        const LayerWeights& L = ctx_.weights->layer(l);
        const LayerWeights& P = ctx_.weights->peer_layer(l);

        if (cp.chunk_idx > 0) {
            k::tp2_cp_wait_layer(*ctx_.tp2, l, cp.cp_epoch + uint32_t(cp.chunk_idx), s);
        }
        if (l == dims::kPleLayer) ple(io, s);
        gr_read(L.attn_gr, ws.X, T, s, have_attn_norm, false);
        if (is_last_chunk && ctx_.dflash && ctx_.dflash->loaded()) {
            const int32_t tap_slot = ctx_.dflash->tap_slot_for_layer(l);
            if (tap_slot >= 0) {
                const int32_t row_off = std::max<int32_t>(0, T - ws.dflash_max_ctx_rows);
                k::dflash_capture_tap(ws.mix, T, row_off, tap_slot, ws.dflash_feat, s);
            }
        }
        __nv_bfloat16* p0_buf = ctx_.tp2->partial_buf(0);
        __nv_bfloat16* p1_buf = ctx_.tp2->partial_buf(1);
        if (L.qsa) {
            run_qsa_two_half(L.attn, P.attn, cp.st_self->qsa_cache_index(l, 0), p0_buf, p1_buf);
        } else {
            const int32_t gi = dims::gdn_index(l);
            run_gdn_half(L.gdn, *cp.st_self, gi, p0_buf);
            run_gdn_half(P.gdn, *cp.st_peer, gi, p1_buf);
        }
        // Push updated layer-l state to peer directly on stream s right before MoE (~40 us/layer,
        // guarantees peer unblocks immediately without cp_stream starvation behind MoE!).
        const auto push_desc = build_push_desc(l, L.qsa);
        k::tp2_cp_push_layer(*ctx_.tp2, l, cp.cp_epoch + uint32_t(cp.chunk_idx + 1),
                             push_desc, s);

        // Fused local sum(p0 + p1) -> GR write X + mlp_gr RMSNorm + inject + INT8 A8 prequant in ONE pass over X!
        {
            std::uint8_t* a8_c = nullptr;
            float* a8_s        = nullptr;
            xn_a8_prequant_    = false;
            if (!ctx_.dense_bf16 && L.mlp_gr.down.is_int8 && L.mlp_gr.down.is_h64 &&
                k::linear_fp8_will_use_int8_a8(L.mlp_gr.down.n, L.mlp_gr.down.k, T, ctx_.fp8_path)) {
                void* ws_ptr = nullptr; std::size_t ws_bytes = 0;
                slice_linear_ws(ws, ctx_, T, s, ws_ptr, ws_bytes);
                if (ws_ptr && ws_bytes >= k::detail::fp8_a8_workspace_bytes(T, dims::kStreamHidden)) {
                    auto a8 = k::detail::fp8_a8_workspace(ws_ptr, ws_bytes, T, dims::kStreamHidden);
                    a8_c = a8.codes; a8_s = a8.scales; xn_a8_prequant_ = true;
                }
            }
            k::tp2_cp_local_add_gr_write_norm(p0_buf, p1_buf, T, ws.inj, ws.X,
                                              L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data,
                                              ws.Xn, ws.inj, s, a8_c, a8_s);
        }
        // MLP GR + Two-Half MoE (route + quant ONCE, local Half 0 -> y_accum, peer Half 1 -> X + next_attn_gr)
        gr_read(L.mlp_gr, ws.X, T, s, /*skip_norm=*/true, false);
        const bool split_router256 = (L.moe.router.n == dims::kRouterStride) && (T > 64);
        const int32_t router_ld = split_router256 ? dims::kExperts : dims::kRouterStride;
        const float* shared_gate_p = split_router256
                                         ? (ws.router + std::size_t(T) * dims::kExperts)
                                         : (ws.router + dims::kExperts);
        const int32_t shared_gate_ld = split_router256 ? 1 : dims::kRouterStride;
        if (split_router256) {
            Bf16Weight r256{L.moe.router.data, dims::kExperts, L.moe.router.k};
            dense(ws.mix, T, r256, k::linear_store_f32(ws.router), s);
        } else {
            dense(ws.mix, T, L.moe.router, k::linear_store_f32(ws.router), s);
        }

        // MoE Half 0 (own shared + own experts)
        const bool overlap_shared = (aux_fork_ != nullptr && ctx_.aux_stream != nullptr &&
                                     ctx_.aux_stream != s && T > 64);
        {
            const cudaStream_t sh_s = overlap_shared ? fork_aux_stream(s) : s;
            if (split_router256) {
                step_shared_gate_dot_k2048(
                    ws.mix, L.moe.router.data + std::size_t(dims::kExperts) * dims::kHidden, T,
                    const_cast<float*>(shared_gate_p), sh_s);
            }
            dense(ws.mix, T, L.moe.shared_gate_up, k::linear_swiglu(ws.shared_h), sh_s);
            dense(ws.shared_h, T, L.moe.shared_down,
                  k::linear_shared_scale(ws.y_shared, shared_gate_p, shared_gate_ld), sh_s);
            k::moe_prefill_experts(ws.mix, ws.router, router_ld, T, L.experts, ws.moe_prefill, s);
            if (overlap_shared && sh_s != s) {
                check(cudaEventRecord(aux_join_, sh_s), "cp2 h0 shared ready");
                check(cudaStreamWaitEvent(s, aux_join_, 0), "cp2 h0 wait shared");
            }
            k::moe_prefill_combine(T, ws.y_shared, nullptr, ws.y_accum, ws.moe_prefill, s);
        }
        // MoE Half 1 (peer shared + staged peer experts -> ws.X + fused next_attn_gr)
        const bool fuse_next =
            (T > k::kGrNormDownMaxTokens) && (l + 1 < dims::kLayers) && (l + 1 != dims::kPleLayer);
        k::MoeNextGrNorm next{};
        const k::MoeNextGrNorm* next_ptr = nullptr;
        bool next_prequant = false;
        if (fuse_next) {
            const GrWeights& ng = ctx_.weights->layer(l + 1).attn_gr;
            next.hc_norm = ng.hc_norm.data;
            next.inject  = ng.inject.data;
            next.Xn      = ws.Xn;
            next.inj_out = ws.inj;
            if (!ctx_.dense_bf16 && ng.down.is_int8 && ng.down.is_h64 &&
                k::linear_fp8_will_use_int8_a8(ng.down.n, ng.down.k, T, ctx_.fp8_path)) {
                void* ws_ptr = nullptr; std::size_t ws_bytes = 0;
                slice_linear_ws(ws, ctx_, T, s, ws_ptr, ws_bytes);
                if (ws_ptr && ws_bytes >= k::detail::fp8_a8_workspace_bytes(T, dims::kStreamHidden)) {
                    auto a8 = k::detail::fp8_a8_workspace(ws_ptr, ws_bytes, T, dims::kStreamHidden);
                    next.a8_codes  = a8.codes;
                    next.a8_scales = a8.scales;
                    next_prequant  = true;
                }
            }
            next_ptr     = &next;
        }
        {
            const cudaStream_t sh_s = overlap_shared ? fork_aux_stream(s) : s;
            dense(ws.mix, T, P.moe.shared_gate_up, k::linear_swiglu(ws.shared_h), sh_s);
            dense(ws.shared_h, T, P.moe.shared_down,
                  k::linear_shared_scale(ws.y_shared, shared_gate_p, shared_gate_ld), sh_s);
            if (l < res_n) {
                k::moe_prefill_experts_gemm_only(ws.mix, T, ctx_.weights->peer_layer(l).experts,
                                                 ws.moe_prefill, s);
            } else {
                check(cudaStreamWaitEvent(s, cp.expert_ready[l & 1], 0), "cp2 wait peer expert");
                k::moe_prefill_experts_gemm_only(ws.mix, T,
                                                 ModelWeights::bind_expert_layer(cp.expert_ring[l & 1]),
                                                 ws.moe_prefill, s);
                if (l + 2 < dims::kLayers) {
                    check(cudaEventRecord(cp.expert_free[l & 1], s), "cp2 expert free");
                    check(cudaStreamWaitEvent(cp.copy_stream, cp.expert_free[l & 1], 0),
                          "cp2 copy wait free");
                    check(cudaMemcpyAsync(cp.expert_ring[l & 1], ctx_.weights->peer_expert_raw(l + 2),
                                          exp_bytes, cudaMemcpyDeviceToDevice, cp.copy_stream),
                          "cp2 stage peer expert");
                    check(cudaEventRecord(cp.expert_ready[l & 1], cp.copy_stream),
                          "cp2 stage expert ready");
                }
            }
            if (overlap_shared && sh_s != s) {
                check(cudaEventRecord(aux_join_, sh_s), "cp2 h1 shared ready");
                check(cudaStreamWaitEvent(s, aux_join_, 0), "cp2 h1 wait shared");
            }
            k::moe_prefill_combine(T, ws.y_shared, ws.inj, ws.X, ws.moe_prefill, s, next_ptr,
                                   nullptr, 0, 0, ws.y_accum);
        }
        have_attn_norm  = fuse_next;
        xn_a8_prequant_ = next_prequant;
    }

}

void Forward::mtp_layer_kv_prep(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T        = io.T;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, aux);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, aux);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), aux);
    }
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    if (aux) {
        join_aux(s);
    } else {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    }
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    const QsaWeights& w    = m.attn;
    const cudaStream_t aux2 = fork_aux(io, s);
    if (aux2) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), aux2);
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, aux2, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev, st.idx_keys);
    }
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    if (!aux2) dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, io.mrope_pos, io.mrope_ld, io.rope_delta_dev);
    if (aux2) {
        join_aux(s);
    } else {
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, s, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev, st.idx_keys);
    }
}

void Forward::mtp_layer_finish_single(float* x_inout, const StepIo& io, cudaStream_t s,
                                      bool join_aux_before_moe) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    const QsaWeights& w     = m.attn;
    const int32_t max_blocks = ctx_.state->max_blocks();
    k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, 1, max_blocks, ws.score_ws,
                          ws.score_ws_bytes, ws.selected, ws.counts, s, st.idx_keys);
    const bool fuse_mtp_h64 =
        w.o.is_int8 && w.o.is_h64 && !ctx_.dense_bf16 &&
        !k::linear_fp8_will_use_int8_a8(w.o.n, w.o.k, 1, ctx_.fp8_path);
    k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, 1, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s, -1, fuse_mtp_h64);
    auto ep_mtp = k::linear_gr_write(x_inout, ws.inj);
    ep_mtp.pre_h64 = fuse_mtp_h64;
    dense(ws.attn, 1, w.o, ep_mtp, s);
    gr_read(m.mlp_gr, x_inout, 1, s);
    if (join_aux_before_moe) join_aux(s);
    moe(m.moe, -1, x_inout, io, s);
}

void Forward::mtp_layer(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const MtpWeights& m = ctx_.weights->mtp();
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T        = io.T;
    const cudaStream_t aux = fork_aux(io, s);
    if (aux) {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, aux);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, aux);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), aux);
    }
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    if (aux) {
        join_aux(s);
    } else {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    }
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    qsa(m.attn, kMtpCache, -1, ws.X_mtp, io, s);
    gr_read(m.mlp_gr, ws.X_mtp, T, s);
    moe(m.moe, -1, ws.X_mtp, io, s);
}

void Forward::mtp_layer_prefill(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T = io.T;
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
    k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
    dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    // Prefill only needs MTP's KV cache and indexer state; attention/O/MLP/MoE outputs are unused.
    const QsaWeights& w = m.attn;
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s);
    k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                       st.block_keys, ws.q_idx, s, nullptr, 0, nullptr,
                       st.idx_keys);
}

void Forward::dflash_context_materialize(int32_t T, const int32_t* pos0_dev,
                                         const int32_t* valid_count_dev, int32_t pos0_host,
                                         cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_context_materialize: DFlash2 is not loaded");
    }
    Workspace& ws            = *ctx_.ws;
    ModelState& st           = *ctx_.state;
    const DFlashWeights& df  = *ctx_.dflash;
    const DFlashConfig& cfg  = df.config();
    const int32_t T_mat      = std::min(T, ws.dflash_max_ctx_rows);
    const int32_t pos_start  = pos0_host + (T - T_mat);
    if (T_mat <= 0) return;

    dense(ws.dflash_feat, T_mat, df.fc(), k::linear_store_bf16(ws.dflash_ctx), s);
    k::dflash_rmsnorm_bf16(ws.dflash_ctx, df.hidden_norm(), T_mat, cfg.rms_norm_eps, ws.dflash_ctx,
                           s);
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_ctx, T_mat, L.kv_proj, k::linear_store_bf16(ws.dflash_ctx_kv), s);
        k::dflash_context_kv_write(ws.dflash_ctx_kv, L.k_norm, pos0_dev, valid_count_dev, T_mat,
                                   pos_start, k::kDflashRingCapacity, cfg.rms_norm_eps,
                                   st.dflash_k_ring(l), st.dflash_v_ring(l), s);
    }
}

void Forward::dflash_context_proj(int32_t T, cudaStream_t s, bool batched) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_context_proj: DFlash2 is not loaded");
    }
    Workspace& ws           = *ctx_.ws;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    const int32_t T_mat     = std::min(T, ws.dflash_max_ctx_rows);
    if (T_mat <= 0) return;
    if (std::int64_t(k::kDflashLayers) * T_mat > ws.dflash_ctx_kv_rows) {
        throw std::logic_error("dflash_context_proj: " + std::to_string(T_mat) +
                               " rows exceed the drafter K/V workspace");
    }

    const BatchedDenseScope batched_scope(batched_dense_, batched);
    dense(ws.dflash_feat, T_mat, df.fc(), k::linear_store_bf16(ws.dflash_ctx), s);
    k::dflash_rmsnorm_bf16(ws.dflash_ctx, df.hidden_norm(), T_mat, cfg.rms_norm_eps, ws.dflash_ctx,
                           s);
    const std::size_t layer_stride = std::size_t(T_mat) * (2 * k::kDflashKvDim);
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_ctx, T_mat, L.kv_proj,
              k::linear_store_bf16(ws.dflash_ctx_kv + std::size_t(l) * layer_stride), s);
    }
}

void Forward::dflash_context_kv_write_all(int32_t T, const int32_t* pos0_dev,
                                          const int32_t* valid_count_dev, int32_t pos0_host,
                                          cudaStream_t s, const int8_t* win_nodes) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_context_kv_write_all: DFlash2 is not loaded");
    }
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    const int32_t T_mat     = std::min(T, ws.dflash_max_ctx_rows);
    const int32_t pos_start = pos0_host + (T - T_mat);
    if (T_mat <= 0) return;

    k::DFlashKvWriteAllTargets targets{};
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        targets.k_norm_w[l] = df.layer(l).k_norm;
        targets.k_ring[l]   = st.dflash_k_ring(l);
        targets.v_ring[l]   = st.dflash_v_ring(l);
    }
    k::dflash_context_kv_write_all(ws.dflash_ctx_kv, targets, pos0_dev, valid_count_dev, T_mat,
                                   pos_start, k::kDflashRingCapacity, cfg.rms_norm_eps, s,
                                   win_nodes);
}

void Forward::qsa_tree_commit(const int32_t* pos0_dev, const int32_t* n_commit_dev,
                              const int8_t* win_nodes, const int32_t* rope_delta_dev,
                              cudaStream_t s) {
    Workspace& ws  = *ctx_.ws;
    ModelState& st = *ctx_.state;
    k::QsaTreeCommitDesc desc{};
    k::QsaKvFormat fmt = k::QsaKvFormat::K8V8;
    k::IdxKeys ikeys   = k::IdxKeys::BF16;
    for (int32_t l = 0; l < dims::kLayers; ++l) {
        if (!dims::is_qsa_layer(l)) continue;
        const int32_t cache     = st.qsa_cache_index(l, 0);
        const QsaLayerState& qs = st.qsa(cache);
        if (desc.num_layers == 0) {
            fmt   = qs.kv.format;
            ikeys = qs.idx_keys;
        }
        desc.k[cache]          = qs.kv.k;
        desc.v[cache]          = qs.kv.v;
        desc.k_scale[cache]    = qs.kv.k_scale;
        desc.v_scale[cache]    = qs.kv.v_scale;
        desc.ring[cache]       = qs.ring;
        desc.block_keys[cache] = qs.block_keys;
        desc.k_norm[cache]     = ctx_.weights->layer(l).attn.idx_k_norm.data;
        desc.num_layers        = std::max(desc.num_layers, cache + 1);
    }
    k::qsa_tree_commit(desc, fmt, ikeys, ws.qsa_tree_idx_k, dims::kMaxStepTokens, pos0_dev,
                       n_commit_dev, win_nodes, rope_delta_dev, s);
}

void Forward::dflash_context_kv_write_all_batched(const BatchStepIo& batch,
                                                  const int32_t* n_commit,
                                                  int32_t n_commit_stride, cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_context_kv_write_all_batched: DFlash2 is not loaded");
    }
    Workspace& ws                 = *ctx_.ws;
    const DFlashWeights& df       = *ctx_.dflash;
    const k::DflashSlotView* view = batch.views->dflash();
    const int32_t rows            = batch.B * batch.W;
    if (view == nullptr || rows > ws.dflash_max_ctx_rows) {
        throw std::logic_error("dflash_context_kv_write_all_batched: no ring views or too many rows");
    }
    k::DFlashKvNorms norms{};
    for (int32_t l = 0; l < k::kDflashLayers; ++l) norms.k_norm_w[l] = df.layer(l).k_norm;
    k::dflash_context_kv_write_all_batched(ws.dflash_ctx_kv, norms, view, batch.seqs, batch.B,
                                           batch.W, n_commit, n_commit_stride,
                                           k::kDflashRingCapacity, df.config().rms_norm_eps, s);
}

void Forward::dflash_draft_block(const int32_t* anchor_dev, const int32_t* pos0_dev,
                                 const int32_t* add_count_dev, const uint32_t* seq_dev,
                                 const k::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                                 k::DraftDistribution* dists_out, bool use_draft_head,
                                 cudaStream_t s, bool tp2_sharded) {
    dflash_draft_block_impl(anchor_dev, pos0_dev, add_count_dev, seq_dev, sampling_cfg, drafts_out,
                            dists_out, use_draft_head, nullptr, 0, ctx_.ws->dflash_supp_ids,
                            ctx_.ws->dflash_supp_count, s, tp2_sharded);
}

void Forward::dflash_draft_block_chained(const int32_t* anchor_dev, const int32_t* prefix_drafts_dev,
                                         const uint32_t* seq_dev,
                                         const k::SamplingConfig* sampling_cfg,
                                         int32_t* drafts_out, k::DraftDistribution* dists_out,
                                         bool use_draft_head, cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_draft_block_chained: DFlash2 is not loaded");
    }
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    constexpr int32_t B     = 16;  // [anchor, d1..d7, M*7, pad_M]
    constexpr int32_t S     = k::kDflashDraftSlots;  // 7 new drafts d8..d14

    k::dflash_embed_prefix_block(ctx_.weights->embedding().device, anchor_dev, prefix_drafts_dev,
                                 /*prefix_len=*/8, cfg.mask_token_id, df.layer(0).input_layernorm,
                                 B, cfg.rms_norm_eps, ws.dflash_x, ws.dflash_n, s);

    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_n, B, L.attention_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.attention_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, B, L.qkv_proj, k::linear_store_bf16(ws.dflash_qkv), s);
        k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                               cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v, s);
        k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v, st.dflash_k_ring(l),
                                st.dflash_v_ring(l), ws.dflash_frontier, B, cfg.sliding_window,
                                k::kDflashRingCapacity, cfg.is_causal, ws.dflash_attn_out,
                                ws.dflash_attn_ws, s);
        if (!ctx_.dense_bf16 && L.o_nvfp4.codes != nullptr) {
            k::dflash_linear_nvfp4_b8_batched(ws.dflash_attn_out, L.o_nvfp4.codes, L.o_nvfp4.scales,
                                              L.o_nvfp4.row_scale2, L.o_nvfp4.n, /*nb=*/2,
                                              ws.dflash_sub_out, s);
        } else {
            dense(ws.dflash_attn_out, B, L.o_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        }
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.attention_conv.base_kernel, ws.dflash_x,
                                          L.post_attention_layernorm, B, 0, cfg.rms_norm_eps,
                                          ws.dflash_n, s, B);

        dense(ws.dflash_n, B, L.mlp_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        if (!ctx_.dense_bf16 && L.gate_up_nvfp4.codes != nullptr && L.down_nvfp4.codes != nullptr) {
            k::dflash_mlp_nvfp4_batched(ws.dflash_conv_in, L.gate_up_nvfp4.codes,
                                        L.gate_up_nvfp4.scales, L.gate_up_nvfp4.row_scale2,
                                        L.down_nvfp4.codes, L.down_nvfp4.scales,
                                        L.down_nvfp4.row_scale2, /*nb=*/2, ws.dflash_mlp_h,
                                        ws.dflash_sub_out, s);
        } else {
            dense(ws.dflash_conv_in, B, L.gate_up_proj, k::linear_swiglu(ws.dflash_mlp_h), s);
            dense(ws.dflash_mlp_h, B, L.down_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        }
        const bool last_layer          = (l + 1 == k::kDflashLayers);
        const __nv_bfloat16* next_norm = last_layer ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.mlp_conv.base_kernel, ws.dflash_x, next_norm, B,
                                          last_layer ? 8 : 0, cfg.rms_norm_eps, ws.dflash_n, s,
                                          last_layer ? 15 : B);
    }

    const bool use_short = use_draft_head && ctx_.weights->draft_head().codes != nullptr;
    const int32_t vocab  = use_short ? ctx_.weights->draft_head().n : dims::kVocab;
    const int32_t* idmap = use_short ? ctx_.weights->draft_vocab() : nullptr;
    const int32_t* supp_ids   = ws.dflash_supp_ids;
    const int32_t* supp_count = ws.dflash_supp_count;

    StepIo fake_io;
    fake_io.pass           = Pass::Decode;
    const cudaStream_t aux = fork_aux(fake_io, s);
    auto launch_supp       = [&](cudaStream_t st_s) {
        if (ctx_.dense_bf16 && ctx_.weights->lm_head_full().bf16) {
            k::dflash_score_supplement_bf16(ws.dflash_n, S, ctx_.weights->lm_head_full().bf16,
                                            supp_ids, supp_count, ws.dflash_supp_logits, st_s);
        } else {
            k::dflash_score_supplement_fp8(ws.dflash_n, S, ctx_.weights->lm_head_full().codes,
                                           ctx_.weights->lm_head_full().scales, supp_ids,
                                           supp_count, ws.dflash_supp_logits, st_s);
        }
    };
    if (aux) {
        if (use_short) launch_supp(aux);
        dense(ws.dflash_n, S, df.selector().hidden_projection, k::linear_store_f32(ws.dflash_g), aux);
    }
    if (use_short) {
        draft_head(ws.dflash_n, S, ws.logits, s);
        if (!aux) {
            dense(ws.dflash_n, S, df.selector().hidden_projection, k::linear_store_f32(ws.dflash_g), s);
            launch_supp(s);
            k::dflash_topk16(ws.logits, S, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                             ws.dflash_topk_ids, s, ws.dflash_supp_logits, supp_ids, supp_count);
        } else {
            k::dflash_topk16_stage1(ws.logits, S, vocab, ws.dflash_topk_ws, s);
            join_aux(s);
            k::dflash_topk16_stage2(ws.dflash_topk_ws, S, idmap, ws.dflash_topk_vals,
                                    ws.dflash_topk_ids, s, ws.dflash_supp_logits, supp_ids, supp_count);
        }
    } else {
        lm_head(ws.dflash_n, S, ws.logits, s);
        k::dflash_topk16(ws.logits, S, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                         ws.dflash_topk_ids, s);
        if (aux) {
            join_aux(s);
        } else {
            dense(ws.dflash_n, S, df.selector().hidden_projection, k::linear_store_f32(ws.dflash_g), s);
        }
    }
    k::dflash_select_candidates(ws.dflash_topk_vals, ws.dflash_topk_ids, ws.dflash_g,
                                df.selector().predecessor_codebook, df.selector().successor_codebook,
                                /*anchor_dev=*/prefix_drafts_dev + (S - 1), ws.dflash_frontier,
                                seq_dev, sampling_cfg, S, drafts_out, dists_out, s,
                                /*slot_base=*/S, /*config_per_step=*/true);
}

void Forward::dflash_draft_block_entry(const BatchStepIo& batch, int32_t entry,
                                       const int32_t* supp_ids, const int32_t* supp_count,
                                       const int32_t* anchor_dev, const int32_t* pos0_dev,
                                       const int32_t* add_count_dev, const uint32_t* seq_dev,
                                       const k::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                                       k::DraftDistribution* dists_out, bool use_draft_head,
                                       cudaStream_t s) {
    if (batch.views == nullptr || batch.views->dflash() == nullptr || batch.seqs == nullptr ||
        entry < 0 || entry >= batch.B) {
        throw std::invalid_argument("dflash_draft_block_entry: no ring views or bad entry");
    }
    dflash_draft_block_impl(anchor_dev, pos0_dev, add_count_dev, seq_dev, sampling_cfg, drafts_out,
                            dists_out, use_draft_head, &batch, entry, supp_ids, supp_count, s);
}

bool Forward::dflash_tp2_shard_active() const noexcept {
    if (!tp2_shard_dflash_enabled()) return false;
    if (ctx_.tp2 == nullptr || ctx_.dense_bf16) return false;
    if (ctx_.dflash == nullptr || !ctx_.dflash->loaded()) return false;
    const int32_t bs = ctx_.dflash->config().block_size;
    if (bs != 8 && bs != 16) return false;
    if (ctx_.tp2_dflash_topk_ws_r0 == nullptr) return false;
    if (ctx_.dflash->layer(0).gate_up_nvfp4.codes == nullptr ||
        ctx_.dflash->layer(0).down_nvfp4.codes == nullptr) {
        return false;
    }
    return true;
}

void Forward::dflash_draft_block_r1(const int32_t* anchor_dev, const int32_t* pos0_dev,
                                    const int32_t* add_count_dev, bool use_draft_head,
                                    cudaStream_t s) {
    if (!dflash_tp2_shard_active()) return;
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    const int32_t B         = cfg.block_size;
    const int32_t S         = B - 1;

    k::dflash_embed_block(ctx_.weights->embedding().device, anchor_dev, cfg.mask_token_id,
                          df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                          ws.dflash_n, pos0_dev, add_count_dev, ws.dflash_frontier, s);

    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_n, B, L.attention_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.attention_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, B, L.qkv_proj, k::linear_store_bf16(ws.dflash_qkv), s);
        k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                               cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v, s);
        k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v, st.dflash_k_ring(l),
                                st.dflash_v_ring(l), ws.dflash_frontier, B, cfg.sliding_window,
                                k::kDflashRingCapacity, cfg.is_causal, ws.dflash_attn_out,
                                ws.dflash_attn_ws, s);
        if (L.o_nvfp4.codes != nullptr) {
            if (B == 8) {
                k::dflash_linear_nvfp4_b8(ws.dflash_attn_out, L.o_nvfp4.codes, L.o_nvfp4.scales,
                                          L.o_nvfp4.row_scale2, L.o_nvfp4.n, ws.dflash_sub_out, s);
            } else if (B == 16) {
                k::dflash_linear_nvfp4_b16(ws.dflash_attn_out, L.o_nvfp4.codes, L.o_nvfp4.scales,
                                           L.o_nvfp4.row_scale2, L.o_nvfp4.n, ws.dflash_sub_out, s);
            } else {
                k::dflash_linear_nvfp4_b8_batched(ws.dflash_attn_out, L.o_nvfp4.codes,
                                                  L.o_nvfp4.scales, L.o_nvfp4.row_scale2,
                                                  L.o_nvfp4.n, B / 8, ws.dflash_sub_out, s);
            }
        } else {
            dense(ws.dflash_attn_out, B, L.o_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        }
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.attention_conv.base_kernel, ws.dflash_x,
                                          L.post_attention_layernorm, B, 0, cfg.rms_norm_eps,
                                          ws.dflash_n, s);

        dense(ws.dflash_n, B, L.mlp_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        const int ar_idx = 82 + l;
        if (B == 8) {
            k::dflash_mlp_nvfp4_tp2(ws.dflash_conv_in, L.gate_up_nvfp4.codes,
                                    L.gate_up_nvfp4.scales, L.gate_up_nvfp4.row_scale2,
                                    L.down_nvfp4.codes, L.down_nvfp4.scales,
                                    L.down_nvfp4.row_scale2, ctx_.tp2->rank, ws.dflash_mlp_h,
                                    ctx_.tp2->partial_buf(ar_idx), s);
        } else {
            k::dflash_mlp_nvfp4_b16_tp2(ws.dflash_conv_in, L.gate_up_nvfp4.codes,
                                        L.gate_up_nvfp4.scales, L.gate_up_nvfp4.row_scale2,
                                        L.down_nvfp4.codes, L.down_nvfp4.scales,
                                        L.down_nvfp4.row_scale2, ctx_.tp2->rank, ws.dflash_mlp_h,
                                        ctx_.tp2->partial_buf(ar_idx), s);
        }
        k::tp2_allreduce_bf16_ll16(*ctx_.tp2, ar_idx, B, ws.dflash_sub_out, s);
        const bool last_layer          = (l + 1 == k::kDflashLayers);
        const __nv_bfloat16* next_norm = last_layer ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.mlp_conv.base_kernel, ws.dflash_x, next_norm, B,
                                          last_layer ? 1 : 0, cfg.rms_norm_eps, ws.dflash_n, s);
    }

    const bool use_short = use_draft_head && ctx_.weights->draft_head().codes != nullptr;
    const Fp8Weight& dh  = ctx_.weights->draft_head();
    if (use_short && (dh.n % 2 == 0) && ctx_.tp2_dflash_topk_ws_r0 != nullptr) {
        const int32_t n0 = dh.n / 2;
        const int32_t n1 = dh.n - n0;
        Fp8Weight half1  = dh;
        half1.codes      = dh.codes + static_cast<std::size_t>(n0) * static_cast<std::size_t>(dh.k);
        half1.scales     = dh.scales + n0;
        half1.n          = n1;
        dense(ws.dflash_n, S, half1, k::linear_store_f32(ws.logits), s);
        k::dflash_topk16_stage1_sharded(ws.logits, S, n1, n0, k::kDflashTopkTiles / 2,
                                        k::kDflashTopkTiles / 2, ctx_.tp2_dflash_topk_ws_r0, s);
        k::tp2_barrier(*ctx_.tp2, /*flag_idx=*/87, s);
    }
}

void Forward::dflash_draft_block_impl(const int32_t* anchor_dev, const int32_t* pos0_dev,
                                      const int32_t* add_count_dev, const uint32_t* seq_dev,
                                      const k::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                                      k::DraftDistribution* dists_out, bool use_draft_head,
                                      const BatchStepIo* batch, int32_t entry,
                                      const int32_t* supp_ids, const int32_t* supp_count,
                                      cudaStream_t s, bool tp2_sharded) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_draft_block: DFlash2 is not loaded");
    }
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    const int32_t B         = cfg.block_size;
    // The per-entry batch fallback shares the fixed-width staging layout with
    // the DP2 producer. A 16-token drafter may emit all 15 only for solo steps.
    const int32_t S = batch ? std::min(B - 1, batch_draft_slots(batch->B, batch->W)) : B - 1;

    k::dflash_embed_block(ctx_.weights->embedding().device, anchor_dev, cfg.mask_token_id,
                          df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                          ws.dflash_n, pos0_dev, add_count_dev, ws.dflash_frontier, s);

    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_n, B, L.attention_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.attention_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, B, L.qkv_proj, k::linear_store_bf16(ws.dflash_qkv), s);
        k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                               cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v, s);
        if (batch != nullptr) {
            k::dflash_swa_attention_view(ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                         batch->views->dflash(), batch->seqs, entry, l,
                                         ws.dflash_frontier, B, cfg.sliding_window,
                                         k::kDflashRingCapacity, cfg.is_causal,
                                         ws.dflash_attn_out, ws.dflash_attn_ws, s);
        } else {
            k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v, st.dflash_k_ring(l),
                                    st.dflash_v_ring(l), ws.dflash_frontier, B,
                                    cfg.sliding_window, k::kDflashRingCapacity, cfg.is_causal,
                                    ws.dflash_attn_out, ws.dflash_attn_ws, s);
        }
        if (!ctx_.dense_bf16 && L.o_nvfp4.codes != nullptr) {
            if (B == 8) {
                k::dflash_linear_nvfp4_b8(ws.dflash_attn_out, L.o_nvfp4.codes, L.o_nvfp4.scales,
                                          L.o_nvfp4.row_scale2, L.o_nvfp4.n, ws.dflash_sub_out, s);
            } else if (B == 16) {
                k::dflash_linear_nvfp4_b16(ws.dflash_attn_out, L.o_nvfp4.codes, L.o_nvfp4.scales,
                                           L.o_nvfp4.row_scale2, L.o_nvfp4.n, ws.dflash_sub_out, s);
            } else {
                k::dflash_linear_nvfp4_b8_batched(ws.dflash_attn_out, L.o_nvfp4.codes,
                                                  L.o_nvfp4.scales, L.o_nvfp4.row_scale2,
                                                  L.o_nvfp4.n, B / 8, ws.dflash_sub_out, s);
            }
        } else {
            dense(ws.dflash_attn_out, B, L.o_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        }
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.attention_conv.base_kernel, ws.dflash_x,
                                          L.post_attention_layernorm, B, 0, cfg.rms_norm_eps,
                                          ws.dflash_n, s);

        dense(ws.dflash_n, B, L.mlp_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        const bool tp2_df = tp2_sharded && (batch == nullptr) && dflash_tp2_shard_active();
        if (!ctx_.dense_bf16 && L.gate_up_nvfp4.codes != nullptr && L.down_nvfp4.codes != nullptr) {
            if ((B == 8 || B == 16) && tp2_df) {
                const int ar_idx = 82 + l;
                if (B == 8) {
                    k::dflash_mlp_nvfp4_tp2(ws.dflash_conv_in, L.gate_up_nvfp4.codes,
                                            L.gate_up_nvfp4.scales, L.gate_up_nvfp4.row_scale2,
                                            L.down_nvfp4.codes, L.down_nvfp4.scales,
                                            L.down_nvfp4.row_scale2, ctx_.tp2->rank, ws.dflash_mlp_h,
                                            ctx_.tp2->partial_buf(ar_idx), s);
                } else {
                    k::dflash_mlp_nvfp4_b16_tp2(ws.dflash_conv_in, L.gate_up_nvfp4.codes,
                                                L.gate_up_nvfp4.scales, L.gate_up_nvfp4.row_scale2,
                                                L.down_nvfp4.codes, L.down_nvfp4.scales,
                                                L.down_nvfp4.row_scale2, ctx_.tp2->rank,
                                                ws.dflash_mlp_h, ctx_.tp2->partial_buf(ar_idx), s);
                }
                k::tp2_allreduce_bf16_ll16(*ctx_.tp2, ar_idx, B, ws.dflash_sub_out, s);
            } else if (B == 8) {
                k::dflash_mlp_nvfp4(ws.dflash_conv_in, L.gate_up_nvfp4.codes, L.gate_up_nvfp4.scales,
                                    L.gate_up_nvfp4.row_scale2, L.down_nvfp4.codes,
                                    L.down_nvfp4.scales, L.down_nvfp4.row_scale2, ws.dflash_mlp_h,
                                    ws.dflash_sub_out, s);
            } else {
                k::dflash_mlp_nvfp4_batched(ws.dflash_conv_in, L.gate_up_nvfp4.codes,
                                            L.gate_up_nvfp4.scales, L.gate_up_nvfp4.row_scale2,
                                            L.down_nvfp4.codes, L.down_nvfp4.scales,
                                            L.down_nvfp4.row_scale2, B / 8, ws.dflash_mlp_h,
                                            ws.dflash_sub_out, s);
            }
        } else {
            dense(ws.dflash_conv_in, B, L.gate_up_proj, k::linear_swiglu(ws.dflash_mlp_h), s);
            dense(ws.dflash_mlp_h, B, L.down_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        }
        const bool last_layer          = (l + 1 == k::kDflashLayers);
        const __nv_bfloat16* next_norm = last_layer ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.mlp_conv.base_kernel, ws.dflash_x, next_norm, B,
                                          last_layer ? 1 : 0, cfg.rms_norm_eps, ws.dflash_n, s);
    }

    // ws.dflash_n[0..6] now holds the 7 final normalized mask hidden states.
    const bool use_short = use_draft_head && ctx_.weights->draft_head().codes != nullptr;
    const int32_t vocab  = use_short ? ctx_.weights->draft_head().n : dims::kVocab;
    const int32_t* idmap = use_short ? ctx_.weights->draft_vocab() : nullptr;

    StepIo fake_io;
    fake_io.pass           = Pass::Decode;
    const cudaStream_t aux = fork_aux(fake_io, s);
    auto launch_supp       = [&](cudaStream_t st_s) {
        if (ctx_.dense_bf16 && ctx_.weights->lm_head_full().bf16) {
            k::dflash_score_supplement_bf16(ws.dflash_n, S, ctx_.weights->lm_head_full().bf16,
                                            supp_ids, supp_count,
                                            ws.dflash_supp_logits, st_s);
        } else {
            k::dflash_score_supplement_fp8(ws.dflash_n, S, ctx_.weights->lm_head_full().codes,
                                           ctx_.weights->lm_head_full().scales, supp_ids,
                                           supp_count, ws.dflash_supp_logits, st_s);
        }
    };
    if (aux) {
        if (use_short) launch_supp(aux);
        dense(ws.dflash_n, S, df.selector().hidden_projection, k::linear_store_f32(ws.dflash_g),
              aux);
    }
    const bool tp2_df_head = tp2_sharded && (batch == nullptr) && dflash_tp2_shard_active() && use_short &&
                             (vocab % 2 == 0) && (ctx_.tp2_dflash_topk_ws_r0 != nullptr);
    if (tp2_df_head) {
        const Fp8Weight& dh = ctx_.weights->draft_head();
        const int32_t n0    = dh.n / 2;
        Fp8Weight half0     = dh;
        half0.n             = n0;
        dense(ws.dflash_n, S, half0, k::linear_store_f32(ws.logits), s);
        k::dflash_topk16_stage1_sharded(ws.logits, S, n0, 0, 0, k::kDflashTopkTiles / 2,
                                        ws.dflash_topk_ws, s);
        if (!aux) {
            dense(ws.dflash_n, S, df.selector().hidden_projection,
                  k::linear_store_f32(ws.dflash_g), s);
            launch_supp(s);
        } else {
            join_aux(s);
        }
        k::tp2_barrier(*ctx_.tp2, /*flag_idx=*/87, s);
        k::dflash_topk16_stage2(ws.dflash_topk_ws, S, idmap, ws.dflash_topk_vals,
                                ws.dflash_topk_ids, s, ws.dflash_supp_logits, supp_ids,
                                supp_count);
    } else if (use_short) {
        draft_head(ws.dflash_n, S, ws.logits, s);
        if (!aux) {
            dense(ws.dflash_n, S, df.selector().hidden_projection,
                  k::linear_store_f32(ws.dflash_g), s);
            launch_supp(s);
            k::dflash_topk16(ws.logits, S, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                             ws.dflash_topk_ids, s, ws.dflash_supp_logits, supp_ids,
                             supp_count);
        } else {
            // Stage 1 only scans ws.logits: overlap it via PDL behind draft_head before joining aux.
            k::dflash_topk16_stage1(ws.logits, S, vocab, ws.dflash_topk_ws, s);
            join_aux(s);
            k::dflash_topk16_stage2(ws.dflash_topk_ws, S, idmap, ws.dflash_topk_vals,
                                    ws.dflash_topk_ids, s, ws.dflash_supp_logits,
                                    supp_ids, supp_count);
        }
    } else {
        lm_head(ws.dflash_n, S, ws.logits, s);
        k::dflash_topk16(ws.logits, S, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                         ws.dflash_topk_ids, s);
        if (aux) {
            join_aux(s);
        } else {
            dense(ws.dflash_n, S, df.selector().hidden_projection,
                  k::linear_store_f32(ws.dflash_g), s);
        }
    }
    k::dflash_select_candidates(ws.dflash_topk_vals, ws.dflash_topk_ids, ws.dflash_g,
                                df.selector().predecessor_codebook,
                                df.selector().successor_codebook, anchor_dev, ws.dflash_frontier,
                                seq_dev, sampling_cfg, S, drafts_out, dists_out, s, 0,
                                /*config_per_step=*/batch != nullptr);
}

namespace {
constexpr int32_t kDfE    = k::kDflashMaxBatchEntries;
constexpr int32_t kDfRows = kDfE * k::kDflashBlockSize;   // 64 block rows
constexpr int32_t kDfSel  = kDfE * k::kDflashDraftSlots;  // 56 selector rows
constexpr int32_t kDfMlp  = 6144;

template <typename F>
void dflash_batch_layout(F&& take) {
    take(std::size_t(kDfRows) * k::kDflashHidden * 2);                       // x
    take(std::size_t(kDfRows) * k::kDflashHidden * 2);                       // n
    take(std::size_t(kDfRows) * 512 * 2);                                    // conv_proj
    take(std::size_t(kDfRows) * k::kDflashHidden * 2);                       // conv_in
    take(std::size_t(kDfRows) * (k::kDflashHidden + 2 * k::kDflashKvDim) * 2);  // qkv
    take(std::size_t(kDfRows) * k::kDflashHidden * 2);                       // q
    take(std::size_t(kDfRows) * k::kDflashKvDim * 2);                        // k
    take(std::size_t(kDfRows) * k::kDflashKvDim * 2);                        // v
    take(std::size_t(kDfRows) * k::kDflashHidden * 2);                       // attn_out
    take(std::size_t(kDfRows) * k::kDflashHidden * 2);                       // sub_out
    take(std::size_t(kDfRows) * kDfMlp * 2);                                 // mlp_h
    take(std::size_t(kDfE) * k::dflash_attn_workspace_bytes());              // attn_ws
    take(std::size_t(kDfE) * k::dflash_topk_workspace_bytes());              // topk_ws
    take(std::size_t(kDfSel) * k::kDflashSelectorTopK * 4);                  // topk_vals
    take(std::size_t(kDfSel) * k::kDflashSelectorTopK * 4);                  // topk_ids
    take(std::size_t(kDfSel) * k::kDflashSelectorRank * 4);                  // g
    take(std::size_t(kDfSel) * k::kDflashMaxSupplement * 4);                 // supp_logits
    take(std::size_t(kDfE) * 4);                                             // frontier
}
constexpr std::size_t dflash_batch_align(std::size_t v) { return (v + 255) / 256 * 256; }
}  // namespace

std::size_t dflash_batch_scratch_bytes() {
    std::size_t total = 0;
    dflash_batch_layout([&](std::size_t b) { total += dflash_batch_align(b); });
    return total;
}

void dflash_batch_scratch_carve(void* base, DflashBatchDraft& d) {
    auto* p = static_cast<unsigned char*>(base);
    std::vector<void*> ptrs;
    dflash_batch_layout([&](std::size_t b) {
        ptrs.push_back(p);
        p += dflash_batch_align(b);
    });
    std::size_t i = 0;
    auto next     = [&](auto*& out) { out = static_cast<std::remove_reference_t<decltype(out)>>(ptrs[i++]); };
    next(d.x);
    next(d.n);
    next(d.conv_proj);
    next(d.conv_in);
    next(d.qkv);
    next(d.q);
    next(d.k);
    next(d.v);
    next(d.attn_out);
    next(d.sub_out);
    next(d.mlp_h);
    next(d.attn_ws);
    next(d.topk_ws);
    next(d.topk_vals);
    next(d.topk_ids);
    next(d.g);
    next(d.supp_logits);
    next(d.frontier);
}

namespace {
// Runs fn(e, stream) for entries 0..nb-1: spread over d's lanes (entry e on lane e % lanes, the
// lanes forked from s and joined back into it), or one after another on s without lanes. A
// projection on a lane takes its lane's slice of the linear workspace (lane_dense).
template <class Fn>
void for_each_entry(const DflashBatchDraft& d, int32_t nb, cudaStream_t s, Fn&& fn) {
    const int32_t lanes = std::min(d.lanes, nb);
    if (lanes <= 1) {
        for (int32_t e = 0; e < nb; ++e) fn(e, s);
        return;
    }
    CUDA_CHECK(cudaEventRecord(d.lane_fork, s));
    for (int32_t l = 0; l < lanes; ++l) CUDA_CHECK(cudaStreamWaitEvent(d.lane[l], d.lane_fork, 0));
    for (int32_t e = 0; e < nb; ++e) fn(e, d.lane[e % lanes]);
    for (int32_t l = 0; l < lanes; ++l) {
        CUDA_CHECK(cudaEventRecord(d.lane_join[l], d.lane[l]));
        CUDA_CHECK(cudaStreamWaitEvent(s, d.lane_join[l], 0));
    }
}

// The batched FP8 projections (kernels/dflash/dflash_fp8.cu) reproduce linear_fp8's per-entry A16
// launches. INT8 / H64 weights, a forced A8 path or an A8 threshold at or below a block's 8 rows
// keep the per-entry launches, as does QWENGINE_DFLASH_FP8_BATCHED=0.
bool dflash_fp8_batched_ok(const Fp8Weight& w, k::Fp8LinearPath path) {
    static const bool enabled = [] {
        if (const char* v = std::getenv("QWENGINE_DFLASH_FP8_BATCHED"); v && std::atoi(v) == 0) {
            return false;
        }
        for (const char* name : {"QWENGINE_FP8_A8_MIN_T", "QWENGINE_FP8_A8_MIN_TOKENS"}) {
            const char* v = std::getenv(name);
            if (v != nullptr && std::atoi(v) > 0 && std::atoi(v) <= k::kDflashBlockSize) return false;
        }
        return true;
    }();
    return enabled && path != k::Fp8LinearPath::A8 && w.codes != nullptr && w.scales != nullptr &&
           !w.is_int8 && !w.is_h64;
}
bool dflash_fp8_batched_ok(const Fp8Weight& w, k::Fp8LinearPath path, int32_t nb) {
    return nb >= 2 && dflash_fp8_batched_ok(w, path);  // one block: its own launch is faster
}
}  // namespace

void Forward::dflash_draft_block_batched(const BatchStepIo& batch, const DflashBatchDraft& d,
                                         cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_draft_block_batched: DFlash2 is not loaded");
    }
    const int32_t nb = batch.B;
    if (batch.views == nullptr || batch.views->dflash() == nullptr || batch.seqs == nullptr ||
        nb < 1 || nb > kDfE) {
        throw std::invalid_argument("dflash_draft_block_batched: no ring views or bad entry count");
    }
    if (ctx_.dense_bf16 || ctx_.weights->draft_head().codes == nullptr) {
        throw std::logic_error("dflash_draft_block_batched: needs the FP8 draft head");
    }
    Workspace& ws           = *ctx_.ws;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    const int32_t S         = std::clamp(d.draft_slots, 1, k::kDflashDraftSlots);
    const bool can_trim_b   = cfg.is_causal && (nb >= 9) && (1 + S < k::kDflashBlockSize) &&
                              (df.layer(0).o_proj.codes != nullptr) &&
                              (df.layer(0).gate_up_proj.codes != nullptr) &&
                              (df.layer(0).down_proj.codes != nullptr);
    const int32_t B         = can_trim_b ? (1 + S) : k::kDflashBlockSize;
    constexpr int32_t H     = k::kDflashHidden;
    constexpr int32_t QKV   = k::kDflashHidden + 2 * k::kDflashKvDim;
    const auto row          = [](auto* base, int32_t r, int32_t width) {
        return base + std::size_t(r) * std::size_t(width);
    };

    k::dflash_embed_block_batched(ctx_.weights->embedding().device, d.anchor, d.anchor_stride,
                                  cfg.mask_token_id, df.layer(0).input_layernorm, nb,
                                  cfg.rms_norm_eps, d.x, d.n, d.pos0, d.pos0_stride, d.add_count,
                                  d.add_stride, d.frontier, s, B);

    // Entry e's projection in the per-entry fallback (for_each_entry). The A16 paths use no
    // workspace, but an A8 path (forced, or by a low QWENGINE_FP8_A8_MIN_T) and INT8 / H64
    // weights write activations there: the lanes, which run at once, split the main slice.
    const int32_t lanes   = std::min(d.lanes, nb);
    const auto lane_dense = [&](int32_t e, const __nv_bfloat16* x, int32_t T, const Fp8Weight& w,
                                const k::LinearEpilogueParams& ep, cudaStream_t es) {
        void* ws_ptr         = nullptr;
        std::size_t ws_bytes = 0;
        slice_linear_ws(ws, ctx_, T, s, ws_ptr, ws_bytes);
        if (lanes > 1 && ws_ptr != nullptr) {
            const std::size_t per = (ws_bytes / std::size_t(lanes)) & ~std::size_t(255);
            ws_ptr   = static_cast<char*>(ws_ptr) + per * std::size_t(e % lanes);
            ws_bytes = per;
        }
        const k::Fp8LinearPath path = w.n == dims::kVocab ? k::Fp8LinearPath::Auto : ctx_.fp8_path;
        k::linear_fp8(x, T, fp8(w), ep, ws_ptr, ws_bytes, es, path, batched_dense_);
    };

    // d.n rows e*8 .. e*8+7 -> d.conv_proj (the conv kernel projection of both sublayers).
    const auto conv_proj = [&](const Fp8Weight& w) {
        if (nb >= 9 || w.is_int8) {
            dense(d.n, nb * B, w, k::linear_store_bf16(d.conv_proj), s);
            return;
        }
        if (dflash_fp8_batched_ok(w, ctx_.fp8_path, nb) &&
            k::dflash_fp8_conv_proj_batched(d.n, w.codes, w.scales, w.n, w.k, nb, d.conv_proj, s)) {
            return;
        }
        for_each_entry(d, nb, s, [&](int32_t e, cudaStream_t es) {
            lane_dense(e, row(d.n, e * B, H), B, w,
                       k::linear_store_bf16(row(d.conv_proj, e * B, 512)), es);
        });
    };
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        conv_proj(L.attention_conv.kernel_projection);
        k::dflash_conv_prepare_batched(d.n, d.conv_proj, L.attention_conv.base_kernel, nb,
                                       d.conv_in, s, B);
        const Fp8Weight& qkv = L.qkv_proj;
        if (nb >= 9 || qkv.is_int8) {
            dense(d.conv_in, nb * B, qkv, k::linear_store_bf16(d.qkv), s);
        } else if (!dflash_fp8_batched_ok(qkv, ctx_.fp8_path, nb) ||
                   !k::dflash_fp8_qkv_batched(d.conv_in, qkv.codes, qkv.scales, qkv.n, qkv.k, nb,
                                              d.qkv, s)) {
            for_each_entry(d, nb, s, [&](int32_t e, cudaStream_t es) {
                lane_dense(e, row(d.conv_in, e * B, H), B, qkv,
                           k::linear_store_bf16(row(d.qkv, e * B, QKV)), es);
            });
        }
        k::dflash_qk_norm_rope_batched(d.qkv, L.q_norm, L.k_norm, d.frontier, nb,
                                       cfg.rms_norm_eps, d.q, d.k, d.v, s, B);
        k::dflash_swa_attention_batched(d.q, d.k, d.v, batch.views->dflash(), batch.seqs, l,
                                        d.frontier, nb, cfg.sliding_window,
                                        k::kDflashRingCapacity, cfg.is_causal, d.attn_out,
                                        d.attn_ws, s, B);
        if (L.o_proj.codes != nullptr) {
            dense(d.attn_out, nb * B, L.o_proj, k::linear_store_bf16(d.sub_out), s);
        } else {
            k::dflash_linear_nvfp4_b8_batched(d.attn_out, L.o_nvfp4.codes, L.o_nvfp4.scales,
                                              L.o_nvfp4.row_scale2, L.o_nvfp4.n, nb, d.sub_out,
                                              s);
        }
        k::dflash_conv_finish_add_rmsnorm_batched(d.sub_out, d.conv_proj,
                                                  L.attention_conv.base_kernel, d.x,
                                                  L.post_attention_layernorm, nb, 0,
                                                  cfg.rms_norm_eps, d.n, s, B, B);

        conv_proj(L.mlp_conv.kernel_projection);
        k::dflash_conv_prepare_batched(d.n, d.conv_proj, L.mlp_conv.base_kernel, nb, d.conv_in,
                                       s, B);
        if (L.gate_up_proj.codes != nullptr && L.down_proj.codes != nullptr) {
            dense(d.conv_in, nb * B, L.gate_up_proj, k::linear_swiglu(d.mlp_h), s);
            dense(d.mlp_h, nb * B, L.down_proj, k::linear_store_bf16(d.sub_out), s);
        } else {
            k::dflash_mlp_nvfp4_batched(d.conv_in, L.gate_up_nvfp4.codes, L.gate_up_nvfp4.scales,
                                        L.gate_up_nvfp4.row_scale2, L.down_nvfp4.codes,
                                        L.down_nvfp4.scales, L.down_nvfp4.row_scale2, nb,
                                        d.mlp_h, d.sub_out, s);
        }
        const bool last_layer          = (l + 1 == k::kDflashLayers);
        const __nv_bfloat16* next_norm = last_layer ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm_batched(d.sub_out, d.conv_proj, L.mlp_conv.base_kernel,
                                                  d.x, next_norm, nb, last_layer ? 1 : 0,
                                                  cfg.rms_norm_eps, d.n, s,
                                                  last_layer ? (1 + S) : B, B);
    }

    // d.n rows e*7 .. e*7+6 hold entry e's 7 final normalized mask hidden states.
    const int32_t vocab  = ctx_.weights->draft_head().n;
    const int32_t* idmap = ctx_.weights->draft_vocab();
    StepIo fake_io;
    fake_io.pass           = Pass::Decode;
    const cudaStream_t aux = fork_aux(fake_io, s);
    const cudaStream_t sel = aux ? aux : s;
    k::dflash_score_supplement_fp8_batched(d.n, nb, ctx_.weights->lm_head_full().codes,
                                           ctx_.weights->lm_head_full().scales, d.supp_ids,
                                           d.supp_count, d.supp_stride, d.supp_logits, sel, S);
    if (nb >= 2) {
        dense(d.n, nb * S, df.selector().hidden_projection, k::linear_store_f32(d.g), s);
    } else {
        dense(d.n, S, df.selector().hidden_projection, k::linear_store_f32(d.g), sel);
    }
    const Fp8Weight& head = ctx_.weights->draft_head();
    if (nb >= 9 || S != k::kDflashDraftSlots || head.is_int8) {
        dense(d.n, nb * S, head, k::linear_store_f32(ws.logits), s);
    } else if (!dflash_fp8_batched_ok(head, ctx_.fp8_path, nb) ||
               !k::dflash_fp8_draft_head_batched(d.n, head.codes, head.scales, head.n, head.k, nb,
                                                 ws.logits, s)) {
        if (S > ws.options.logit_rows) throw std::invalid_argument("draft_head: too many rows");
        for_each_entry(d, nb, s, [&](int32_t e, cudaStream_t es) {
            lane_dense(e, row(d.n, e * S, H), S, head,
                       k::linear_store_f32(row(ws.logits, e * S, vocab)), es);
        });
    }
    if (nb * S >= 28 && (vocab & 3) == 0) {
        if (aux) join_aux(s);
        k::dflash_topk16_direct_batched(ws.logits, nb, vocab, idmap, d.topk_vals, d.topk_ids,
                                        d.supp_logits, d.supp_ids, d.supp_count, d.supp_stride, s,
                                        S);
    } else {
        k::dflash_topk16_stage1(ws.logits, nb * S, vocab, d.topk_ws, s);
        if (aux) join_aux(s);
        k::dflash_topk16_stage2_batched(d.topk_ws, nb, idmap, d.topk_vals, d.topk_ids,
                                        d.supp_logits, d.supp_ids, d.supp_count, d.supp_stride, s,
                                        S);
    }
    k::dflash_select_candidates_batched(d.topk_vals, d.topk_ids, d.g,
                                        df.selector().predecessor_codebook,
                                        df.selector().successor_codebook, d.anchor,
                                        d.anchor_stride, d.frontier, d.seq, d.cfg, nb, d.drafts,
                                        d.drafts_stride, d.dists, s, S, k::kDflashDraftSlots);
}

void Forward::dflash_draft_tree4(const int32_t* anchor_dev, const int32_t* branch_ids_dev,
                                 const DflashBatchDraft& d, int32_t* drafts_out,
                                 k::DraftDistribution* dists_out, cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_draft_tree4: DFlash2 is not loaded");
    }
    if (ctx_.dense_bf16 || ctx_.weights->draft_head().codes == nullptr) {
        throw std::logic_error("dflash_draft_tree4: needs the FP8 draft head");
    }
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    constexpr int32_t nb    = 4;
    constexpr int32_t B     = k::kDflashBlockSize;  // 8
    constexpr int32_t S     = 6;                    // continuation rows 2..7

    k::dflash_embed_tree4_block(ctx_.weights->embedding().device, anchor_dev, branch_ids_dev,
                                cfg.mask_token_id, df.layer(0).input_layernorm, nb,
                                cfg.rms_norm_eps, d.x, d.n, ws.dflash_frontier, d.frontier, s);

    const auto conv_proj = [&](const Fp8Weight& w) {
        if (!w.is_int8 && dflash_fp8_batched_ok(w, ctx_.fp8_path, nb) &&
            k::dflash_fp8_conv_proj_batched(d.n, w.codes, w.scales, w.n, w.k, nb, d.conv_proj, s)) {
            return;
        }
        dense(d.n, nb * B, w, k::linear_store_bf16(d.conv_proj), s);
    };

    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        conv_proj(L.attention_conv.kernel_projection);
        k::dflash_conv_prepare_batched(d.n, d.conv_proj, L.attention_conv.base_kernel, nb,
                                       d.conv_in, s);
        const Fp8Weight& qkv = L.qkv_proj;
        if (qkv.is_int8 || !dflash_fp8_batched_ok(qkv, ctx_.fp8_path, nb) ||
            !k::dflash_fp8_qkv_batched(d.conv_in, qkv.codes, qkv.scales, qkv.n, qkv.k, nb,
                                       d.qkv, s)) {
            dense(d.conv_in, nb * B, qkv, k::linear_store_bf16(d.qkv), s);
        }
        k::dflash_qk_norm_rope_batched(d.qkv, L.q_norm, L.k_norm, d.frontier, nb, cfg.rms_norm_eps,
                                       d.q, d.k, d.v, s);
        k::dflash_swa_attention_shared_batched(d.q, d.k, d.v, st.dflash_k_ring(l),
                                               st.dflash_v_ring(l), d.frontier, nb,
                                               cfg.sliding_window, k::kDflashRingCapacity,
                                               cfg.is_causal, d.attn_out, d.attn_ws, s);
        if (L.o_nvfp4.codes != nullptr) {
            k::dflash_linear_nvfp4_b8_batched(d.attn_out, L.o_nvfp4.codes, L.o_nvfp4.scales,
                                              L.o_nvfp4.row_scale2, L.o_nvfp4.n, nb, d.sub_out, s);
        } else {
            dense(d.attn_out, nb * B, L.o_proj, k::linear_store_bf16(d.sub_out), s);
        }
        k::dflash_conv_finish_add_rmsnorm_batched(d.sub_out, d.conv_proj,
                                                  L.attention_conv.base_kernel, d.x,
                                                  L.post_attention_layernorm, nb, 0,
                                                  cfg.rms_norm_eps, d.n, s);

        conv_proj(L.mlp_conv.kernel_projection);
        k::dflash_conv_prepare_batched(d.n, d.conv_proj, L.mlp_conv.base_kernel, nb, d.conv_in,
                                       s);
        if (L.gate_up_proj.codes != nullptr && L.down_proj.codes != nullptr) {
            dense(d.conv_in, nb * B, L.gate_up_proj, k::linear_swiglu(d.mlp_h), s);
            dense(d.mlp_h, nb * B, L.down_proj, k::linear_store_bf16(d.sub_out), s);
        } else {
            k::dflash_mlp_nvfp4_batched(d.conv_in, L.gate_up_nvfp4.codes, L.gate_up_nvfp4.scales,
                                        L.gate_up_nvfp4.row_scale2, L.down_nvfp4.codes,
                                        L.down_nvfp4.scales, L.down_nvfp4.row_scale2, nb,
                                        d.mlp_h, d.sub_out, s);
        }
        const bool last_layer          = (l + 1 == k::kDflashLayers);
        const __nv_bfloat16* next_norm = last_layer ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm_batched(d.sub_out, d.conv_proj, L.mlp_conv.base_kernel,
                                                  d.x, next_norm, nb, last_layer ? 2 : 0,
                                                  cfg.rms_norm_eps, d.n, s, B);
    }

    // d.n holds nb * 6 = 24 normalized mask rows (rows 2..7 of each branch b=0..3).
    const int32_t vocab  = ctx_.weights->draft_head().n;
    const int32_t* idmap = ctx_.weights->draft_vocab();
    StepIo fake_io;
    fake_io.pass           = Pass::Decode;
    const cudaStream_t aux = fork_aux(fake_io, s);
    const cudaStream_t sel = aux ? aux : s;
    k::dflash_score_supplement_fp8_batched(d.n, nb, ctx_.weights->lm_head_full().codes,
                                           ctx_.weights->lm_head_full().scales,
                                           ws.dflash_supp_ids, ws.dflash_supp_count,
                                           /*supp_stride=*/0, d.supp_logits, sel, S);
    dense(d.n, nb * S, df.selector().hidden_projection, k::linear_store_f32(d.g), s);
    const Fp8Weight& head = ctx_.weights->draft_head();
    dense(d.n, nb * S, head, k::linear_store_f32(ws.logits), s);
    k::dflash_topk16_stage1(ws.logits, nb * S, vocab, d.topk_ws, s);
    if (aux) join_aux(s);
    k::dflash_topk16_stage2_batched(d.topk_ws, nb, idmap, d.topk_vals, d.topk_ids, d.supp_logits,
                                    ws.dflash_supp_ids, ws.dflash_supp_count,
                                    /*supp_stride=*/0, s, S);
    k::dflash_select_candidates_batched(d.topk_vals, d.topk_ids, d.g,
                                        df.selector().predecessor_codebook,
                                        df.selector().successor_codebook, branch_ids_dev,
                                        /*anchor_stride=*/1, d.frontier, nullptr, nullptr, nb,
                                        drafts_out, /*drafts_stride=*/S, dists_out, s, S,
                                        /*dists_stride=*/S);
}

void Forward::dmtp_capture_final_tap(const __nv_bfloat16* mix, int32_t T, cudaStream_t s) {
    k::dflash_capture_tap(mix, T, 0, k::kDmtpTaps - 1, ctx_.ws->dflash_feat, s);
}

void Forward::dmtp_context_materialize(int32_t T, const int32_t* pos0_dev,
                                       const int32_t* valid_count_dev, int32_t pos0_host,
                                       cudaStream_t s, bool skip_swa) {
    if (!ctx_.dmtp || !ctx_.dmtp->loaded()) throw std::logic_error("dmtp_context_materialize: no DMTP");
    if (T <= 0) return;
    Workspace& ws         = *ctx_.ws;
    ModelState& st        = *ctx_.state;
    const DmtpWeights& dm = *ctx_.dmtp;
    dense(ws.dflash_feat, T, dm.fc(), k::linear_store_bf16(ws.dflash_ctx), s);
    k::rmsnorm_bf16(ws.dflash_ctx, T, k::kDmtpHidden, dm.hidden_norm().data, ws.dmtp_ctx_n, s);
    for (int32_t l = 0; l < k::kDmtpLayers; ++l) {
        const bool ring   = l + 1 < k::kDmtpLayers;
        if (ring && skip_swa) continue;
        // A prefill chunk writes only its last 2048 rows into a ring (no two rows share a slot).
        const int32_t row0 = ring && !pos0_dev ? std::max<int32_t>(0, T - k::kDmtpRing) : 0;
        dense(ws.dmtp_ctx_n + std::size_t(row0) * k::kDmtpHidden, T - row0, dm.layer(l).kv,
              k::linear_store_bf16(ws.dmtp_ctx_kv), s);
        k::dmtp_ctx_kv_write(ws.dmtp_ctx_kv, dm.layer(l).k_norm.data, pos0_dev, valid_count_dev, T,
                             row0, pos0_host, ring ? k::kDmtpRing - 1 : 0x7fffffff, st.dmtp_k(l),
                             st.dmtp_v(l), s, ring ? nullptr : st.dmtp_full_scales());
    }
}

void Forward::dmtp_block_layer(int32_t l, cudaStream_t s) {
    Workspace& ws             = *ctx_.ws;
    ModelState& st            = *ctx_.state;
    const DmtpLayerWeights& L = ctx_.dmtp->layer(l);
    constexpr int32_t B       = k::kDmtpBlock;
    const bool full           = l + 1 == k::kDmtpLayers;

    gr_read(L.attn_hc, ws.dmtp_S, B, ws.dmtp_m, s);
    dense(ws.dmtp_m, B, L.attention_conv.kernel_projection, k::linear_store_bf16(ws.dflash_conv_proj), s);
    k::dflash_conv_prepare(ws.dmtp_m, ws.dflash_conv_proj, L.attention_conv.base_kernel, B,
                           ws.dflash_conv_in, s);
    dense(ws.dflash_conv_in, B, L.qkvg, k::linear_store_bf16(ws.dmtp_qkvg), s);
    k::dmtp_qk_norm_rope(ws.dmtp_qkvg, L.q_norm.data, L.k_norm.data, ws.dmtp_frontier, B, ws.dmtp_q,
                         ws.dmtp_k, ws.dmtp_v, s);
    k::dmtp_attention(ws.dmtp_q, ws.dmtp_k, ws.dmtp_v, st.dmtp_k(l), st.dmtp_v(l), ws.dmtp_frontier, B,
                      full ? -1 : k::kDmtpRing, full ? 0x7fffffff : k::kDmtpRing - 1,
                      full ? k::kDmtpFullSplits : k::kDmtpSwaSplits, ws.dmtp_qkvg, ws.dmtp_attn,
                      ws.dmtp_attn_ws, s, full ? st.dmtp_full_scales() : nullptr);
    dense(ws.dmtp_attn, B, L.o_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
    k::dmtp_conv_finish_combine(ws.dflash_sub_out, ws.dflash_conv_proj, L.attention_conv.base_kernel,
                                ws.inj, 0.0f, B, ws.dmtp_S, s);

    gr_read(L.mlp_hc, ws.dmtp_S, B, ws.dmtp_m, s);
    dense(ws.dmtp_m, B, L.mlp_conv.kernel_projection, k::linear_store_bf16(ws.dflash_conv_proj), s);
    k::dflash_conv_prepare(ws.dmtp_m, ws.dflash_conv_proj, L.mlp_conv.base_kernel, B, ws.dflash_conv_in, s);
    dense(ws.dflash_conv_in, B, L.gate_up, k::linear_swiglu(ws.dmtp_mlp_h), s);
    dense(ws.dmtp_mlp_h, B, L.down_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
    k::dmtp_conv_finish_combine(ws.dflash_sub_out, ws.dflash_conv_proj, L.mlp_conv.base_kernel, ws.inj,
                                k::kDmtpMlpClip, B, ws.dmtp_S, s);
}

void Forward::dmtp_draft(const __nv_bfloat16* h_mtp, const int32_t* anchor_dev,
                         const int32_t* pos0_dev, const int32_t* add_count_dev,
                         const uint32_t* seq_dev, const k::SamplingConfig* sampling_cfg,
                         int32_t* drafts_out, k::DraftDistribution* dists_out, cudaStream_t s) {
    if (!ctx_.dmtp || !ctx_.dmtp->loaded()) throw std::logic_error("dmtp_draft: no DMTP");
    Workspace& ws         = *ctx_.ws;
    const DmtpWeights& dm = *ctx_.dmtp;
    constexpr int32_t B   = k::kDmtpBlock;
    constexpr int32_t R   = k::kDmtpScored;

    // with a draft vocabulary built, both proposal heads read the 32K/49K-row
    // shortlist plus the per-sequence supplement (out-of-list ids seen in this sequence, scored
    // against the full lm_head) instead of two full 248K-row lm_head passes. Verification is
    // unchanged (full vocabulary), so only the proposals change.
    const bool use_short = ctx_.weights->draft_head().codes != nullptr;
    const auto propose_topk16 = [&](const __nv_bfloat16* x, int32_t rows, float* vals,
                                    int32_t* ids) {
        if (!use_short) {
            lm_head(x, rows, ws.logits, s);
            k::dflash_topk16(ws.logits, rows, dims::kVocab, nullptr, ws.dflash_topk_ws, vals, ids, s);
            return;
        }
        draft_head(x, rows, ws.logits, s);
        k::dflash_score_supplement_fp8(x, rows, ctx_.weights->lm_head_full().codes,
                                       ctx_.weights->lm_head_full().scales, ws.dflash_supp_ids,
                                       ws.dflash_supp_count, ws.dflash_supp_logits, s);
        k::dflash_topk16(ws.logits, rows, ctx_.weights->draft_head().n, ctx_.weights->draft_vocab(),
                         ws.dflash_topk_ws, vals, ids, s, ws.dflash_supp_logits, ws.dflash_supp_ids,
                         ws.dflash_supp_count);
    };

    static const bool dmtp_aux = [] {
        const char* e = std::getenv("QWENGINE_DMTP_AUX");
        return e == nullptr || e[0] != '0';
    }();
    StepIo fake_io;
    fake_io.pass = Pass::Decode;

    // T1 from the MTP head (drafts_out[0] doubles as the block's T1 token).
    if (dmtp_aux && use_short) {
        const cudaStream_t aux = fork_aux(fake_io, s);
        if (aux) {
            k::dflash_score_supplement_fp8(h_mtp, 1, ctx_.weights->lm_head_full().codes,
                                           ctx_.weights->lm_head_full().scales, ws.dflash_supp_ids,
                                           ws.dflash_supp_count, ws.dflash_supp_logits, aux);
            draft_head(h_mtp, 1, ws.logits, s);
            join_aux(s);
            const cudaStream_t aux2 = fork_aux(fake_io, s);
            k::rmsnorm_bf16(h_mtp, 1, k::kDmtpHidden, dm.conditioner().norm.data, ws.dmtp_cond_n, aux2);
            dense(ws.dmtp_cond_n, 1, dm.conditioner().down, k::linear_store_bf16(ws.dmtp_cond_r), aux2);
            dense(ws.dmtp_cond_r, 1, dm.conditioner().proj, k::linear_store_bf16(ws.dmtp_cond_delta), aux2);
            k::dflash_topk16(ws.logits, 1, ctx_.weights->draft_head().n, ctx_.weights->draft_vocab(),
                             ws.dflash_topk_ws, ws.dmtp_topk_vals, ws.dmtp_topk_ids, s,
                             ws.dflash_supp_logits, ws.dflash_supp_ids, ws.dflash_supp_count);
            k::dmtp_t1_select(ws.dmtp_topk_vals, ws.dmtp_topk_ids, sampling_cfg, pos0_dev,
                              add_count_dev, seq_dev, ws.dmtp_frontier, drafts_out, dists_out, s);
            join_aux(s);
        } else {
            propose_topk16(h_mtp, 1, ws.dmtp_topk_vals, ws.dmtp_topk_ids);
            k::dmtp_t1_select(ws.dmtp_topk_vals, ws.dmtp_topk_ids, sampling_cfg, pos0_dev,
                              add_count_dev, seq_dev, ws.dmtp_frontier, drafts_out, dists_out, s);
            k::rmsnorm_bf16(h_mtp, 1, k::kDmtpHidden, dm.conditioner().norm.data, ws.dmtp_cond_n, s);
            dense(ws.dmtp_cond_n, 1, dm.conditioner().down, k::linear_store_bf16(ws.dmtp_cond_r), s);
            dense(ws.dmtp_cond_r, 1, dm.conditioner().proj, k::linear_store_bf16(ws.dmtp_cond_delta), s);
        }
    } else {
        propose_topk16(h_mtp, 1, ws.dmtp_topk_vals, ws.dmtp_topk_ids);
        k::dmtp_t1_select(ws.dmtp_topk_vals, ws.dmtp_topk_ids, sampling_cfg, pos0_dev, add_count_dev,
                          seq_dev, ws.dmtp_frontier, drafts_out, dists_out, s);
        k::rmsnorm_bf16(h_mtp, 1, k::kDmtpHidden, dm.conditioner().norm.data, ws.dmtp_cond_n, s);
        dense(ws.dmtp_cond_n, 1, dm.conditioner().down, k::linear_store_bf16(ws.dmtp_cond_r), s);
        dense(ws.dmtp_cond_r, 1, dm.conditioner().proj, k::linear_store_bf16(ws.dmtp_cond_delta), s);
    }
    k::dmtp_embed_block(ctx_.weights->embedding().device, anchor_dev, drafts_out, ws.dmtp_cond_delta,
                        ws.dmtp_S, s);

    for (int32_t l = 0; l < k::kDmtpLayers; ++l) dmtp_block_layer(l, s);
    final_mixer(dm.hc_mixer(), ws.dmtp_S, B, ws.dmtp_out, s);

    // Block rows 1..6 propose slots 2..7; the walk starts from T1.
    const __nv_bfloat16* rows = ws.dmtp_out + k::kDmtpHidden;
    if (dmtp_aux && use_short) {
        const cudaStream_t aux = fork_aux(fake_io, s);
        if (aux) {
            dense(rows, R, dm.selector().hidden_projection, k::linear_store_f32(ws.dmtp_g), aux);
            k::dflash_score_supplement_fp8(rows, R, ctx_.weights->lm_head_full().codes,
                                           ctx_.weights->lm_head_full().scales, ws.dflash_supp_ids,
                                           ws.dflash_supp_count, ws.dflash_supp_logits, aux);
            draft_head(rows, R, ws.logits, s);
            join_aux(s);
            k::dflash_topk16(ws.logits, R, ctx_.weights->draft_head().n, ctx_.weights->draft_vocab(),
                             ws.dflash_topk_ws, ws.dmtp_topk_vals + 16, ws.dmtp_topk_ids + 16, s,
                             ws.dflash_supp_logits, ws.dflash_supp_ids, ws.dflash_supp_count);
        } else {
            propose_topk16(rows, R, ws.dmtp_topk_vals + 16, ws.dmtp_topk_ids + 16);
            dense(rows, R, dm.selector().hidden_projection, k::linear_store_f32(ws.dmtp_g), s);
        }
    } else {
        propose_topk16(rows, R, ws.dmtp_topk_vals + 16, ws.dmtp_topk_ids + 16);
        dense(rows, R, dm.selector().hidden_projection, k::linear_store_f32(ws.dmtp_g), s);
    }
    k::dflash_select_candidates(ws.dmtp_topk_vals + 16, ws.dmtp_topk_ids + 16, ws.dmtp_g,
                                dm.selector().predecessor_codebook, dm.selector().successor_codebook,
                                drafts_out, ws.dmtp_frontier, seq_dev, sampling_cfg, R, drafts_out + 1,
                                dists_out + 1, s);
}

}  // namespace qwengine::model
