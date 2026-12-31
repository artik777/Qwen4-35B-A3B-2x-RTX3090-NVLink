#include "model/tp2_worker.h"

#include "core/device.h"
#include "kernels/gdn/gdn.h"
#include "kernels/ple/ple.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace qwengine::model {
namespace {

inline void cpu_pause() {
#if defined(__x86_64__)
    _mm_pause();
#endif
}

constexpr std::size_t align256(std::size_t x) { return (x + 255) & ~std::size_t(255); }

}  // namespace

Tp2Worker::Tp2Worker(const Tp2InitArgs& args) : init_args_(args) {
    comm_ = std::make_unique<kernels::Tp2Comm>(args.dev0, args.dev1, args.wsopt.max_tokens);
    thread_ = std::thread([this] { thread_main(); });
    submit(Op::Init);
    wait();
}

Tp2Worker::~Tp2Worker() {
    if (thread_.joinable()) {
        try {
            submit(Op::Shutdown);
            wait();
        } catch (...) {
        }
        thread_.join();
    }
}

void Tp2Worker::submit(Op op) {
    err_ = nullptr;
    op_  = op;
    expected_epoch_ = job_epoch_.load(std::memory_order_relaxed) + 1;
    job_epoch_.store(expected_epoch_, std::memory_order_release);
}

void Tp2Worker::wait() {
    int spins = 0;
    while (done_epoch_.load(std::memory_order_acquire) < expected_epoch_) {
        if (++spins < 200000) {
            cpu_pause();
        } else {
            std::this_thread::yield();
        }
    }
    if (err_) {
        std::exception_ptr e = err_;
        err_ = nullptr;
        std::rethrow_exception(e);
    }
}

void Tp2Worker::bind_slot(int32_t slot) {
    arg_i32_ = slot;
    submit(Op::BindSlot);
    wait();
}

void Tp2Worker::reset_sequence() {
    submit(Op::ResetSeq);
    wait();
}

void Tp2Worker::reset_graphs() {
    submit(Op::ResetGraphs);
    wait();
}

void Tp2Worker::init_cp2(const ModelWeights* r0_weights) {
    cp_r0_weights_ = r0_weights;
    submit(Op::InitCp2);
    wait();
}

void Tp2Worker::cp_prepare(const Tp2CpPrepareArgs& args) {
    cp_prep_args_ = args;
    submit(Op::CpPrepare);
    wait();
}

void Tp2Worker::begin_cp_prefill_chunk(const Tp2CpChunkArgs& args) {
    cp_chunk_args_ = args;
    submit(Op::CpPrefillChunk);
}

void Tp2Worker::begin_prefill_chunk(const Tp2PrefillArgs& args) {
    pf_args_ = args;
    submit(Op::PrefillChunk);
}

void Tp2Worker::begin_first_token_lm_head(int32_t last_row_idx) {
    arg_i32_ = last_row_idx;
    submit(Op::FirstTokenLmHead);
}

void Tp2Worker::begin_step(const Tp2StepArgs& args) {
    step_args_ = args;
    submit(Op::Step);
}

void Tp2Worker::warmup_step(const Tp2StepArgs& args) {
    step_args_ = args;
    submit(Op::WarmupStep);
    wait();
}

void Tp2Worker::begin_batch_step(const Tp2BatchStepArgs& args) {
    bstep_args_ = args;
    submit(Op::BatchStep);
}

void Tp2Worker::begin_batch_verify(const Tp2BatchVerifyArgs& args) {
    bverify_args_ = args;
    submit(Op::BatchVerify);
}

void Tp2Worker::warmup_batch_verify(const Tp2BatchVerifyArgs& args) {
    bverify_args_ = args;
    submit(Op::WarmupBatchVerify);
    wait();
}

void Tp2Worker::thread_main() {
    uint64_t seen = 0;
    while (true) {
        int spins = 0;
        uint64_t cur = job_epoch_.load(std::memory_order_acquire);
        while (cur == seen) {
            if (++spins < 50000) {
                cpu_pause();
            } else {
                std::this_thread::yield();
            }
            cur = job_epoch_.load(std::memory_order_acquire);
        }
        seen = cur;
        const Op op = op_;
        try {
            switch (op) {
                case Op::Init:
                    do_init();
                    break;
                case Op::BindSlot:
                    active_slot_ = arg_i32_;
                    state_       = slots_.at(std::size_t(active_slot_)).get();
                    forward_->set_state(*state_);
                    break;
                case Op::ResetSeq:
                    state_->reset(stream_);
                    break;
                case Op::ResetGraphs:
                    for (auto& sl : step_slots_) {
                        for (auto& bank : sl.graphs) for (auto& g : bank) g.reset();
                    }
                    for (auto& bank : batch_step_graphs_) for (auto& g : bank) g.reset();
                    for (auto& b0 : batch_verify_graphs_) {
                        for (auto& b1 : b0) for (auto& g : b1) g.reset();
                    }
                    break;
                case Op::InitCp2:
                    do_init_cp2();
                    break;
                case Op::CpPrepare:
                    do_cp_prepare();
                    break;
                case Op::CpPrefillChunk:
                    do_cp_prefill_chunk();
                    break;
                case Op::PrefillChunk:
                    do_prefill_chunk();
                    break;
                case Op::FirstTokenLmHead:
                    do_first_token_lm_head();
                    break;
                case Op::Step:
                    do_step();
                    break;
                case Op::WarmupStep:
                    do_warmup_step();
                    break;
                case Op::BatchStep:
                    do_batch_step();
                    break;
                case Op::BatchVerify:
                    do_batch_verify();
                    break;
                case Op::WarmupBatchVerify:
                    do_warmup_batch_verify();
                    break;
                case Op::Shutdown:
                    CUDA_CHECK(cudaSetDevice(init_args_.dev1));
                    if (stream_) CUDA_CHECK(cudaStreamSynchronize(stream_));
                    for (auto& bank : batch_step_graphs_) for (auto& g : bank) g.reset();
                    for (auto& b0 : batch_verify_graphs_) {
                        for (auto& b1 : b0) for (auto& g : b1) g.reset();
                    }
                    batch_dev_ = DeviceBuffer{};
                    batch_views_.reset();
                    step_slots_.clear();
                    forward_.reset();
                    workspace_.reset();
                    slots_.clear();
                    weights_ = ModelWeights{};
                    cublas_.reset();
                    pf_stage_.reset();
                    if (cp_stream_) { cudaStreamSynchronize(cp_stream_); cudaStreamDestroy(cp_stream_); cp_stream_ = nullptr; }
                    if (copy_stream_) { cudaStreamSynchronize(copy_stream_); cudaStreamDestroy(copy_stream_); copy_stream_ = nullptr; }
                    if (cp_attn_done_) { cudaEventDestroy(cp_attn_done_); cp_attn_done_ = nullptr; }
                    if (cp_done_) { cudaEventDestroy(cp_done_); cp_done_ = nullptr; }
                    for (int i = 0; i < 2; ++i) {
                        if (cp_expert_ready_[i]) { cudaEventDestroy(cp_expert_ready_[i]); cp_expert_ready_[i] = nullptr; }
                        if (cp_expert_free_[i]) { cudaEventDestroy(cp_expert_free_[i]); cp_expert_free_[i] = nullptr; }
                    }
                    cp_expert_ring_ = DeviceBuffer{};
                    cp_peer_state_.reset();
                    if (bg_stream_) cudaStreamDestroy(bg_stream_);
                    if (aux_stream_) cudaStreamDestroy(aux_stream_);
                    if (stream_) cudaStreamDestroy(stream_);
                    done_epoch_.store(seen, std::memory_order_release);
                    return;
                case Op::None:
                    break;
            }
        } catch (...) {
            err_ = std::current_exception();
        }
        done_epoch_.store(seen, std::memory_order_release);
    }
}

void Tp2Worker::do_init() {
    CUDA_CHECK(cudaSetDevice(init_args_.dev1));
    {
        const cudaError_t fl_err = cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost);
        if (fl_err != cudaSuccess && fl_err != cudaErrorSetOnActiveProcess) {
            CUDA_CHECK(fl_err);
        } else {
            (void)cudaGetLastError();
        }
    }
    int least_prio = 0, greatest_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&bg_stream_, cudaStreamNonBlocking, least_prio));
    const int aux_prio = std::min(least_prio, greatest_prio + 1);
    CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_prio));

    WeightsOptions wopt = init_args_.wopt;
    wopt.tp_rank        = 1;
    wopt.load_mtp_experts = false;
    weights_            = ModelWeights::load(*init_args_.sf, stream_, wopt);

    bool dp_dflash_on = false;
    if (!init_args_.dflash_dir.empty() && init_args_.rank0_draft_head.codes != nullptr) {
        dflash_weights_ = DFlashWeights::load(init_args_.dflash_dir, stream_,
                                              init_args_.dense_bf16, 512ull << 20);
        weights_.attach_peer_draft_weights(init_args_.rank0_draft_head,
                                           init_args_.rank0_draft_vocab,
                                           init_args_.rank0_lm_head_full, stream_);
        dp_dflash_on = dflash_weights_.loaded();
    }

    StateOptions sopt = init_args_.sopt;
    sopt.has_dflash   = dp_dflash_on;
    sopt.has_dmtp     = false;
    sopt.has_mtp      = false;
    slots_.reserve(std::size_t(init_args_.nslots));
    for (int32_t i = 0; i < init_args_.nslots; ++i) {
        slots_.push_back(std::make_unique<ModelState>(sopt));
    }
    if (init_args_.nslots > 1) {
        slots_.back()->ensure_capacity(std::min<int32_t>(slots_.back()->capacity(), dims::kMaxStepTokens));
        slots_.back()->reset(stream_);
    }
    active_slot_ = 0;
    state_       = slots_[0].get();

    WorkspaceOptions wsopt = init_args_.wsopt;
    wsopt.has_dflash       = dp_dflash_on;
    wsopt.has_dmtp         = false;
    workspace_             = std::make_unique<WorkspaceBuffer>(wsopt);
    comm_->set_peer_ws(init_args_.rank0_mix, workspace_->get().mix, init_args_.rank0_x,
                       workspace_->get().X);
    cublas_                = std::make_unique<kernels::CublasLtContext>();

    if (init_args_.ple_buf0_host) {
        void* d0 = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&d0, init_args_.ple_buf0_host, 0));
        ple_dev_[0] = static_cast<const uint8_t*>(d0);
    }
    if (init_args_.ple_buf1_host) {
        void* d1 = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&d1, init_args_.ple_buf1_host, 0));
        ple_dev_[1] = static_cast<const uint8_t*>(d1);
    }

    pf_stage_ = std::make_unique<PinnedHostBuffer>(
        sizeof(int32_t) * (3 * std::size_t(init_args_.wsopt.max_tokens) + 128));

    ForwardContext ctx;
    ctx.weights            = &weights_;
    ctx.tp2                = &comm_->rank(1);
    ctx.tp2_full_logits_r0 = init_args_.rank0_full_logits;
    ctx.tp2_dflash_topk_ws_r0 = dp_dflash_on ? init_args_.rank0_dflash_topk_ws : nullptr;
    ctx.state              = state_;
    ctx.ws                 = &workspace_->get();
    ctx.ple_rows           = ple_dev_[0];
    ctx.ple_weight_scale   = init_args_.ple_weight_scale;
    ctx.ple_int4           = init_args_.ple_int4;
    ctx.dense_bf16         = init_args_.dense_bf16;
    ctx.fp8_path           = init_args_.fp8_path;
    ctx.cublas             = cublas_.get();
    ctx.bg_stream          = bg_stream_;
    ctx.aux_stream         = aux_stream_;
    ctx.dflash             = dp_dflash_on ? &dflash_weights_ : nullptr;
    forward_               = std::make_unique<Forward>(ctx);

    step_slots_.resize(std::size_t(init_args_.nslots));
    const std::size_t in_sz  = align256(sizeof(StepInDev));
    const std::size_t out_sz = align256(sizeof(StepOutDev));
    for (auto& sl : step_slots_) {
        sl.dev     = DeviceBuffer(in_sz + out_sz);
        auto* base = static_cast<uint8_t*>(sl.dev.p);
        sl.in_dev  = reinterpret_cast<StepInDev*>(base);
        sl.out_dev = reinterpret_cast<StepOutDev*>(base + in_sz);
        CUDA_CHECK(cudaMemsetAsync(sl.dev.p, 0, in_sz + out_sz, stream_));
    }
    if (slots_.size() >= 2) {
        std::vector<const ModelState*> ptrs;
        ptrs.reserve(slots_.size());
        for (const auto& sp : slots_) ptrs.push_back(sp.get());
        batch_views_ = std::make_unique<BatchStateViews>(ptrs);
        const std::size_t bs_sz  = align256(sizeof(BatchStepInDev));
        const std::size_t bv_sz  = align256(sizeof(BatchVerifyInDev));
        const std::size_t cm_sz  = align256(sizeof(int32_t) * kBatchMaxRows * 2);
        const std::size_t one_sz = 256;
        batch_dev_               = DeviceBuffer(bs_sz + bv_sz + cm_sz + one_sz);
        auto* base               = static_cast<uint8_t*>(batch_dev_.p);
        bin_dev_                 = reinterpret_cast<BatchStepInDev*>(base);
        bvin_dev_                = reinterpret_cast<BatchVerifyInDev*>(base + bs_sz);
        bcommitted_r1_           = reinterpret_cast<int32_t*>(base + bs_sz + bv_sz);
        one_dev_                 = reinterpret_cast<int32_t*>(base + bs_sz + bv_sz + cm_sz);
        CUDA_CHECK(cudaMemsetAsync(batch_dev_.p, 0, bs_sz + bv_sz + cm_sz + one_sz, stream_));
        const int32_t one_val = 1;
        CUDA_CHECK(cudaMemcpyAsync(one_dev_, &one_val, sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream_));
        if (dp_dflash_on) {
            dflash_dev_r1_ = DeviceBuffer(dflash_batch_scratch_bytes());
            dflash_dev_r1_.fill(0);
            dflash_batch_scratch_carve(dflash_dev_r1_.p, dscratch_r1_);
        }
    }
    for (auto& sp : slots_) sp->reset(stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    spdlog::info("[TP2 rank 1] ready on GPU {}: dense {:.2f} GiB, NVFP4 experts {:.2f} GiB{}",
                 init_args_.dev1, double(weights_.dense_vram_bytes()) / double(1ULL << 30),
                 double(weights_.experts_vram_bytes()) / double(1ULL << 30),
                 dp_dflash_on ? ", DP2-DFlash2 ON" : "");
}

void Tp2Worker::do_init_cp2() {
    if (cp2_ready_ || cp_r0_weights_ == nullptr) return;
    CUDA_CHECK(cudaSetDevice(init_args_.dev1));
    int least_prio = 0, greatest_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&cp_stream_, cudaStreamNonBlocking, greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&copy_stream_, cudaStreamNonBlocking, least_prio));
    CUDA_CHECK(cudaEventCreateWithFlags(&cp_attn_done_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&cp_done_, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&cp_expert_ready_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&cp_expert_free_[i], cudaEventDisableTiming));
    }
    StateOptions sopt = init_args_.sopt;
    sopt.has_mtp      = false;
    sopt.has_dflash   = false;
    sopt.has_dmtp     = false;
    cp_peer_state_    = std::make_unique<ModelState>(sopt);
    cp_expert_ring_   = DeviceBuffer(2 * ModelWeights::expert_layer_bytes());
    weights_.init_cp_peer_dense(*cp_r0_weights_, stream_);
    cp2_ready_ = true;
}

void Tp2Worker::do_cp_prepare() {
    CUDA_CHECK(cudaSetDevice(init_args_.dev1));
    const auto& a = cp_prep_args_;
    state_->ensure_capacity(a.needed_tokens);
    cp_peer_state_->ensure_capacity(a.needed_tokens);
    if (a.p0 == 0) {
        cp_peer_state_->reset(stream_);
    } else if (a.r0_cp_st != nullptr) {
        // Copy GPU 1's active_state [0..p0) into GPU 0's cp_peer_state.
        const std::size_t rec_b  = kernels::gdn_dims::kRecurrentLayerElems * sizeof(kernels::GdnStateScalar);
        const std::size_t conv_b = kernels::gdn_dims::kConvLayerElems * sizeof(__nv_bfloat16);
        for (int gi = 0; gi < dims::kGdnLayers; ++gi) {
            CUDA_CHECK(cudaMemcpyAsync(a.r0_cp_st->gdn_recurrent(gi, 0), state_->gdn_recurrent(gi, 0),
                                       rec_b, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(a.r0_cp_st->gdn_conv(gi, 0), state_->gdn_conv(gi, 0),
                                       conv_b, cudaMemcpyDeviceToDevice, stream_));
        }
        const int32_t npages = (a.p0 + kernels::kQsaKvPageTokens - 1) / kernels::kQsaKvPageTokens;
        for (int qi = 0; qi < dims::kQsaLayers; ++qi) {
            const auto& s_q = state_->qsa(qi);
            const auto& d_q = a.r0_cp_st->qsa(qi);
            const auto planes = kernels::qsa_kv_planes(s_q.kv.format, s_q.kv.capacity_tokens);
            const void* sp[4] = {s_q.kv.k, s_q.kv.k_scale, s_q.kv.v, s_q.kv.v_scale};
            void* dp[4]       = {d_q.kv.k, d_q.kv.k_scale, d_q.kv.v, d_q.kv.v_scale};
            if (s_q.kv.format == kernels::QsaKvFormat::BF16) {
                sp[1] = s_q.kv.v; dp[1] = d_q.kv.v; sp[2] = nullptr; dp[2] = nullptr; sp[3] = nullptr; dp[3] = nullptr;
            }
            const std::size_t cap = static_cast<std::size_t>(s_q.kv.capacity_tokens);
            for (int pi = 0; pi < 4; ++pi) {
                if (planes[pi].bytes == 0 || sp[pi] == nullptr || dp[pi] == nullptr) continue;
                const std::size_t bpt = planes[pi].bytes / cap;
                const std::size_t len = std::min(planes[pi].bytes, std::size_t(npages) * kernels::kQsaKvPageTokens * bpt);
                CUDA_CHECK(cudaMemcpyAsync(dp[pi], sp[pi], len, cudaMemcpyDeviceToDevice, stream_));
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Tp2Worker::do_cp_prefill_chunk() {
    CUDA_CHECK(cudaSetDevice(init_args_.dev1));
    const auto& a = cp_chunk_args_;
    Workspace& w  = workspace_->get();
    auto* stage   = static_cast<int32_t*>(pf_stage_->data());
    int32_t* pos  = stage + a.T;
    std::memcpy(stage, a.tokens, sizeof(int32_t) * std::size_t(a.T));
    for (int32_t i = 0; i < a.T; ++i) pos[i] = a.p0 + i;
    CUDA_CHECK(cudaMemcpyAsync(w.tokens, stage, sizeof(int32_t) * std::size_t(a.T),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(w.positions, pos, sizeof(int32_t) * std::size_t(a.T),
                               cudaMemcpyHostToDevice, stream_));
    StepIo io;
    io.T             = a.T;
    io.tokens        = w.tokens;
    io.positions     = w.positions;
    io.pass          = Pass::Prefill;
    io.last_position = a.p0 + a.T - 1;
    io.ple_prev1     = a.ple_prev1;
    io.ple_prev2     = a.ple_prev2;
    io.ple_rows      = ple_dev_[a.ple_slot];
    if (a.rope_delta != 0) {
        int32_t* d = pos + a.T;
        d[0] = a.rope_delta;
        CUDA_CHECK(cudaMemcpyAsync(w.mrope_pos, d, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        io.rope_delta_dev = w.mrope_pos;
    }
    Forward::Cp2RunContext cp;
    cp.st_self         = state_;
    cp.st_peer         = cp_peer_state_.get();
    cp.peer_active     = a.r0_active;
    cp.peer_cp         = a.r0_cp;
    cp.chunk_idx       = a.chunk_idx;
    cp.num_chunks      = a.num_chunks;
    cp.p0              = a.p0;
    cp.cp_epoch        = a.cp_epoch;
    cp.cp_stream       = cp_stream_;
    cp.copy_stream     = copy_stream_;
    auto* rbase        = static_cast<std::uint8_t*>(cp_expert_ring_.p);
    cp.expert_ring[0]  = rbase;
    cp.expert_ring[1]  = rbase + ModelWeights::expert_layer_bytes();
    cp.attn_done       = cp_attn_done_;
    cp.expert_ready[0] = cp_expert_ready_[0];
    cp.expert_ready[1] = cp_expert_ready_[1];
    cp.expert_free[0]  = cp_expert_free_[0];
    cp.expert_free[1]  = cp_expert_free_[1];
    cp.cp_done         = cp_done_;

    forward_->embed(io, stream_);
    forward_->all_layers_cp2(io, cp, stream_);
    if (a.chunk_idx + 1 == a.num_chunks) {
        // Final chunk handover: DFlash2 ring + x_last (row 0 on both GPUs).
        if (dflash_weights_.loaded()) {
            forward_->dflash_context_materialize(a.T, nullptr, nullptr, a.p0, stream_);
            if (a.r0_active != nullptr && a.r0_active->dflash_ring_base() != nullptr &&
                state_->dflash_ring_base() != nullptr && state_->dflash_ring_bytes() > 0) {
                CUDA_CHECK(cudaMemcpyAsync(a.r0_active->dflash_ring_base(),
                                           state_->dflash_ring_base(),
                                           state_->dflash_ring_bytes(),
                                           cudaMemcpyDeviceToDevice, stream_));
            }
        }
        const float* x_last = w.X + std::size_t(a.T - 1) * dims::kStreamHidden;
        const std::size_t x_row_b = std::size_t(dims::kStreamHidden) * sizeof(float);
        if (a.r0_x != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(a.r0_x, x_last, x_row_b, cudaMemcpyDeviceToDevice, stream_));
        }
        if (a.T > 1) {
            CUDA_CHECK(cudaMemcpyAsync(w.X, x_last, x_row_b, cudaMemcpyDeviceToDevice, stream_));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Tp2Worker::do_prefill_chunk() {
    const auto& a = pf_args_;
    Workspace& w  = workspace_->get();
    if (a.p0 > 0) {
        kernels::gdn_flush_pending(state_->gdn_pool(0), state_->gdn_records(0), 0, stream_, 0,
                                   dims::kGdnLayers);
    }
    state_->ensure_capacity(std::min(state_->capacity(), a.p0 + a.T));

    auto* stage = static_cast<int32_t*>(pf_stage_->data());
    std::memcpy(stage, a.tokens, sizeof(int32_t) * std::size_t(a.T));
    int32_t* pos = stage + a.T;
    for (int32_t t = 0; t < a.T; ++t) pos[t] = a.p0 + t;
    CUDA_CHECK(cudaMemcpyAsync(w.tokens, stage, sizeof(int32_t) * std::size_t(a.T),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(w.positions, pos, sizeof(int32_t) * std::size_t(a.T),
                               cudaMemcpyHostToDevice, stream_));

    StepIo io;
    io.T             = a.T;
    io.tokens        = w.tokens;
    io.positions     = w.positions;
    io.pass          = Pass::Prefill;
    io.x_gather      = static_cast<XGatherMode>(a.x_gather);
    io.last_position = a.p0 + a.T - 1;
    io.ple_prev1     = a.ple_prev1;
    io.ple_prev2     = a.ple_prev2;
    io.ple_rows      = ple_dev_[a.ple_slot];
    if (a.ple_ready_host != nullptr && a.ple_expected_host != nullptr) {
        void* rf = nullptr;
        void* ef = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&rf, const_cast<void*>(a.ple_ready_host), 0));
        CUDA_CHECK(cudaHostGetDevicePointer(&ef, const_cast<void*>(a.ple_expected_host), 0));
        io.ple_ready_flag   = static_cast<const uint32_t*>(rf);
        io.ple_expected_seq = static_cast<const uint32_t*>(ef);
    }
    if (a.rope_delta != 0) {
        int32_t* d = pos + a.T;
        d[0] = a.rope_delta;
        CUDA_CHECK(cudaMemcpyAsync(w.mrope_pos, d, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        io.rope_delta_dev = w.mrope_pos;
    }

    forward_->embed(io, stream_);
    forward_->all_layers(io, stream_);
    if (dflash_weights_.loaded() && !a.skip_swa) {
        forward_->dflash_context_materialize(a.T, nullptr, nullptr, a.p0, stream_);
    }
    if (a.need_final_mix) {
        forward_->final_mixer(weights_.mixer(), w.X, a.T, w.mix, stream_);
        if (a.on_logits_rows > 0) {
            for (int32_t r0 = 0; r0 < a.T; r0 += a.logit_rows_step) {
                const int32_t rows = std::min(a.logit_rows_step, a.T - r0);
                kernels::tp2_begin_step(comm_->rank(1), stream_);
                forward_->lm_head(w.mix + std::size_t(r0) * dims::kHidden, rows, w.logits, stream_);
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Tp2Worker::do_first_token_lm_head() {
    Workspace& w        = workspace_->get();
    const float* x_last = w.X + std::size_t(arg_i32_) * dims::kStreamHidden;
    kernels::tp2_begin_step(comm_->rank(1), stream_);
    forward_->final_mixer(weights_.mixer(), x_last, 1, w.mix, stream_);
    forward_->lm_head(w.mix, 1, w.logits, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Tp2Worker::enqueue_step_r1(int32_t T, bool async_ple, bool sharded_greedy, bool is_tree,
                                bool draft, bool dflash_use_draft_head,
                                const StepInDev* in_mapped_r1, const uint32_t* ple_ready_mapped_r1) {
    PeerStepSlot& sl = step_slots_[std::size_t(active_slot_)];
    Workspace& ws    = workspace_->get();
    step_copy(sl.in_dev, in_mapped_r1, sizeof(StepInDev), stream_);
    StepIo io;
    io.T               = T;
    io.tokens          = sl.in_dev->tokens;
    io.positions       = sl.in_dev->positions;
    io.pass            = T == 1 ? Pass::Decode : Pass::Verify;
    io.ple_history_dev = sl.in_dev->ple_history;
    if (async_ple && ple_ready_mapped_r1 != nullptr) {
        io.ple_ready_flag   = ple_ready_mapped_r1;
        io.ple_expected_seq = &sl.in_dev->ple_seq;
    }
    io.rope_delta_dev = &sl.in_dev->rope_delta;
    if (is_tree) {
        io.tree_parent      = sl.in_dev->tree_parent;
        io.tree_depth       = sl.in_dev->tree_depth;
        io.tree_anc         = sl.in_dev->tree_anc;
        io.tree_branch_mask = &sl.in_dev->tree_branch_mask;
    }

    forward_->embed(io, stream_);
    cudaStream_t df_bg = nullptr;
    if (dflash_weights_.loaded() && !init_args_.dense_bf16 && T <= dims::kMaxGraphWidth) {
        forward_->all_layers(io, stream_, [&](int32_t l) {
            if (!df_bg && dflash_weights_.tap_slot_for_layer(l) == kernels::kDflashNumTaps - 1) {
                df_bg = forward_->fork_background(stream_);
                if (df_bg) forward_->dflash_context_proj(T, df_bg);
            }
        });
        if (!df_bg) {
            df_bg = forward_->fork_background(stream_);
            if (df_bg) forward_->dflash_context_proj(T, df_bg);
        }
    } else {
        forward_->all_layers(io, stream_);
    }
    forward_->final_mixer(weights_.mixer(), ws.X, T, ws.mix, stream_);
    if (sharded_greedy) {
        const auto& comm = comm_->rank(1);
        if (forward_->lm_head_q4_active(T)) {
            forward_->lm_head_local_head4r(ws.mix, T, comm.argmax_keys_self, stream_);
            kernels::tp2_sharded_argmax_keys_reduce(comm, /*flag_idx=*/80, T, dims::kLocalVocab,
                                                    nullptr, stream_);
        } else {
            forward_->lm_head_local(ws.mix, T, ws.logits_half, stream_);
            kernels::tp2_sharded_argmax_reduce(comm, /*flag_idx=*/80, T, dims::kLocalVocab,
                                               ws.logits_half, nullptr, stream_);
        }
    } else {
        forward_->lm_head(ws.mix, T, ws.logits, stream_);
    }
    const bool shard_df = draft && forward_->dflash_tp2_shard_active();
    if (T == 1) {
        if (shard_df) {
            kernels::tp2_bcast_i32(comm_->rank(1), /*flag_idx=*/81, 1, nullptr,
                                   &sl.out_dev->anchor, stream_);
        }
        step_clear_gdn_pending(state_->gdn_records(0).pending, stream_);
        if (dflash_weights_.loaded()) {
            if (df_bg) forward_->join_background(stream_);
            if (df_bg) {
                forward_->dflash_context_kv_write_all(T, &sl.in_dev->positions[0], one_dev_, 0,
                                                      stream_);
            } else {
                forward_->dflash_context_materialize(T, &sl.in_dev->positions[0], one_dev_, 0,
                                                     stream_);
            }
            if (shard_df) {
                forward_->dflash_draft_block_r1(&sl.out_dev->anchor, &sl.in_dev->positions[0],
                                                one_dev_, dflash_use_draft_head, stream_);
            }
        }
    } else if (is_tree) {
        kernels::tp2_bcast_i32(comm_->rank(1), /*flag_idx=*/81, 6, nullptr,
                               sl.out_dev->bcast_commit, stream_);
        const int32_t* n_commit_ptr = &sl.out_dev->bcast_commit[0];
        const int8_t* win_nodes_ptr = reinterpret_cast<const int8_t*>(&sl.out_dev->bcast_commit[1]);
        const int32_t* anchor_ptr   = &sl.out_dev->bcast_commit[5];
        if (df_bg) forward_->join_background(stream_);
        step_record_gdn_pending(sl.out_dev, state_->gdn_records(0).pending, stream_, true);
        kernels::ple_fold(state_->ple_conv_state(), ws.c_record, n_commit_ptr, T, stream_,
                          win_nodes_ptr);
        forward_->qsa_tree_commit(&sl.in_dev->positions[0], n_commit_ptr, win_nodes_ptr,
                                  &sl.in_dev->rope_delta, stream_);
        if (dflash_weights_.loaded()) {
            if (df_bg) {
                forward_->dflash_context_kv_write_all(T, &sl.in_dev->positions[0], n_commit_ptr, 0,
                                                      stream_, win_nodes_ptr);
            } else {
                forward_->dflash_context_materialize(T, &sl.in_dev->positions[0], n_commit_ptr, 0,
                                                     stream_);
            }
            if (shard_df) {
                forward_->dflash_draft_block_r1(anchor_ptr, &sl.in_dev->positions[0], n_commit_ptr,
                                                dflash_use_draft_head, stream_);
            }
        }
    } else {
        kernels::tp2_bcast_i32(comm_->rank(1), /*flag_idx=*/81, 3, nullptr,
                               &sl.out_dev->licensed_count, stream_);
        if (df_bg) forward_->join_background(stream_);
        step_record_gdn_pending(sl.out_dev, state_->gdn_records(0).pending, stream_, false);
        kernels::ple_fold(state_->ple_conv_state(), ws.c_record, &sl.out_dev->licensed_count, T,
                          stream_);
        if (dflash_weights_.loaded()) {
            if (df_bg) {
                forward_->dflash_context_kv_write_all(T, &sl.in_dev->positions[0],
                                                      &sl.out_dev->licensed_count, 0, stream_);
            } else {
                forward_->dflash_context_materialize(T, &sl.in_dev->positions[0],
                                                     &sl.out_dev->licensed_count, 0, stream_);
            }
            if (shard_df) {
                forward_->dflash_draft_block_r1(&sl.out_dev->anchor, &sl.in_dev->positions[0],
                                                &sl.out_dev->licensed_count, dflash_use_draft_head,
                                                stream_);
            }
        }
    }
}

void Tp2Worker::do_step() {
    const auto& a = step_args_;
    if (a.slot != active_slot_) {
        active_slot_ = a.slot;
        state_       = slots_.at(std::size_t(active_slot_)).get();
        forward_->set_state(*state_);
    }
    if (a.ensure_cap > 0) {
        state_->ensure_capacity(std::min(state_->capacity(), a.ensure_cap));
    }
    void* in_dev_alias = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&in_dev_alias, const_cast<void*>(a.in_host_ptr), 0));
    const auto* in_mapped_r1 = static_cast<const StepInDev*>(in_dev_alias);

    const uint32_t* ple_ready_r1 = nullptr;
    if (a.ple_ready_host != nullptr) {
        const auto off = static_cast<const unsigned char*>(a.ple_ready_host) -
                         static_cast<const unsigned char*>(a.in_host_ptr);
        ple_ready_r1 = reinterpret_cast<const uint32_t*>(
            static_cast<const unsigned char*>(in_dev_alias) + off);
    }

    PeerStepSlot& sl = step_slots_[std::size_t(active_slot_)];
    if (sl.captured_in_host != a.in_host_ptr) {
        for (auto& bank : sl.graphs) for (auto& g : bank) g.reset();
        sl.captured_in_host = a.in_host_ptr;
    }

    const std::size_t gbank = a.is_tree ? 2u : (a.sharded_greedy ? 1u : 0u);
    auto& graph = sl.graphs[gbank][std::size_t(a.T)];
    if (a.use_graph) {
        auto it = std::find(step_graph_lru_.begin(), step_graph_lru_.end(), active_slot_);
        if (it != step_graph_lru_.end()) {
            step_graph_lru_.erase(it);
        } else {
            while (step_graph_lru_.size() >= 8) {
                const int32_t evict = step_graph_lru_.front();
                step_graph_lru_.erase(step_graph_lru_.begin());
                for (auto& bank : step_slots_[static_cast<std::size_t>(evict)].graphs) {
                    for (auto& g : bank) g.reset();
                }
            }
        }
        step_graph_lru_.push_back(active_slot_);
    }
    if (a.use_graph && !graph) {
        DecodeGraphDefinition def;
        def.capture(stream_, [&] { enqueue_step_r1(a.T, a.async_ple, a.sharded_greedy, a.is_tree, a.draft, a.dflash_use_draft_head, in_mapped_r1, ple_ready_r1); });
        graph = std::make_unique<DecodeGraphExecutable>();
        graph->instantiate(def);
        graph->upload(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    if (a.use_graph) {
        graph->launch(stream_);
    } else {
        enqueue_step_r1(a.T, a.async_ple, a.sharded_greedy, a.is_tree, a.draft, a.dflash_use_draft_head, in_mapped_r1, ple_ready_r1);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Tp2Worker::do_warmup_step() {
    const auto& a = step_args_;
    if (a.slot != active_slot_) {
        active_slot_ = a.slot;
        state_       = slots_.at(std::size_t(active_slot_)).get();
        forward_->set_state(*state_);
    }
    void* in_dev_alias = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&in_dev_alias, const_cast<void*>(a.in_host_ptr), 0));
    const auto* in_mapped_r1 = static_cast<const StepInDev*>(in_dev_alias);
    const uint32_t* ple_ready_r1 = nullptr;
    if (a.ple_ready_host != nullptr) {
        const auto off = static_cast<const unsigned char*>(a.ple_ready_host) -
                         static_cast<const unsigned char*>(a.in_host_ptr);
        ple_ready_r1 = reinterpret_cast<const uint32_t*>(
            static_cast<const unsigned char*>(in_dev_alias) + off);
    }
    PeerStepSlot& sl = step_slots_[std::size_t(active_slot_)];
    if (sl.captured_in_host != a.in_host_ptr) {
        for (auto& bank : sl.graphs) for (auto& g : bank) g.reset();
        sl.captured_in_host = a.in_host_ptr;
    }
    if (std::find(step_graph_lru_.begin(), step_graph_lru_.end(), active_slot_) == step_graph_lru_.end()) {
        step_graph_lru_.push_back(active_slot_);
    }
    const std::size_t gbank = a.is_tree ? 2u : (a.sharded_greedy ? 1u : 0u);
    auto& graph = sl.graphs[gbank][std::size_t(a.T)];
    if (!graph) {
        DecodeGraphDefinition def;
        def.capture(stream_, [&] { enqueue_step_r1(a.T, a.async_ple, a.sharded_greedy, a.is_tree, a.draft, a.dflash_use_draft_head, in_mapped_r1, ple_ready_r1); });
        graph = std::make_unique<DecodeGraphExecutable>();
        graph->instantiate(def);
        graph->upload(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

void Tp2Worker::enqueue_batch_step_r1(int32_t B, bool async_ple, bool sharded_greedy,
                                      const BatchStepInDev* in_mapped_r1,
                                      const uint32_t* ple_ready_mapped_r1) {
    Workspace& ws = workspace_->get();
    step_copy(bin_dev_, in_mapped_r1, sizeof(BatchStepInDev), stream_);
    BatchStepIo bio;
    bio.seqs          = bin_dev_->seqs;
    bio.row_positions = bin_dev_->positions;
    bio.ple_history   = &bin_dev_->ple_history[0][0];
    bio.views         = batch_views_.get();
    bio.B             = B;
    bio.W             = 1;
    StepIo io;
    io.T         = B;
    io.tokens    = bin_dev_->tokens;
    io.positions = bin_dev_->positions;
    io.pass      = Pass::Decode;
    io.batch     = &bio;
    if (async_ple && ple_ready_mapped_r1 != nullptr) {
        io.ple_ready_flag   = ple_ready_mapped_r1;
        io.ple_expected_seq = &bin_dev_->ple_seq;
    }
    forward_->embed(io, stream_);
    forward_->all_layers(io, stream_);
    forward_->final_mixer(weights_.mixer(), ws.X, B, ws.mix, stream_, /*batched=*/true);
    if (sharded_greedy) {
        const auto& comm = comm_->rank(1);
        if (forward_->lm_head_q4_active(B)) {
            forward_->lm_head_local_head4r(ws.mix, B, comm.argmax_keys_self, stream_);
            kernels::tp2_sharded_argmax_keys_reduce(comm, /*flag_idx=*/80, B, dims::kLocalVocab,
                                                    nullptr, stream_);
        } else {
            forward_->lm_head_local(ws.mix, B, ws.logits_half, stream_, /*batched=*/true);
            kernels::tp2_sharded_argmax_reduce(comm, /*flag_idx=*/80, B, dims::kLocalVocab,
                                               ws.logits_half, nullptr, stream_);
        }
    } else {
        forward_->lm_head(ws.mix, B, ws.logits, stream_, /*batched=*/true);
    }
    for (int32_t p = 0; p < batch_views_->num_loop_passes(); ++p) {
        kernels::gdn_pending_clear_batched(batch_views_->gdn(p), bin_dev_->seqs, B, stream_);
    }
}

void Tp2Worker::do_batch_step() {
    const auto& a = bstep_args_;
    for (int32_t b = 0; b < a.B; ++b) {
        ModelState* st = slots_.at(std::size_t(a.slots[b])).get();
        if (a.ensure_caps[b] > 0) {
            st->ensure_capacity(std::min(st->capacity(), a.ensure_caps[b]));
        }
    }
    void* in_dev_alias = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&in_dev_alias, const_cast<void*>(a.in_host_ptr), 0));
    const auto* in_mapped_r1 = static_cast<const BatchStepInDev*>(in_dev_alias);
    const uint32_t* ple_ready_r1 = nullptr;
    if (a.ple_ready_host != nullptr) {
        void* fl_alias = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&fl_alias, const_cast<void*>(a.ple_ready_host), 0));
        ple_ready_r1 = static_cast<const uint32_t*>(fl_alias);
    }
    if (captured_bin_host_ != a.in_host_ptr) {
        for (auto& bank : batch_step_graphs_) for (auto& g : bank) g.reset();
        captured_bin_host_ = a.in_host_ptr;
    }
    auto& graph = batch_step_graphs_[a.sharded_greedy ? 1u : 0u][std::size_t(a.B)];
    if (a.use_graph && !graph) {
        DecodeGraphDefinition def;
        def.capture(stream_, [&] {
            enqueue_batch_step_r1(a.B, a.async_ple, a.sharded_greedy, in_mapped_r1, ple_ready_r1);
        });
        graph = std::make_unique<DecodeGraphExecutable>();
        graph->instantiate(def);
        graph->upload(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    if (a.use_graph) {
        graph->launch(stream_);
    } else {
        enqueue_batch_step_r1(a.B, a.async_ple, a.sharded_greedy, in_mapped_r1, ple_ready_r1);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Tp2Worker::enqueue_batch_verify_r1(int32_t B, int32_t W, bool async_ple, bool sharded_greedy,
                                        bool prefill_only, bool dp_dflash,
                                        const BatchVerifyInDev* vin_mapped_r1,
                                        const uint32_t* vple_ready_mapped_r1,
                                        const int32_t* r0_supp_dev, BatchVerifyOutDev* r0_vout_dev,
                                        kernels::DraftDistribution* r0_dists_local,
                                        const kernels::SamplingConfig* r0_cfg_local) {
    Workspace& ws      = workspace_->get();
    const int32_t rows = B * W;
    step_copy(bvin_dev_, vin_mapped_r1, sizeof(BatchVerifyInDev), stream_);
    BatchStepIo bio;
    bio.seqs          = bvin_dev_->seqs;
    bio.row_positions = bvin_dev_->positions;
    bio.ple_history   = &bvin_dev_->ple_history[0][0];
    bio.views         = batch_views_.get();
    bio.B             = B;
    bio.W             = W;
    StepIo io;
    io.T         = rows;
    io.tokens    = bvin_dev_->tokens;
    io.positions = bvin_dev_->positions;
    io.pass      = (prefill_only || W > 1) ? Pass::Verify : Pass::Decode;
    io.batch     = &bio;
    if (prefill_only) io.x_gather = XGatherMode::None;
    if (async_ple && vple_ready_mapped_r1 != nullptr) {
        io.ple_ready_flag   = vple_ready_mapped_r1;
        io.ple_expected_seq = &bvin_dev_->ple_seq;
    }
    forward_->embed(io, stream_);
    const bool track_df = dflash_weights_.loaded();
    bool df_proj        = false;
    cudaStream_t df_bg  = nullptr;
    if (track_df) {
        forward_->all_layers(io, stream_, [&](int32_t l) {
            if (!df_proj && dflash_weights_.tap_slot_for_layer(l) == kernels::kDflashNumTaps - 1) {
                df_proj = true;
                df_bg   = forward_->fork_background(stream_);
                forward_->dflash_context_proj(rows, df_bg ? df_bg : stream_, /*batched=*/true);
            }
        });
        if (!df_proj) forward_->dflash_context_proj(rows, stream_, /*batched=*/true);
    } else {
        forward_->all_layers(io, stream_);
    }
    if (prefill_only) {
        if (df_bg) forward_->join_background(stream_);
        const cudaStream_t bg     = track_df ? forward_->fork_background(stream_) : nullptr;
        const cudaStream_t fold_s = bg ? bg : stream_;
        for (int32_t p = 0; p < batch_views_->num_loop_passes(); ++p) {
            kernels::gdn_pending_record_batched(batch_views_->gdn(p), bvin_dev_->seqs, B,
                                                bvin_dev_->k, /*count_stride=*/1, fold_s);
        }
        kernels::ple_fold_batched(batch_views_->ple(), bvin_dev_->seqs, ws.c_record, bvin_dev_->k,
                                  /*count_stride=*/1, B, W, fold_s);
        if (track_df) {
            forward_->dflash_context_kv_write_all_batched(bio, bvin_dev_->k, /*stride=*/1, stream_);
            if (bg) forward_->join_background(stream_);
        }
        return;
    }
    forward_->final_mixer(weights_.mixer(), ws.X, rows, ws.mix, stream_, /*batched=*/true);
    if (sharded_greedy) {
        const auto& comm = comm_->rank(1);
        if (forward_->lm_head_q4_active(rows)) {
            forward_->lm_head_local_head4r(ws.mix, rows, comm.argmax_keys_self, stream_);
            kernels::tp2_sharded_argmax_keys_reduce(comm, /*flag_idx=*/80, rows, dims::kLocalVocab,
                                                    nullptr, stream_);
        } else if (rows >= 17 && rows <= 256 && (weights_.lm_head().bf16 == nullptr)) {
            kernels::tp2_sharded_argmax_keys_init(comm, rows, stream_);
            forward_->lm_head_local_argmax(ws.mix, rows, comm.argmax_keys_self, stream_, /*batched=*/true);
            kernels::tp2_sharded_argmax_keys_reduce(comm, /*flag_idx=*/80, rows, dims::kLocalVocab,
                                                    nullptr, stream_);
        } else {
            forward_->lm_head_local(ws.mix, rows, ws.logits_half, stream_, /*batched=*/true);
            kernels::tp2_sharded_argmax_reduce(comm, /*flag_idx=*/80, rows, dims::kLocalVocab,
                                               ws.logits_half, nullptr, stream_);
        }
    } else {
        forward_->lm_head(ws.mix, rows, ws.logits, stream_, /*batched=*/true);
    }
    const bool run_dp_df =
        dp_dflash && track_df && (W > 1) && (B >= 4) && (r0_vout_dev != nullptr) &&
        (r0_dists_local != nullptr) && (r0_cfg_local != nullptr) && (r0_supp_dev != nullptr);
    if (W == 1) {
        if (df_bg) forward_->join_background(stream_);
        for (int32_t p = 0; p < batch_views_->num_loop_passes(); ++p) {
            kernels::gdn_pending_clear_batched(batch_views_->gdn(p), bvin_dev_->seqs, B, stream_);
        }
        if (track_df) {
            constexpr int32_t kSeqStride = static_cast<int32_t>(sizeof(kernels::BatchSeq) / sizeof(int32_t));
            forward_->dflash_context_kv_write_all_batched(bio, &bvin_dev_->seqs[0].valid,
                                                          kSeqStride, stream_);
        }
    } else {
        const int32_t bcast_words = run_dp_df ? (2 * B) : B;
        kernels::tp2_bcast_i32(comm_->rank(1), /*flag_idx=*/81, bcast_words, nullptr,
                               bcommitted_r1_, stream_);
        if (df_bg) forward_->join_background(stream_);
        const cudaStream_t bg     = track_df ? forward_->fork_background(stream_) : nullptr;
        const cudaStream_t fold_s = bg ? bg : stream_;
        for (int32_t p = 0; p < batch_views_->num_loop_passes(); ++p) {
            kernels::gdn_pending_record_batched(batch_views_->gdn(p), bvin_dev_->seqs, B,
                                                bcommitted_r1_, /*n_commit_stride=*/1, fold_s);
        }
        kernels::ple_fold_batched(batch_views_->ple(), bvin_dev_->seqs, ws.c_record, bcommitted_r1_,
                                  /*n_commit_stride=*/1, B, W, fold_s);
        if (track_df) {
            forward_->dflash_context_kv_write_all_batched(bio, bcommitted_r1_, /*stride=*/1,
                                                          stream_);
            if (run_dp_df) {
                constexpr int32_t kSuppStride = 4 + kernels::kDflashMaxSupplement;
                const int32_t B0              = B / 2;
                const int32_t B1              = B - B0;
                BatchStepIo bio1              = bio;
                bio1.seqs                     = bvin_dev_->seqs + B0;
                bio1.B                        = B1;
                DflashBatchDraft d1           = dscratch_r1_;
                d1.anchor                     = bcommitted_r1_ + B + B0;
                d1.anchor_stride              = 1;
                d1.pos0                       = bvin_dev_->positions + B0 * W;
                d1.pos0_stride                = W;
                d1.add_count                  = bcommitted_r1_ + B0;
                d1.add_stride                 = 1;
                d1.seq                        = bvin_dev_->draft_seq + B0;
                d1.cfg                        = r0_cfg_local + B0;
                d1.drafts                     = r0_vout_dev->out[B0].mtp_drafts;
                d1.drafts_stride              = kStepOutStride;
                d1.dists                      = r0_dists_local + std::size_t(B0) * kernels::kDflashDraftSlots;
                d1.supp_ids                   = r0_supp_dev + std::size_t(B0) * kSuppStride + 4;
                d1.supp_count                 = r0_supp_dev + std::size_t(B0) * kSuppStride;
                d1.supp_stride                = kSuppStride;
                d1.draft_slots                = std::clamp(W - 1, 1, kernels::kDflashDraftSlots);
                forward_->dflash_draft_block_batched(bio1, d1, stream_);
                kernels::tp2_barrier(comm_->rank(1), /*flag_idx=*/82, stream_);
            }
            if (bg) forward_->join_background(stream_);
        }
    }
}

void Tp2Worker::do_batch_verify() {
    const auto& a = bverify_args_;
    for (int32_t b = 0; b < a.B; ++b) {
        ModelState* st = slots_.at(std::size_t(a.slots[b])).get();
        if (a.ensure_caps[b] > 0) {
            st->ensure_capacity(std::min(st->capacity(), a.ensure_caps[b]));
        }
    }
    if (captured_bvin_host_ != a.vin_host_ptr) {
        for (auto& b0 : batch_verify_graphs_) {
            for (auto& b1 : b0) for (auto& g : b1) g.reset();
        }
        void* vin_dev_alias = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&vin_dev_alias, const_cast<void*>(a.vin_host_ptr), 0));
        cached_bvin_dev_    = static_cast<const BatchVerifyInDev*>(vin_dev_alias);
        captured_bvin_host_ = a.vin_host_ptr;
    }
    const auto* vin_mapped_r1 = cached_bvin_dev_;
    const uint32_t* vple_ready_r1 = nullptr;
    if (a.vple_ready_host != nullptr) {
        if (cached_vple_ready_host_ != a.vple_ready_host) {
            void* fl_alias = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&fl_alias, const_cast<void*>(a.vple_ready_host), 0));
            cached_vple_ready_dev_  = static_cast<const uint32_t*>(fl_alias);
            cached_vple_ready_host_ = a.vple_ready_host;
        }
        vple_ready_r1 = cached_vple_ready_dev_;
    }
    const std::size_t bank = a.prefill_only ? 2u : (a.sharded_greedy ? 1u : 0u);
    auto& graph            = batch_verify_graphs_[bank][std::size_t(a.B)][std::size_t(a.W)];
    if (a.use_graph && !graph) {
        DecodeGraphDefinition def;
        def.capture(stream_, [&] {
            enqueue_batch_verify_r1(a.B, a.W, a.async_ple, a.sharded_greedy, a.prefill_only,
                                    a.dp_dflash, vin_mapped_r1, vple_ready_r1, a.r0_supp_dev,
                                    a.r0_vout_dev, a.r0_dists_local, a.r0_cfg_local);
        });
        graph = std::make_unique<DecodeGraphExecutable>();
        graph->instantiate(def);
        graph->upload(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    if (a.use_graph) {
        graph->launch(stream_);
    } else {
        enqueue_batch_verify_r1(a.B, a.W, a.async_ple, a.sharded_greedy, a.prefill_only,
                                a.dp_dflash, vin_mapped_r1, vple_ready_r1, a.r0_supp_dev,
                                a.r0_vout_dev, a.r0_dists_local, a.r0_cfg_local);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Tp2Worker::do_warmup_batch_verify() {
    const auto& a = bverify_args_;
    if (captured_bvin_host_ != a.vin_host_ptr) {
        for (auto& b0 : batch_verify_graphs_) {
            for (auto& b1 : b0) for (auto& g : b1) g.reset();
        }
        void* vin_dev_alias = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&vin_dev_alias, const_cast<void*>(a.vin_host_ptr), 0));
        cached_bvin_dev_    = static_cast<const BatchVerifyInDev*>(vin_dev_alias);
        captured_bvin_host_ = a.vin_host_ptr;
    }
    const auto* vin_mapped_r1 = cached_bvin_dev_;
    const uint32_t* vple_ready_r1 = nullptr;
    if (a.vple_ready_host != nullptr) {
        if (cached_vple_ready_host_ != a.vple_ready_host) {
            void* fl_alias = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&fl_alias, const_cast<void*>(a.vple_ready_host), 0));
            cached_vple_ready_dev_  = static_cast<const uint32_t*>(fl_alias);
            cached_vple_ready_host_ = a.vple_ready_host;
        }
        vple_ready_r1 = cached_vple_ready_dev_;
    }
    const std::size_t bank = a.prefill_only ? 2u : (a.sharded_greedy ? 1u : 0u);
    auto& graph            = batch_verify_graphs_[bank][std::size_t(a.B)][std::size_t(a.W)];
    if (!graph) {
        DecodeGraphDefinition def;
        def.capture(stream_, [&] {
            enqueue_batch_verify_r1(a.B, a.W, a.async_ple, a.sharded_greedy, a.prefill_only,
                                    a.dp_dflash, vin_mapped_r1, vple_ready_r1, a.r0_supp_dev,
                                    a.r0_vout_dev, a.r0_dists_local, a.r0_cfg_local);
        });
        graph = std::make_unique<DecodeGraphExecutable>();
        graph->instantiate(def);
        graph->upload(stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

}  // namespace qwengine::model
