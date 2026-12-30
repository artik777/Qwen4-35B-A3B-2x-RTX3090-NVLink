#pragma once

// Dedicated GPU-1 worker thread for single-process TP2 over NVLink4.
// Mirrors ModelRuntime (weights, per-slot state, prefill) and StepRunner (CUDA-graphed decode/verify)
// on device 1 in lockstep with device 0 via Tp2Comm NVLink4 P2P barriers.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "kernels/comm/nvlink_tp2.h"
#include "kernels/linear/linear.h"
#include "model/batch_state.h"
#include "model/dflash_weights.h"
#include "model/forward.h"
#include "model/state.h"
#include "model/step_kernels.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <thread>
#include <vector>

namespace qwengine::model {

struct Tp2InitArgs {
    int dev0                       = 0;
    int dev1                       = 1;
    const SafetensorsModel* sf     = nullptr;
    WeightsOptions wopt            = {};
    StateOptions sopt              = {};
    WorkspaceOptions wsopt         = {};
    int32_t nslots                 = 1;
    bool dense_bf16                = false;
    kernels::Fp8LinearPath fp8_path = kernels::Fp8LinearPath::Auto;
    float ple_weight_scale         = 1.0f;
    bool ple_int4                  = false;
    void* ple_buf0_host            = nullptr;
    void* ple_buf1_host            = nullptr;
    float* rank0_full_logits       = nullptr;
    __nv_bfloat16* rank0_mix       = nullptr;
    float* rank0_x                 = nullptr;
    std::filesystem::path dflash_dir;
    Fp8Weight rank0_draft_head     = {};
    const int32_t* rank0_draft_vocab = nullptr;
    Fp8Weight rank0_lm_head_full   = {};
    unsigned long long* rank0_dflash_topk_ws = nullptr;
};

struct Tp2PrefillArgs {
    const int32_t* tokens   = nullptr;
    int32_t T               = 0;
    int32_t p0              = 0;
    int32_t ple_prev1       = dims::kEosToken;
    int32_t ple_prev2       = dims::kEosToken;
    int32_t ple_slot        = 0;
    const void* ple_ready_host    = nullptr;
    const void* ple_expected_host = nullptr;
    int32_t rope_delta      = 0;
    bool need_final_mix     = false;
    int32_t on_logits_rows  = 0;  // >0 if on_logits slices needed
    int32_t logit_rows_step = 16;
    bool skip_swa           = false;
    uint8_t x_gather        = 0;  // XGatherMode
};

struct Tp2CpPrepareArgs {
    int32_t needed_tokens = 0;
    int32_t p0            = 0;
    ModelState* r0_cp_st  = nullptr;
};

struct Tp2CpChunkArgs {
    const int32_t* tokens        = nullptr;
    int32_t T                    = 0;
    int32_t p0                   = 0;
    int32_t chunk_idx            = 0;
    int32_t num_chunks           = 0;
    uint32_t cp_epoch            = 0;
    int32_t ple_prev1            = 0;
    int32_t ple_prev2            = 0;
    int32_t ple_slot             = 1;
    int32_t rope_delta           = 0;
    const ModelState* r0_active  = nullptr;
    const ModelState* r0_cp      = nullptr;
    float* r0_x                  = nullptr;
};

struct Tp2StepArgs {
    int32_t slot                  = 0;
    int32_t T                     = 1;
    bool use_graph                = true;
    bool async_ple                = true;
    bool sharded_greedy           = false;
    bool is_tree                  = false;
    bool draft                    = false;
    bool dflash_use_draft_head    = true;
    const void* in_host_ptr       = nullptr;  // MappedHostBuffer data() from StepRunner
    const void* ple_ready_host    = nullptr;  // MappedHostBuffer data() of ple_ready_flag
    int32_t ensure_cap            = 0;
};

struct Tp2BatchStepArgs {
    int32_t B                     = 1;
    bool use_graph                = false;
    bool async_ple                = true;
    bool sharded_greedy           = false;
    const void* in_host_ptr       = nullptr;
    const void* ple_ready_host    = nullptr;
    int32_t slots[kBatchMaxRows]{};
    int32_t ensure_caps[kBatchMaxRows]{};
};

struct Tp2BatchVerifyArgs {
    int32_t B                     = 1;
    int32_t W                     = 1;
    bool use_graph                = true;
    bool async_ple                = true;
    bool sharded_greedy           = false;
    bool prefill_only             = false;
    const void* vin_host_ptr      = nullptr;
    const void* vple_ready_host   = nullptr;
    const int32_t* r0_supp_dev    = nullptr;
    BatchVerifyOutDev* r0_vout_dev = nullptr;
    kernels::DraftDistribution* r0_dists_local = nullptr;
    const kernels::SamplingConfig* r0_cfg_local = nullptr;
    bool dp_dflash                = false;
    int32_t slots[kBatchMaxRows]{};
    int32_t ensure_caps[kBatchMaxRows]{};
};

class Tp2Worker {
public:
    explicit Tp2Worker(const Tp2InitArgs& args);
    ~Tp2Worker();
    Tp2Worker(const Tp2Worker&)            = delete;
    Tp2Worker& operator=(const Tp2Worker&) = delete;

    [[nodiscard]] const kernels::Tp2RankComm& rank0_comm() const noexcept { return comm_->rank(0); }
    [[nodiscard]] bool has_dflash() const noexcept { return dflash_weights_.loaded(); }
    [[nodiscard]] const kernels::Tp2RankComm& rank1_comm() const noexcept { return comm_->rank(1); }
    [[nodiscard]] bool has_dp_dflash() const noexcept { return dflash_weights_.loaded(); }
    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const ModelState* active_state() const noexcept { return state_; }
    [[nodiscard]] ModelState* cp_peer_state() const noexcept { return cp_peer_state_.get(); }
    [[nodiscard]] bool has_cp2() const noexcept { return cp2_ready_; }
    void init_cp2(const ModelWeights* r0_weights);
    void cp_prepare(const Tp2CpPrepareArgs& args);
    void begin_cp_prefill_chunk(const Tp2CpChunkArgs& args);

    void bind_slot(int32_t slot);
    void reset_sequence();
    void reset_graphs();

    void begin_prefill_chunk(const Tp2PrefillArgs& args);
    void begin_first_token_lm_head(int32_t last_row_idx);
    void begin_step(const Tp2StepArgs& args);
    void warmup_step(const Tp2StepArgs& args);
    void begin_batch_step(const Tp2BatchStepArgs& args);
    void begin_batch_verify(const Tp2BatchVerifyArgs& args);
    void warmup_batch_verify(const Tp2BatchVerifyArgs& args);

    void wait();

private:
    enum class Op : int32_t {
        None = 0,
        Init,
        BindSlot,
        ResetSeq,
        ResetGraphs,
        InitCp2,
        CpPrepare,
        CpPrefillChunk,
        PrefillChunk,
        FirstTokenLmHead,
        Step,
        WarmupStep,
        BatchStep,
        BatchVerify,
        WarmupBatchVerify,
        Shutdown,
    };

    void thread_main();
    void do_init();
    void do_init_cp2();
    void do_cp_prepare();
    void do_cp_prefill_chunk();
    void do_prefill_chunk();
    void do_first_token_lm_head();
    void do_step();
    void do_warmup_step();
    void do_batch_step();
    void do_batch_verify();
    void do_warmup_batch_verify();
    void enqueue_step_r1(int32_t T, bool async_ple, bool sharded_greedy, bool is_tree,
                         bool draft, bool dflash_use_draft_head,
                         const StepInDev* in_mapped_r1, const uint32_t* ple_ready_mapped_r1);
    void enqueue_batch_step_r1(int32_t B, bool async_ple, bool sharded_greedy,
                               const BatchStepInDev* in_mapped_r1,
                               const uint32_t* ple_ready_mapped_r1);
    void enqueue_batch_verify_r1(int32_t B, int32_t W, bool async_ple, bool sharded_greedy,
                                 bool prefill_only, bool dp_dflash,
                                 const BatchVerifyInDev* vin_mapped_r1,
                                 const uint32_t* vple_ready_mapped_r1,
                                 const int32_t* supp_mapped_r1, BatchVerifyOutDev* r0_vout_dev,
                                 kernels::DraftDistribution* r0_dists_local,
                                 const kernels::SamplingConfig* r0_cfg_local);

    void submit(Op op);

    std::unique_ptr<kernels::Tp2Comm> comm_;
    Tp2InitArgs init_args_;

    // Shared job slot (single producer = main thread, single consumer = worker thread).
    Op op_                  = Op::None;
    int32_t arg_i32_        = 0;
    Tp2PrefillArgs pf_args_            = {};
    const ModelWeights* cp_r0_weights_ = nullptr;
    Tp2CpPrepareArgs cp_prep_args_     = {};
    Tp2CpChunkArgs cp_chunk_args_      = {};
    Tp2StepArgs step_args_             = {};
    Tp2BatchStepArgs bstep_args_       = {};
    Tp2BatchVerifyArgs bverify_args_   = {};
    std::exception_ptr err_;

    std::atomic<uint64_t> job_epoch_{0};
    std::atomic<uint64_t> done_epoch_{0};
    uint64_t expected_epoch_ = 0;
    std::thread thread_;

    // GPU-1 owned state (created/destroyed inside worker thread on dev1).
    cudaStream_t stream_     = nullptr;
    cudaStream_t bg_stream_  = nullptr;
    cudaStream_t aux_stream_ = nullptr;
    std::unique_ptr<kernels::CublasLtContext> cublas_;
    ModelWeights weights_;
    DFlashWeights dflash_weights_;
    DeviceBuffer dflash_dev_r1_;
    DflashBatchDraft dscratch_r1_{};
    int32_t* one_dev_ = nullptr;
    std::vector<std::unique_ptr<ModelState>> slots_;
    ModelState* state_       = nullptr;
    int32_t active_slot_     = 0;
    std::unique_ptr<WorkspaceBuffer> workspace_;
    std::unique_ptr<Forward> forward_;
    const uint8_t* ple_dev_[2] = {nullptr, nullptr};
    std::unique_ptr<PinnedHostBuffer> pf_stage_;
    // D3 Context-Parallel (CP2) resources on GPU 1
    bool cp2_ready_ = false;
    std::unique_ptr<ModelState> cp_peer_state_;
    DeviceBuffer cp_expert_ring_;
    cudaStream_t cp_stream_        = nullptr;
    cudaStream_t copy_stream_      = nullptr;
    cudaEvent_t cp_attn_done_      = nullptr;
    cudaEvent_t cp_expert_ready_[2] = {nullptr, nullptr};
    cudaEvent_t cp_expert_free_[2]  = {nullptr, nullptr};
    cudaEvent_t cp_done_           = nullptr;

    using GraphBank = std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1>;
    struct PeerStepSlot {
        DeviceBuffer dev;  // StepInDev + StepOutDev
        StepInDev* in_dev   = nullptr;
        StepOutDev* out_dev = nullptr;
        std::array<GraphBank, 3> graphs{};
        const void* captured_in_host = nullptr;
    };
    std::vector<PeerStepSlot> step_slots_;
    std::vector<int32_t> step_graph_lru_;

    // Batched decode/verify state on GPU 1 (initialized when nslots >= 2).
    std::unique_ptr<BatchStateViews> batch_views_;
    DeviceBuffer batch_dev_;
    BatchStepInDev* bin_dev_        = nullptr;
    BatchVerifyInDev* bvin_dev_     = nullptr;
    int32_t* bcommitted_r1_         = nullptr;
    const void* captured_bin_host_  = nullptr;
    const void* captured_bvin_host_          = nullptr;
    const BatchVerifyInDev* cached_bvin_dev_ = nullptr;
    const void* cached_vple_ready_host_      = nullptr;
    const uint32_t* cached_vple_ready_dev_   = nullptr;
    std::array<std::array<std::unique_ptr<DecodeGraphExecutable>, kBatchMaxRows + 1>, 2>
        batch_step_graphs_{};
    std::array<std::array<std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1>,
                          kBatchMaxRows + 1>,
               3>
        batch_verify_graphs_{};
};

}  // namespace qwengine::model
