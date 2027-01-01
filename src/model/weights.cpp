#include "model/weights.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/linear/linear.h"
#include "model/step_kernels.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace qwengine::model {
namespace {

using namespace qwengine::dims;

constexpr std::uint64_t kAlign = 256;
constexpr std::uint64_t align_up_u64(std::uint64_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Per-layer NVFP4 expert byte sizes (256 experts, H=2048, I=512).
struct ExpertLayerBytes {
    static constexpr std::uint64_t kW13Codes =
        std::uint64_t(kExperts) * (2 * kExpertInter) * (kHidden / 2);     // 256*1024*1024 = 256 MiB
    static constexpr std::uint64_t kW13Scales =
        std::uint64_t(kExperts) * (2 * kExpertInter) * (kHidden / 16);    // 256*1024*128  = 32 MiB
    static constexpr std::uint64_t kW2Codes =
        std::uint64_t(kExperts) * kHidden * (kExpertInter / 2);           // 256*2048*256  = 128 MiB
    static constexpr std::uint64_t kW2Scales =
        std::uint64_t(kExperts) * kHidden * (kExpertInter / 16);          // 256*2048*32   = 16 MiB
    static constexpr std::uint64_t kFactors =
        align_up_u64(std::uint64_t(kExperts) * sizeof(float));            // 1024 B

    static constexpr std::uint64_t kOffW13Codes  = 0;
    static constexpr std::uint64_t kOffW13Scales = align_up_u64(kOffW13Codes + kW13Codes);
    static constexpr std::uint64_t kOffW13GateF  = align_up_u64(kOffW13Scales + kW13Scales);
    static constexpr std::uint64_t kOffW13UpF    = align_up_u64(kOffW13GateF + kFactors);
    static constexpr std::uint64_t kOffW2Codes   = align_up_u64(kOffW13UpF + kFactors);
    static constexpr std::uint64_t kOffW2Scales  = align_up_u64(kOffW2Codes + kW2Codes);
    static constexpr std::uint64_t kOffW2F       = align_up_u64(kOffW2Scales + kW2Scales);
    static constexpr std::uint64_t kTotal        = align_up_u64(kOffW2F + kFactors);
};

kernels::Nvfp4Experts bind_experts(std::uint8_t* base) {
    kernels::Nvfp4Experts e{};
    e.w13             = base + ExpertLayerBytes::kOffW13Codes;
    e.w13_scale       = base + ExpertLayerBytes::kOffW13Scales;
    e.w13_gate_factor = reinterpret_cast<const float*>(base + ExpertLayerBytes::kOffW13GateF);
    e.w13_up_factor   = reinterpret_cast<const float*>(base + ExpertLayerBytes::kOffW13UpF);
    e.w2              = base + ExpertLayerBytes::kOffW2Codes;
    e.w2_scale        = base + ExpertLayerBytes::kOffW2Scales;
    e.w2_factor       = reinterpret_cast<const float*>(base + ExpertLayerBytes::kOffW2F);
    return e;
}

// Tracks two linear arenas during layout (pass 1: size, pass 2: bind & upload).
struct DenseBuilder {
    std::uint64_t dense_cur = 0;
    std::uint64_t bf16_cur  = 0;
    bool dense_bf16         = false;

    std::uint64_t alloc_dense(std::uint64_t bytes) {
        const std::uint64_t off = align_up_u64(dense_cur);
        dense_cur               = off + bytes;
        return off;
    }
    std::uint64_t alloc_bf16(std::uint64_t bytes) {
        const std::uint64_t off = align_up_u64(bf16_cur);
        bf16_cur                = off + bytes;
        return off;
    }
};

enum class DenseKind { Fp8Row, Bf16, F32, F32OnePlus };
enum class TpShard { None, RowEach, ColHalf, GdnQkvz, GdnConv };

struct DensePlanItem {
    DenseKind kind;
    TpShard tp_shard   = TpShard::None;
    std::int32_t n     = 0;
    std::int32_t src_n = 0;
    std::int32_t k     = 0;  // 1 for 1D F32
    std::vector<std::string> srcs;
    bool grup_permute = false;
    std::uint64_t data_off   = 0;
    std::uint64_t scale_off  = 0;
    std::uint64_t bf16_off   = 0;
    void* target_ptr         = nullptr;  // Fp8Weight*, Bf16Weight*, or F32Weight*
};

void read_bf16_concat(const SafetensorsModel& model, const std::vector<std::string>& srcs,
                      std::int64_t expect_elems, std::uint16_t* dst, std::uint64_t& bytes_read) {
    std::int64_t done = 0;
    for (const auto& name : srcs) {
        const auto ref = model.at(name);
        if (ref->dtype != "BF16") {
            throw std::runtime_error("weights: expected BF16 for " + name + ", got " + ref->dtype);
        }
        const std::int64_t elems = ref->numel();
        if (done + elems > expect_elems) {
            throw std::runtime_error("weights: size overflow reading " + name);
        }
        ref.file->read(*ref.tensor, dst + done);
        bytes_read += ref->bytes;
        done += elems;
    }
    if (done != expect_elems) {
        throw std::runtime_error("weights: element count mismatch for " + srcs.front() +
                                 " (got " + std::to_string(done) + ", expected " +
                                 std::to_string(expect_elems) + ")");
    }
}

void read_single_u8(const SafetensorsModel& model, const std::string& name,
                    std::uint64_t expect_bytes, std::uint8_t* dst, std::uint64_t& bytes_read) {
    const auto ref = model.at(name);
    if (ref->bytes != expect_bytes) {
        throw std::runtime_error("weights: " + name + " has " + std::to_string(ref->bytes) +
                                 " B, expected " + std::to_string(expect_bytes));
    }
    ref.file->read(*ref.tensor, dst);
    bytes_read += ref->bytes;
}

float read_scalar_f32(const SafetensorsModel& model, const std::string& name,
                      std::uint64_t& bytes_read) {
    const auto ref = model.at(name);
    if (ref->dtype != "F32" || ref->bytes != sizeof(float)) {
        throw std::runtime_error("weights: expected scalar F32 for " + name);
    }
    float v = 0.0f;
    ref.file->read(*ref.tensor, &v);
    bytes_read += sizeof(float);
    return v;
}

}  // namespace

ModelWeights ModelWeights::load(const SafetensorsModel& model, cudaStream_t stream,
                                const WeightsOptions& options) {
    const auto t0 = std::chrono::steady_clock::now();
    ModelWeights w;
    std::vector<DensePlanItem> plan;
    DenseBuilder b;
    b.dense_bf16 = options.dense_bf16;

    const int tp_rank = (kTpSize > 1) ? options.tp_rank : 0;
    auto add_fp8 = [&](Fp8Weight* dst, std::int32_t n, std::int32_t k,
                       std::vector<std::string> srcs, bool grup = false,
                       TpShard shard = TpShard::None) {
        DensePlanItem it;
        it.kind         = DenseKind::Fp8Row;
        it.tp_shard     = (kTpSize > 1) ? shard : TpShard::None;
        it.n            = n;
        it.k            = k;
        it.srcs         = std::move(srcs);
        it.grup_permute = grup;
        it.data_off     = b.alloc_dense(std::uint64_t(n) * std::uint64_t(k));
        it.scale_off    = b.alloc_dense(std::uint64_t(n) * sizeof(__nv_bfloat16));
        if (options.dense_bf16) {
            it.bf16_off = b.alloc_bf16(std::uint64_t(n) * std::uint64_t(k) * sizeof(__nv_bfloat16));
        }
        it.target_ptr = dst;
        plan.push_back(std::move(it));
    };
    auto add_bf16 = [&](Bf16Weight* dst, std::int32_t n, std::int32_t k,
                        std::vector<std::string> srcs, std::int32_t padded_n = 0,
                        TpShard shard = TpShard::None) {
        const std::int32_t out_n = padded_n > 0 ? padded_n : n;
        DensePlanItem it;
        it.kind       = DenseKind::Bf16;
        it.tp_shard   = (kTpSize > 1) ? shard : TpShard::None;
        it.n          = out_n;
        it.src_n      = n;
        it.k          = k;
        it.srcs       = std::move(srcs);
        it.data_off   = b.alloc_dense(std::uint64_t(out_n) * std::uint64_t(k) * sizeof(__nv_bfloat16));
        it.target_ptr = dst;
        plan.push_back(std::move(it));
    };
    auto add_f32 = [&](F32Weight* dst, std::int32_t count, std::string src, bool onepw,
                       TpShard shard = TpShard::None) {
        DensePlanItem it;
        it.kind       = onepw ? DenseKind::F32OnePlus : DenseKind::F32;
        it.tp_shard   = (kTpSize > 1) ? shard : TpShard::None;
        it.n          = count;
        it.k          = 1;
        it.srcs       = {std::move(src)};
        it.data_off   = b.alloc_dense(std::uint64_t(count) * sizeof(float));
        it.target_ptr = dst;
        plan.push_back(std::move(it));
    };

    const std::string hfp = "model.language_model.";
    auto add_gr = [&](GrWeights& g, const std::string& pfx) {
        add_f32(&g.hc_norm, kStreamHidden, pfx + ".hc_norm.weight", true);
        add_fp8(&g.down, kGrLowRank, kStreamHidden, {pfx + ".input_mix_weight_down.weight"});
        add_fp8(&g.up, kStreamHidden, kGrLowRankPadded, {pfx + ".input_mix_weight_up.weight"}, true);
        add_bf16(&g.inject, kStreams, kStreamHidden, {pfx + ".block_inject_weight.weight"});
    };
    auto add_mixer = [&](MixerWeights& m, const std::string& pfx) {
        add_f32(&m.hc_norm, kStreamHidden, pfx + ".hc_norm.weight", true);
        add_fp8(&m.down, kGrLowRank, kStreamHidden, {pfx + ".input_mix_weight_down.weight"});
        add_fp8(&m.up, kStreamHidden, kGrLowRankPadded, {pfx + ".input_mix_weight_up.weight"}, true);
    };
    auto add_qsa = [&](QsaWeights& q, const std::string& pfx) {
        add_fp8(&q.qkv, kQsaQkvRows, kHidden,
                {pfx + ".q_proj.weight", pfx + ".k_proj.weight", pfx + ".v_proj.weight"},
                false, TpShard::RowEach);
        add_f32(&q.q_norm, kQsaHeadDim, pfx + ".q_norm.weight", true);
        add_f32(&q.k_norm, kQsaHeadDim, pfx + ".k_norm.weight", true);
        add_fp8(&q.o, kHidden, kQsaAttnOut, {pfx + ".o_proj.weight"}, false, TpShard::ColHalf);
        add_bf16(&q.idx_qk, kIndexerRows, kHidden, {pfx + ".indexer.index_qk_proj.weight"});
        add_f32(&q.idx_q_norm, kIndexerHeadDim, pfx + ".indexer.q_layernorm.weight", true);
        add_f32(&q.idx_k_norm, kIndexerHeadDim, pfx + ".indexer.k_layernorm.weight", true);
    };
    auto add_moe = [&](MoeWeights& m, const std::string& pfx) {
        add_bf16(&m.router, kRouterRows, kHidden,
                 {pfx + ".gate.weight", pfx + ".shared_expert_gate.weight"}, kRouterStride);
        add_fp8(&m.shared_gate_up, 2 * kSharedInter, kHidden,
                {pfx + ".shared_expert.gate_proj.weight", pfx + ".shared_expert.up_proj.weight"},
                false, TpShard::RowEach);
        add_fp8(&m.shared_down, kHidden, kSharedInter, {pfx + ".shared_expert.down_proj.weight"},
                false, TpShard::ColHalf);
    };

    static const bool dense_int8_cfg = [] {
        const char* v = std::getenv("QWENGINE_DENSE_INT8");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const bool dense_h64_cfg = [] {
        const char* v = std::getenv("QWENGINE_DENSE_INT8_H64");
        return v == nullptr || std::atoi(v) != 0;
    }();

    // Strict head: no candidate pruning and no INT8 replacement at larger T.
    // Both ranks make the decision before allocating any optional head weights.
    static const bool strict_head = [] {
        const char* v = std::getenv("QWENGINE_STRICT_HEAD");
        return !v || std::strcmp(v, "0") != 0;
    }();
    if (tp_rank == 0) spdlog::info("LM head: {}", strict_head ? "full vocabulary, original weights" : "experimental dispatch");
    static const bool lm_head_int8_cfg = [] {
        const char* v = std::getenv("QWENGINE_LM_HEAD_INT8");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // Main model dense weights.
    if constexpr (kTpSize > 1) {
        if (tp_rank == 0) {
            add_fp8(&w.lm_head_full_, kVocab, kHidden, {"lm_head.weight"}, false, TpShard::None);
        } else {
            add_fp8(&w.lm_head_, kLocalVocab, kHidden, {"lm_head.weight"}, false, TpShard::RowEach);
        }
        if (!strict_head && dense_int8_cfg && dense_h64_cfg && lm_head_int8_cfg && !options.dense_bf16) {
            add_fp8(&w.lm_head_int8_, kLocalVocab, kHidden, {"lm_head.weight"}, false, TpShard::RowEach);
        }
    } else {
        add_fp8(&w.lm_head_, kVocab, kHidden, {"lm_head.weight"});
    }
    add_mixer(w.mixer_, hfp + "hyper_connection_mixer");
    for (int i = 0; i < kLayers; ++i) {
        LayerWeights& L       = w.layers_[std::size_t(i)];
        L.qsa                 = is_qsa_layer(i);
        const std::string pfx = hfp + "layers." + std::to_string(i);
        add_gr(L.attn_gr, pfx + ".attn_hyper_connection");
        add_gr(L.mlp_gr, pfx + ".mlp_hyper_connection");
        if (L.qsa) {
            add_qsa(L.attn, pfx + ".self_attn");
        } else {
            const std::string a = pfx + ".linear_attn";
            add_fp8(&L.gdn.qkvz, kGdnQkvzRows, kHidden,
                    {a + ".in_proj_qkv.weight", a + ".in_proj_z.weight"}, false, TpShard::GdnQkvz);
            add_bf16(&L.gdn.ab, 2 * kGdnValueHeads, kHidden,
                     {a + ".in_proj_a.weight", a + ".in_proj_b.weight"}, 0, TpShard::RowEach);
            add_f32(&L.gdn.conv, kGdnConvChannels * kGdnConvWidth, a + ".conv1d.weight", false,
                    TpShard::GdnConv);
            add_f32(&L.gdn.A_log, kGdnValueHeads, a + ".A_log", false, TpShard::RowEach);
            add_f32(&L.gdn.dt_bias, kGdnValueHeads, a + ".dt_bias", false, TpShard::RowEach);
            add_f32(&L.gdn.norm, kGdnHeadDim, a + ".norm.weight", false);
            add_fp8(&L.gdn.out, kHidden, kGdnValueDim, {a + ".out_proj.weight"}, false,
                    TpShard::ColHalf);
        }
        add_moe(L.moe, pfx + ".mlp");
        if (i == kPleLayer) {
            const std::string p = pfx + ".ple";
            add_fp8(&w.ple_.key, kStreamHidden, kHidden, {p + ".key_proj.weight"});
            add_fp8(&w.ple_.value, kHidden, kHidden, {p + ".value_proj.weight"});
            add_f32(&w.ple_.norm_key, kStreamHidden, p + ".norm_key.weight", true);
            add_f32(&w.ple_.norm_query, kStreamHidden, p + ".norm_query.weight", true);
            add_f32(&w.ple_.norm_conv, kStreamHidden, p + ".norm_conv.weight", true);
            add_f32(&w.ple_.conv, kStreamHidden * kPleConvTaps, p + ".conv1d.weight", false);
        }
    }

    // MTP dense weights.
    const bool has_mtp = options.load_mtp_experts && model.contains("mtp.fc_embedding.weight");
    if (has_mtp) {
        add_fp8(&w.mtp_.fc_embedding, kHidden, kHidden, {"mtp.fc_embedding.weight"});
        add_fp8(&w.mtp_.fc_hidden, kHidden, kHidden, {"mtp.fc_hidden.weight"});
        add_f32(&w.mtp_.pre_fc_norm_embedding, kHidden, "mtp.pre_fc_norm_embedding.weight", true);
        add_f32(&w.mtp_.pre_fc_norm_hidden, kStreamHidden, "mtp.pre_fc_norm_hidden.weight", true);
        add_gr(w.mtp_.attn_gr, "mtp.layers.0.attn_hyper_connection");
        add_gr(w.mtp_.mlp_gr, "mtp.layers.0.mlp_hyper_connection");
        add_qsa(w.mtp_.attn, "mtp.layers.0.self_attn");
        add_moe(w.mtp_.moe, "mtp.layers.0.mlp");
        add_mixer(w.mtp_.mixer, "mtp.hyper_connection_mixer");
    }

    // Allocate device buffers for dense weights and routed experts.
    w.dense_ = DeviceBuffer(align_up_u64(b.dense_cur));
    if (options.dense_bf16 && b.bf16_cur > 0) {
        w.bf16_ = DeviceBuffer(align_up_u64(b.bf16_cur));
    }
    const std::uint64_t total_expert_layers = std::uint64_t(kLayers) + (has_mtp ? 1u : 0u);
    w.experts_ = DeviceBuffer(total_expert_layers * ExpertLayerBytes::kTotal);

    auto* d_base   = static_cast<std::uint8_t*>(w.dense_.p);
    auto* d16_base = static_cast<std::uint8_t*>(w.bf16_.p);

    // 1. Upload + quantize dense weights using two 128 MiB ping-pong pinned host buffers filled
    //    in parallel by `nthreads` workers while the GPU asynchronously H2Ds & quantizes the
    //    previous batch (<= 128 MiB temp VRAM, zero per-tensor cudaStreamSynchronize stalls).
    const int nthreads = std::clamp(options.read_threads, 1, 16);
    constexpr std::int32_t kMaxChunkRows = 32768;
    constexpr std::size_t kStageElems    = std::size_t(kMaxChunkRows) * std::size_t(kHidden);  // 128 MiB BF16
    constexpr std::size_t kStageBytes    = kStageElems * sizeof(__nv_bfloat16);
    DeviceBuffer d_stage(kStageBytes);
    PinnedHostBuffer h_stage_buf[2] = {PinnedHostBuffer(kStageBytes), PinnedHostBuffer(kStageBytes)};
    cudaEvent_t stage_done[2]       = {nullptr, nullptr};
    CUDA_CHECK(cudaEventCreateWithFlags(&stage_done[0], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&stage_done[1], cudaEventDisableTiming));
    struct EventGuard {
        cudaEvent_t* ev;
        ~EventGuard() {
            if (ev[0]) cudaEventDestroy(ev[0]);
            if (ev[1]) cudaEventDestroy(ev[1]);
        }
    } stage_ev_guard{stage_done};

    struct DenseChunk {
        std::size_t plan_idx  = 0;
        std::int32_t row0     = 0;
        std::int32_t rows     = 0;
        std::size_t h_off     = 0;
        std::size_t bytes     = 0;
        bool use_int8         = false;
        bool use_h64          = false;
    };
    struct DenseBatch {
        std::vector<DenseChunk> chunks;
        std::size_t used = 0;
    };

    std::vector<DenseBatch> batches;
    batches.emplace_back();
    for (std::size_t pi = 0; pi < plan.size(); ++pi) {
        const DensePlanItem& it = plan[pi];
        bool use_int8           = false;
        bool use_h64            = false;
        if (it.kind == DenseKind::Fp8Row) {
            auto* dst   = static_cast<Fp8Weight*>(it.target_ptr);
            dst->codes  = d_base + it.data_off;
            dst->scales = reinterpret_cast<const __nv_bfloat16*>(d_base + it.scale_off);
            dst->bf16   = options.dense_bf16
                              ? reinterpret_cast<const __nv_bfloat16*>(d16_base + it.bf16_off)
                              : nullptr;
            use_int8    = dense_int8_cfg && (it.target_ptr == &w.lm_head_int8_ || (it.n != kVocab && it.n != kLocalVocab && it.n != 32768)) && (it.k % 64) == 0;
            use_h64     = use_int8 && dense_h64_cfg;
            dst->n       = it.n;
            dst->k       = it.k;
            dst->is_int8 = use_int8;
            dst->is_h64  = use_h64;
        } else if (it.kind == DenseKind::Bf16) {
            auto* dst = static_cast<Bf16Weight*>(it.target_ptr);
            dst->data = reinterpret_cast<const __nv_bfloat16*>(d_base + it.data_off);
            dst->n    = it.n;
            dst->k    = it.k;
        } else {
            auto* dst  = static_cast<F32Weight*>(it.target_ptr);
            dst->data  = reinterpret_cast<const float*>(d_base + it.data_off);
            dst->count = it.n;
        }

        const std::int32_t max_rows =
            (it.kind == DenseKind::Fp8Row)
                ? std::max<std::int32_t>(1, static_cast<std::int32_t>(kStageElems / std::size_t(it.k)))
                : it.n;
        const std::size_t row_bytes =
            (it.kind == DenseKind::F32 || it.kind == DenseKind::F32OnePlus)
                ? sizeof(float)
                : std::size_t(it.k) * sizeof(std::uint16_t);
        for (std::int32_t r0 = 0; r0 < it.n; r0 += max_rows) {
            const std::int32_t rows = std::min(max_rows, it.n - r0);
            const std::size_t nb    = std::size_t(rows) * row_bytes;
            const std::size_t aligned_nb = align_up_u64(nb);
            if (batches.back().used + aligned_nb > kStageBytes && !batches.back().chunks.empty()) {
                batches.emplace_back();
            }
            DenseBatch& cur = batches.back();
            cur.chunks.push_back(DenseChunk{pi, r0, rows, cur.used, nb, use_int8, use_h64});
            cur.used += aligned_nb;
        }
    }

    if constexpr (kTpSize > 1) {
        if (tp_rank == 0) {
            w.lm_head_        = w.lm_head_full_;
            w.lm_head_.n      = kLocalVocab;
        }
    }
    std::uint64_t bytes_read = 0;
    std::uint64_t h2d_bytes  = 0;

    for (std::size_t bi = 0; bi < batches.size(); ++bi) {
        const int slot = static_cast<int>(bi & 1);
        if (bi >= 2) CUDA_CHECK(cudaEventSynchronize(stage_done[slot]));
        auto* h_buf             = static_cast<std::uint8_t*>(h_stage_buf[slot].data());
        const DenseBatch& batch = batches[bi];

        std::atomic<std::size_t> next_c{0};
        std::atomic<std::uint64_t> batch_read{0};
        std::exception_ptr err;
        std::mutex err_mu;

        auto read_chunk = [&](const DenseChunk& ch, std::vector<std::uint16_t>& scratch,
                              std::uint64_t& local_bytes) {
            const DensePlanItem& it = plan[ch.plan_idx];
            if (it.kind == DenseKind::Fp8Row) {
                auto* dst16 = reinterpret_cast<std::uint16_t*>(h_buf + ch.h_off);
                if (it.grup_permute) {
                    const std::int64_t total_elems = std::int64_t(it.n) * it.k;
                    scratch.resize(std::size_t(total_elems));
                    read_bf16_concat(model, it.srcs, total_elems, scratch.data(), local_bytes);
                    for (int s = 0; s < kStreams; ++s) {
                        for (int d = 0; d < kHidden; ++d) {
                            const std::size_t src_row = std::size_t(s) * kHidden + std::size_t(d);
                            const std::size_t dst_row = std::size_t(d) * kStreams + std::size_t(s);
                            std::memcpy(dst16 + dst_row * kGrLowRank,
                                        scratch.data() + src_row * kGrLowRank,
                                        std::size_t(kGrLowRank) * sizeof(std::uint16_t));
                        }
                    }
                } else if (it.tp_shard == TpShard::ColHalf) {
                    const auto ref = model.at(it.srcs.front());
                    if (ref->dtype != "BF16") throw std::runtime_error("weights: expected BF16 for " + it.srcs.front());
                    const std::size_t full_k = std::size_t(it.k) * 2;
                    const std::size_t col0   = std::size_t(tp_rank) * std::size_t(it.k);
                    scratch.resize(std::size_t(ch.rows) * full_k);
                    const std::size_t byte_off = std::size_t(ch.row0) * full_k * sizeof(std::uint16_t);
                    const std::size_t read_nb  = std::size_t(ch.rows) * full_k * sizeof(std::uint16_t);
                    ref.file->read_range(ref->offset + byte_off, read_nb, scratch.data());
                    local_bytes += read_nb;
                    for (std::int32_t r = 0; r < ch.rows; ++r) {
                        std::memcpy(dst16 + std::size_t(r) * it.k,
                                    scratch.data() + std::size_t(r) * full_k + col0,
                                    std::size_t(it.k) * sizeof(std::uint16_t));
                    }
                } else if (it.tp_shard == TpShard::GdnQkvz) {
                    // in_proj_qkv: [Q(2048)|K(2048)|V(4096), 2048], in_proj_z: [4096, 2048]
                    const auto qkv = model.at(it.srcs[0]);
                    const auto zp  = model.at(it.srcs[1]);
                    const std::size_t row_b = std::size_t(it.k) * sizeof(std::uint16_t);
                    const std::int32_t qk_half = kFullGdnQkHeads * kGdnHeadDim / 2;  // 1024
                    const std::int32_t v_half  = kFullGdnValueHeads * kGdnHeadDim / 2;  // 2048
                    auto read_row = [&](std::int32_t logical_r, std::uint16_t* out_row) {
                        if (logical_r < qk_half) {
                            const std::size_t src_r = std::size_t(tp_rank) * qk_half + logical_r;
                            qkv.file->read_range(qkv->offset + src_r * row_b, row_b, out_row);
                        } else if (logical_r < 2 * qk_half) {
                            const std::size_t src_r = 2 * qk_half + std::size_t(tp_rank) * qk_half + (logical_r - qk_half);
                            qkv.file->read_range(qkv->offset + src_r * row_b, row_b, out_row);
                        } else if (logical_r < 2 * qk_half + v_half) {
                            const std::size_t src_r = 4 * qk_half + std::size_t(tp_rank) * v_half + (logical_r - 2 * qk_half);
                            qkv.file->read_range(qkv->offset + src_r * row_b, row_b, out_row);
                        } else {
                            const std::size_t src_r = std::size_t(tp_rank) * v_half + (logical_r - (2 * qk_half + v_half));
                            zp.file->read_range(zp->offset + src_r * row_b, row_b, out_row);
                        }
                        local_bytes += row_b;
                    };
                    // Contiguous segment reads for speed:
                    std::int32_t cur = ch.row0, end = ch.row0 + ch.rows;
                    while (cur < end) {
                        std::int32_t seg_end = end;
                        const auto* ref_ptr = &qkv;
                        std::size_t src_r0 = 0;
                        if (cur < qk_half) {
                            seg_end = std::min(end, qk_half);
                            src_r0  = std::size_t(tp_rank) * qk_half + cur;
                        } else if (cur < 2 * qk_half) {
                            seg_end = std::min(end, 2 * qk_half);
                            src_r0  = 2 * qk_half + std::size_t(tp_rank) * qk_half + (cur - qk_half);
                        } else if (cur < 2 * qk_half + v_half) {
                            seg_end = std::min(end, 2 * qk_half + v_half);
                            src_r0  = 4 * qk_half + std::size_t(tp_rank) * v_half + (cur - 2 * qk_half);
                        } else {
                            ref_ptr = &zp;
                            src_r0  = std::size_t(tp_rank) * v_half + (cur - (2 * qk_half + v_half));
                        }
                        const std::size_t nb = std::size_t(seg_end - cur) * row_b;
                        ref_ptr->file->read_range((*ref_ptr)->offset + src_r0 * row_b, nb,
                                                  dst16 + std::size_t(cur - ch.row0) * it.k);
                        local_bytes += nb;
                        cur = seg_end;
                    }
                    (void)read_row;
                } else if (it.tp_shard == TpShard::RowEach) {
                    const std::size_t row_b = std::size_t(it.k) * sizeof(std::uint16_t);
                    if (it.srcs.size() == 1) {
                        const auto ref = model.at(it.srcs.front());
                        if (ref->dtype != "BF16") throw std::runtime_error("weights: expected BF16 for " + it.srcs.front());
                        const std::size_t src_r0 = std::size_t(tp_rank) * std::size_t(it.n) + std::size_t(ch.row0);
                        ref.file->read_range(ref->offset + src_r0 * row_b, ch.bytes, dst16);
                        local_bytes += ch.bytes;
                    } else {
                        // Multiple sources (e.g. QSA q/k/v or shared gate/up): each contributes half its rows
                        std::int32_t out_off = 0;
                        for (const auto& name : it.srcs) {
                            const auto ref = model.at(name);
                            if (ref->dtype != "BF16") throw std::runtime_error("weights: expected BF16 for " + name);
                            const std::int32_t full_rows = static_cast<std::int32_t>(ref->numel() / it.k);
                            const std::int32_t half_rows = full_rows / 2;
                            const std::int32_t lo = std::max(ch.row0, out_off);
                            const std::int32_t hi = std::min(ch.row0 + ch.rows, out_off + half_rows);
                            if (hi > lo) {
                                const std::size_t src_r0 = std::size_t(tp_rank) * half_rows + (lo - out_off);
                                const std::size_t nb = std::size_t(hi - lo) * row_b;
                                ref.file->read_range(ref->offset + src_r0 * row_b, nb,
                                                     dst16 + std::size_t(lo - ch.row0) * it.k);
                                local_bytes += nb;
                            }
                            out_off += half_rows;
                        }
                    }
                } else if (it.srcs.size() == 1 && (ch.row0 > 0 || ch.rows < it.n)) {
                    const auto ref = model.at(it.srcs.front());
                    if (ref->dtype != "BF16") {
                        throw std::runtime_error("weights: expected BF16 for " + it.srcs.front());
                    }
                    const std::size_t byte_off =
                        std::size_t(ch.row0) * std::size_t(it.k) * sizeof(std::uint16_t);
                    ref.file->read_range(ref->offset + byte_off, ch.bytes, dst16);
                    local_bytes += ch.bytes;
                } else {
                    read_bf16_concat(model, it.srcs, std::int64_t(ch.rows) * it.k, dst16,
                                     local_bytes);
                }
            } else if (it.kind == DenseKind::Bf16) {
                auto* dst16 = reinterpret_cast<std::uint16_t*>(h_buf + ch.h_off);
                const std::int64_t src_elems = std::int64_t(it.src_n) * it.k;
                const std::int64_t elems     = std::int64_t(it.n) * it.k;
                if (it.tp_shard == TpShard::RowEach) {
                    const std::size_t row_b = std::size_t(it.k) * sizeof(std::uint16_t);
                    std::size_t done = 0;
                    for (const auto& name : it.srcs) {
                        const auto ref = model.at(name);
                        if (ref->dtype != "BF16") throw std::runtime_error("weights: expected BF16 for " + name);
                        const std::size_t half_rows = static_cast<std::size_t>(ref->numel() / it.k) / 2;
                        const std::size_t nb = half_rows * row_b;
                        ref.file->read_range(ref->offset + std::size_t(tp_rank) * nb, nb, dst16 + done);
                        local_bytes += nb;
                        done += half_rows * it.k;
                    }
                } else {
                    read_bf16_concat(model, it.srcs, src_elems, dst16, local_bytes);
                }
                if (elems > src_elems) {
                    std::fill(dst16 + src_elems, dst16 + elems, std::uint16_t{0});
                }
            } else {
                auto* dstf      = reinterpret_cast<float*>(h_buf + ch.h_off);
                const float bias = (it.kind == DenseKind::F32OnePlus) ? 1.0f : 0.0f;
                const auto ref0 = model.at(it.srcs.front());
                if (it.tp_shard == TpShard::GdnConv) {
                    // conv1d [8192, 4] BF16 -> slice Q(1024), K(1024), V(2048) x 4
                    const std::int32_t qk_half = kFullGdnQkHeads * kGdnHeadDim / 2;
                    const std::int32_t v_half  = kFullGdnValueHeads * kGdnHeadDim / 2;
                    const std::size_t full_elems = std::size_t(it.n) * 2;
                    if (ref0->dtype == "F32") {
                        std::vector<float> tmp(full_elems);
                        ref0.file->read(*ref0.tensor, tmp.data());
                        local_bytes += ref0->bytes;
                        std::size_t off = 0;
                        auto cp = [&](std::size_t s0, std::size_t cnt) {
                            std::memcpy(dstf + off, tmp.data() + s0 * kGdnConvWidth, cnt * kGdnConvWidth * sizeof(float));
                            off += cnt * kGdnConvWidth;
                        };
                        cp(std::size_t(tp_rank) * qk_half, qk_half);
                        cp(2 * qk_half + std::size_t(tp_rank) * qk_half, qk_half);
                        cp(4 * qk_half + std::size_t(tp_rank) * v_half, v_half);
                    } else {
                        scratch.resize(full_elems);
                        read_bf16_concat(model, it.srcs, full_elems, scratch.data(), local_bytes);
                        std::size_t off = 0;
                        auto cp = [&](std::size_t s0, std::size_t cnt) {
                            for (std::size_t i = 0; i < cnt * kGdnConvWidth; ++i) {
                                dstf[off++] = bias + bf16_to_f32(scratch[s0 * kGdnConvWidth + i]);
                            }
                        };
                        cp(std::size_t(tp_rank) * qk_half, qk_half);
                        cp(2 * qk_half + std::size_t(tp_rank) * qk_half, qk_half);
                        cp(4 * qk_half + std::size_t(tp_rank) * v_half, v_half);
                    }
                } else if (it.tp_shard == TpShard::RowEach) {
                    if (ref0->dtype == "F32") {
                        const std::size_t nb = std::size_t(it.n) * sizeof(float);
                        ref0.file->read_range(ref0->offset + std::size_t(tp_rank) * nb, nb, dstf);
                        local_bytes += nb;
                        if (bias != 0.0f) for (std::int32_t i = 0; i < it.n; ++i) dstf[i] += bias;
                    } else {
                        scratch.resize(std::size_t(it.n));
                        const std::size_t nb = std::size_t(it.n) * sizeof(std::uint16_t);
                        ref0.file->read_range(ref0->offset + std::size_t(tp_rank) * nb, nb, scratch.data());
                        local_bytes += nb;
                        for (std::int32_t i = 0; i < it.n; ++i) dstf[i] = bias + bf16_to_f32(scratch[std::size_t(i)]);
                    }
                } else if (it.srcs.size() == 1 && ref0->dtype == "F32") {
                    if (ref0->numel() != it.n) {
                        throw std::runtime_error("weights: F32 element count mismatch for " + it.srcs.front());
                    }
                    ref0.file->read(*ref0.tensor, dstf);
                    local_bytes += ref0->bytes;
                    if (bias != 0.0f) {
                        for (std::int32_t i = 0; i < it.n; ++i) dstf[i] += bias;
                    }
                } else {
                    scratch.resize(std::size_t(it.n));
                    read_bf16_concat(model, it.srcs, it.n, scratch.data(), local_bytes);
                    for (std::int32_t i = 0; i < it.n; ++i) {
                        dstf[i] = bias + bf16_to_f32(scratch[std::size_t(i)]);
                    }
                }
            }
        };

        const int workers =
            static_cast<int>(std::min<std::size_t>(std::size_t(nthreads), batch.chunks.size()));
        if (workers <= 1) {
            std::vector<std::uint16_t> scratch;
            std::uint64_t local_bytes = 0;
            for (const auto& ch : batch.chunks) read_chunk(ch, scratch, local_bytes);
            batch_read.store(local_bytes, std::memory_order_relaxed);
        } else {
            auto worker = [&] {
                std::vector<std::uint16_t> scratch;
                std::uint64_t local_bytes = 0;
                try {
                    while (true) {
                        const std::size_t ci = next_c.fetch_add(1, std::memory_order_relaxed);
                        if (ci >= batch.chunks.size()) break;
                        read_chunk(batch.chunks[ci], scratch, local_bytes);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!err) err = std::current_exception();
                }
                batch_read.fetch_add(local_bytes, std::memory_order_relaxed);
            };
            std::vector<std::thread> pool;
            pool.reserve(std::size_t(workers));
            for (int t = 0; t < workers; ++t) pool.emplace_back(worker);
            for (auto& th : pool) th.join();
            if (err) std::rethrow_exception(err);
        }
        bytes_read += batch_read.load();

        // Enqueue GPU H2D + quantize for all chunks in this batch on `stream`.
        for (const auto& ch : batch.chunks) {
            const DensePlanItem& it = plan[ch.plan_idx];
            const auto* src_h       = h_buf + ch.h_off;
            if (it.kind == DenseKind::Fp8Row) {
                auto* d_chunk = static_cast<std::uint8_t*>(d_stage.p) + ch.h_off;
                CUDA_CHECK(cudaMemcpyAsync(d_chunk, src_h, ch.bytes, cudaMemcpyHostToDevice, stream));
                if (options.dense_bf16) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        d16_base + it.bf16_off + std::size_t(ch.row0) * std::size_t(it.k) * 2,
                        d_chunk, ch.bytes, cudaMemcpyDeviceToDevice, stream));
                }
                if (ch.use_h64) {
                    kernels::quantize_bf16_to_int8_h64_row(
                        reinterpret_cast<const __nv_bfloat16*>(d_chunk), ch.rows, it.k,
                        d_base + it.data_off + std::size_t(ch.row0) * std::size_t(it.k),
                        reinterpret_cast<__nv_bfloat16*>(d_base + it.scale_off) + ch.row0, stream);
                } else if (ch.use_int8) {
                    kernels::quantize_bf16_to_int8_row(
                        reinterpret_cast<const __nv_bfloat16*>(d_chunk), ch.rows, it.k,
                        d_base + it.data_off + std::size_t(ch.row0) * std::size_t(it.k),
                        reinterpret_cast<__nv_bfloat16*>(d_base + it.scale_off) + ch.row0, stream);
                } else {
                    kernels::quantize_bf16_to_fp8_row(
                        reinterpret_cast<const __nv_bfloat16*>(d_chunk), ch.rows, it.k,
                        d_base + it.data_off + std::size_t(ch.row0) * std::size_t(it.k),
                        reinterpret_cast<__nv_bfloat16*>(d_base + it.scale_off) + ch.row0, stream);
                }
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_base + it.data_off, src_h, ch.bytes,
                                           cudaMemcpyHostToDevice, stream));
            }
            h2d_bytes += ch.bytes;
        }
        CUDA_CHECK(cudaEventRecord(stage_done[slot], stream));
    }
    // Wave 36B: Build GPU INT4-g128 MMA screen copy of local lm_head shard (~125 MiB, ~1.3 ms).
    {
        static const bool head4r_cfg = [] {
            const char* v = std::getenv("QWENGINE_HEAD4R");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (!strict_head && head4r_cfg && !options.dense_bf16 && w.lm_head_.codes != nullptr &&
            !w.lm_head_.is_int8 && (w.lm_head_.n & 15) == 0 && w.lm_head_.k == 2048) {
            static const bool use_b1 = [] {
                const char* v = std::getenv("QWENGINE_HEAD_B1");
                return v == nullptr || std::atoi(v) != 0;
            }();
            if (use_b1 && w.lm_head_.k == 2048) {
                const std::size_t p_bytes = (kernels::lm_head_b1_planes_bytes(w.lm_head_.n, w.lm_head_.k) + 255u) & ~std::size_t(255u);
                const std::size_t total_b = kernels::lm_head_b1_bytes(w.lm_head_.n, w.lm_head_.k);
                w.lm_head_b1_buf_ = DeviceBuffer(total_b);
                auto* p_ptr = static_cast<uint4*>(w.lm_head_b1_buf_.p);
                auto* s_ptr = reinterpret_cast<__half2*>(static_cast<std::uint8_t*>(w.lm_head_b1_buf_.p) + p_bytes);
                kernels::quantize_fp8_to_lm_head_b1(w.lm_head_.codes, w.lm_head_.scales,
                                                    w.lm_head_.n, w.lm_head_.k, p_ptr, s_ptr, stream);
                w.lm_head_b1_ = kernels::LmHeadB1Weight{p_ptr, s_ptr, w.lm_head_.n, w.lm_head_.k};
            } else {
                const std::size_t q_bytes = (kernels::lm_head_q4_q_bytes(w.lm_head_.n, w.lm_head_.k) + 255u) & ~std::size_t(255u);
                const std::size_t total_b = kernels::lm_head_q4_bytes(w.lm_head_.n, w.lm_head_.k);
                w.lm_head_q4_buf_ = DeviceBuffer(total_b);
                auto* q_ptr = static_cast<uint4*>(w.lm_head_q4_buf_.p);
                auto* s_ptr = reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(w.lm_head_q4_buf_.p) + q_bytes);
                kernels::quantize_fp8_to_lm_head_q4(w.lm_head_.codes, w.lm_head_.scales,
                                                    w.lm_head_.n, w.lm_head_.k, q_ptr, s_ptr, stream);
                w.lm_head_q4_ = kernels::LmHeadQ4Weight{q_ptr, s_ptr, w.lm_head_.n, w.lm_head_.k};
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto t_p1_end = std::chrono::steady_clock::now();
    // 2. Token embedding: place in VRAM when >= 4 GiB headroom remains after dense + experts
    // (eliminates 4x/step PCIe gather latency on 32 GiB GPUs), else host-mapped pinned memory.
    {
        const auto ref = model.at(hfp + "embed_tokens.weight");
        const std::size_t expect_bytes = std::size_t(kVocab) * std::size_t(kHidden) * sizeof(__nv_bfloat16);
        if (ref->dtype != "BF16" || ref->bytes != expect_bytes) {
            throw std::runtime_error("weights: embed_tokens.weight shape/dtype mismatch");
        }
        std::size_t free_vram = 0, total_vram = 0;
        int force_embed_vram = -1;
        if (const char* env = std::getenv("QWENGINE_EMBED_VRAM")) {
            if (std::strcmp(env, "0") == 0) force_embed_vram = 0;
            else if (std::strcmp(env, "1") == 0) force_embed_vram = 1;
        }
        const bool can_vram =
            (force_embed_vram == 1) ||
            (force_embed_vram != 0 &&
             (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) &&
             (free_vram >= expect_bytes + options.embed_vram_reserve));
        if (can_vram) {
            w.embed_dev_ = DeviceBuffer(expect_bytes);
            auto* d_emb  = static_cast<std::uint8_t*>(w.embed_dev_.p);
            int chunk_idx = 0;
            for (std::size_t off = 0; off < expect_bytes; off += kStageBytes, ++chunk_idx) {
                const int slot       = chunk_idx & 1;
                if (chunk_idx >= 2) CUDA_CHECK(cudaEventSynchronize(stage_done[slot]));
                const std::size_t nb = std::min(kStageBytes, expect_bytes - off);
                auto* h_ptr          = static_cast<std::uint8_t*>(h_stage_buf[slot].data());
                const int ew         = std::min(nthreads, 4);
                if (ew <= 1 || nb < (16ULL << 20)) {
                    ref.file->read_range(ref->offset + off, nb, h_ptr);
                } else {
                    std::exception_ptr err;
                    std::mutex err_mu;
                    std::vector<std::thread> pool;
                    pool.reserve(std::size_t(ew));
                    const std::size_t slice = (nb + std::size_t(ew) - 1) / std::size_t(ew);
                    for (int t = 0; t < ew; ++t) {
                        const std::size_t so = std::size_t(t) * slice;
                        if (so >= nb) break;
                        const std::size_t sn = std::min(slice, nb - so);
                        pool.emplace_back([&, so, sn] {
                            try {
                                ref.file->read_range(ref->offset + off + so, sn, h_ptr + so);
                            } catch (...) {
                                std::lock_guard<std::mutex> lk(err_mu);
                                if (!err) err = std::current_exception();
                            }
                        });
                    }
                    for (auto& th : pool) th.join();
                    if (err) std::rethrow_exception(err);
                }
                CUDA_CHECK(cudaMemcpyAsync(d_emb + off, h_ptr, nb, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaEventRecord(stage_done[slot], stream));
                h2d_bytes += nb;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            w.embedding_.host   = nullptr;
            w.embedding_.device = static_cast<const __nv_bfloat16*>(w.embed_dev_.p);
        } else {
            w.embed_ = HostRegion(expect_bytes);
            ref.file->read(*ref.tensor, w.embed_.data());
            if (!w.embed_.register_with_cuda()) {
                throw std::runtime_error("failed to register host embedding table with CUDA");
            }
            w.embedding_.host   = reinterpret_cast<const __nv_bfloat16*>(w.embed_.data());
            w.embedding_.device = static_cast<const __nv_bfloat16*>(w.embed_.device_ptr());
        }
        w.embedding_.rows = kVocab;
        w.embedding_.cols = kHidden;
        bytes_read += expect_bytes;
    }
    const auto t_p2_end = std::chrono::steady_clock::now();

    // 3. Load 40 main layers' NVFP4 routed experts (interleaving gate/up rows into w13),
    //    double-buffering pinned host staging with a persistent worker pool so layer l+1
    //    CPU read+interleave overlaps 100% behind layer l's 432 MiB PCIe H2D transfer.
    {
        PinnedHostBuffer layer_host_0(ExpertLayerBytes::kTotal);
        std::unique_ptr<PinnedHostBuffer> layer_host_1;
        try {
            layer_host_1 = std::make_unique<PinnedHostBuffer>(ExpertLayerBytes::kTotal);
        } catch (...) {
            layer_host_1.reset();
        }
        const int num_bufs     = layer_host_1 ? 2 : 1;
        std::uint8_t* h_bufs[2] = {static_cast<std::uint8_t*>(layer_host_0.data()),
                                   layer_host_1 ? static_cast<std::uint8_t*>(layer_host_1->data())
                                                : static_cast<std::uint8_t*>(layer_host_0.data())};
        auto* d_exps       = static_cast<std::uint8_t*>(w.experts_.p);

        constexpr std::uint64_t kGateCodeRow  = kHidden / 2;   // 1024 B
        constexpr std::uint64_t kGateScaleRow = kHidden / 16;  // 128 B
        constexpr std::uint64_t kGateCodeExp  = std::uint64_t(kExpertInter) * kGateCodeRow;
        constexpr std::uint64_t kGateScaleExp = std::uint64_t(kExpertInter) * kGateScaleRow;
        constexpr std::uint64_t kW13CodeExp   = 2 * kGateCodeExp;
        constexpr std::uint64_t kW13ScaleExp  = 2 * kGateScaleExp;
        constexpr std::uint64_t kW2CodeExp    = std::uint64_t(kHidden) * (kExpertInter / 2);
        constexpr std::uint64_t kW2ScaleExp   = std::uint64_t(kHidden) * (kExpertInter / 16);

        // Persistent worker pool for all 40 layers (avoids 40x thread spawn/join + 320x heap alloc).
        std::mutex job_mu;
        std::condition_variable job_cv, done_cv;
        int cur_epoch            = 0;
        int finished_workers     = 0;
        bool stop_pool           = false;
        std::uint8_t* cur_hlayer = nullptr;
        std::string cur_lpfx;
        std::atomic<int> next_e{0};
        std::atomic<std::uint64_t> layer_read{0};
        std::exception_ptr err;
        std::mutex err_mu;

        std::vector<std::thread> pool;
        pool.reserve(std::size_t(nthreads));
        for (int t = 0; t < nthreads; ++t) {
            pool.emplace_back([&] {
                std::vector<std::uint8_t> gc(kGateCodeExp), uc(kGateCodeExp);
                std::vector<std::uint8_t> gs(kGateScaleExp), us(kGateScaleExp);
                std::vector<std::uint8_t> dc(kTpSize > 1 ? kW2CodeExp * kTpSize : 1);
                std::vector<std::uint8_t> ds(kTpSize > 1 ? kW2ScaleExp * kTpSize : 1);
                int seen_epoch = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(job_mu);
                        job_cv.wait(lk, [&] { return stop_pool || cur_epoch != seen_epoch; });
                        if (stop_pool) return;
                        seen_epoch = cur_epoch;
                    }
                    auto* h_layer  = cur_hlayer;
                    auto* h_w13_c  = h_layer + ExpertLayerBytes::kOffW13Codes;
                    auto* h_w13_s  = h_layer + ExpertLayerBytes::kOffW13Scales;
                    auto* h_w13_gf = reinterpret_cast<float*>(h_layer + ExpertLayerBytes::kOffW13GateF);
                    auto* h_w13_uf = reinterpret_cast<float*>(h_layer + ExpertLayerBytes::kOffW13UpF);
                    auto* h_w2_c   = h_layer + ExpertLayerBytes::kOffW2Codes;
                    auto* h_w2_s   = h_layer + ExpertLayerBytes::kOffW2Scales;
                    auto* h_w2_f   = reinterpret_cast<float*>(h_layer + ExpertLayerBytes::kOffW2F);
                    std::uint64_t local_bytes = 0;
                    try {
                        while (true) {
                            const int e = next_e.fetch_add(1, std::memory_order_relaxed);
                            if (e >= kExperts) break;
                            const std::string ep = cur_lpfx + std::to_string(e) + ".";
                            if constexpr (kTpSize > 1) {
                                auto read_half = [&](const std::string& nm, std::uint64_t hb, std::uint8_t* dst) {
                                    const auto r = model.at(nm);
                                    if (r->bytes != hb * kTpSize) throw std::runtime_error("weights: TP2 expert size mismatch " + nm);
                                    r.file->read_range(r->offset + std::uint64_t(tp_rank) * hb, hb, dst);
                                    local_bytes += hb;
                                };
                                read_half(ep + "gate_proj.weight", kGateCodeExp, gc.data());
                                read_half(ep + "up_proj.weight", kGateCodeExp, uc.data());
                                read_half(ep + "gate_proj.weight_scale", kGateScaleExp, gs.data());
                                read_half(ep + "up_proj.weight_scale", kGateScaleExp, us.data());
                            } else {
                                read_single_u8(model, ep + "gate_proj.weight", kGateCodeExp, gc.data(), local_bytes);
                                read_single_u8(model, ep + "up_proj.weight", kGateCodeExp, uc.data(), local_bytes);
                                read_single_u8(model, ep + "gate_proj.weight_scale", kGateScaleExp, gs.data(), local_bytes);
                                read_single_u8(model, ep + "up_proj.weight_scale", kGateScaleExp, us.data(), local_bytes);
                            }
                            h_w13_gf[e] = read_scalar_f32(model, ep + "gate_proj.weight_scale_2", local_bytes);
                            h_w13_uf[e] = read_scalar_f32(model, ep + "up_proj.weight_scale_2", local_bytes);

                            std::uint8_t* c_dst = h_w13_c + std::uint64_t(e) * kW13CodeExp;
                            std::uint8_t* s_dst = h_w13_s + std::uint64_t(e) * kW13ScaleExp;
                            for (int r = 0; r < kExpertInter; ++r) {
                                std::memcpy(c_dst + std::uint64_t(2 * r) * kGateCodeRow,
                                            gc.data() + std::uint64_t(r) * kGateCodeRow, kGateCodeRow);
                                std::memcpy(c_dst + std::uint64_t(2 * r + 1) * kGateCodeRow,
                                            uc.data() + std::uint64_t(r) * kGateCodeRow, kGateCodeRow);
                                std::memcpy(s_dst + std::uint64_t(2 * r) * kGateScaleRow,
                                            gs.data() + std::uint64_t(r) * kGateScaleRow, kGateScaleRow);
                                std::memcpy(s_dst + std::uint64_t(2 * r + 1) * kGateScaleRow,
                                            us.data() + std::uint64_t(r) * kGateScaleRow, kGateScaleRow);
                            }

                            if constexpr (kTpSize > 1) {
                                read_single_u8(model, ep + "down_proj.weight", kW2CodeExp * kTpSize, dc.data(), local_bytes);
                                read_single_u8(model, ep + "down_proj.weight_scale", kW2ScaleExp * kTpSize, ds.data(), local_bytes);
                                constexpr std::uint64_t kLocalC = kExpertInter / 2;   // 128
                                constexpr std::uint64_t kFullC  = kLocalC * kTpSize;  // 256
                                constexpr std::uint64_t kLocalS = kExpertInter / 16;  // 16
                                constexpr std::uint64_t kFullS  = kLocalS * kTpSize;  // 32
                                std::uint8_t* dst_c = h_w2_c + std::uint64_t(e) * kW2CodeExp;
                                std::uint8_t* dst_s = h_w2_s + std::uint64_t(e) * kW2ScaleExp;
                                const std::uint64_t off_c = std::uint64_t(tp_rank) * kLocalC;
                                const std::uint64_t off_s = std::uint64_t(tp_rank) * kLocalS;
                                for (int r = 0; r < kHidden; ++r) {
                                    std::memcpy(dst_c + std::uint64_t(r) * kLocalC, dc.data() + std::uint64_t(r) * kFullC + off_c, kLocalC);
                                    std::memcpy(dst_s + std::uint64_t(r) * kLocalS, ds.data() + std::uint64_t(r) * kFullS + off_s, kLocalS);
                                }
                            } else {
                                read_single_u8(model, ep + "down_proj.weight", kW2CodeExp,
                                               h_w2_c + std::uint64_t(e) * kW2CodeExp, local_bytes);
                                read_single_u8(model, ep + "down_proj.weight_scale", kW2ScaleExp,
                                               h_w2_s + std::uint64_t(e) * kW2ScaleExp, local_bytes);
                            }
                            h_w2_f[e] = read_scalar_f32(model, ep + "down_proj.weight_scale_2", local_bytes);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!err) err = std::current_exception();
                    }
                    layer_read.fetch_add(local_bytes, std::memory_order_relaxed);
                    {
                        std::lock_guard<std::mutex> lk(job_mu);
                        if (++finished_workers == nthreads) done_cv.notify_one();
                    }
                }
            });
        }

        struct PoolGuard {
            std::mutex& mu;
            std::condition_variable& cv;
            bool& stop;
            std::vector<std::thread>& threads;
            ~PoolGuard() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    stop = true;
                }
                cv.notify_all();
                for (auto& th : threads) {
                    if (th.joinable()) th.join();
                }
            }
        } pool_guard{job_mu, job_cv, stop_pool, pool};

        for (int l = 0; l < kLayers; ++l) {
            const int slot = (num_bufs == 2) ? (l & 1) : 0;
            if (l >= num_bufs) CUDA_CHECK(cudaEventSynchronize(stage_done[slot]));
            {
                std::lock_guard<std::mutex> lk(job_mu);
                cur_hlayer       = h_bufs[slot];
                cur_lpfx         = hfp + "layers." + std::to_string(l) + ".mlp.experts.";
                finished_workers = 0;
                next_e.store(0, std::memory_order_relaxed);
                layer_read.store(0, std::memory_order_relaxed);
                ++cur_epoch;
            }
            job_cv.notify_all();
            {
                std::unique_lock<std::mutex> lk(job_mu);
                done_cv.wait(lk, [&] { return finished_workers == nthreads; });
            }
            if (err) std::rethrow_exception(err);

            std::uint8_t* d_layer = d_exps + std::uint64_t(l) * ExpertLayerBytes::kTotal;
            CUDA_CHECK(cudaMemcpyAsync(d_layer, h_bufs[slot], ExpertLayerBytes::kTotal,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(stage_done[slot], stream));
            w.layers_[std::size_t(l)].experts = bind_experts(d_layer);
            bytes_read += layer_read.load();
            h2d_bytes += ExpertLayerBytes::kTotal;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    auto& h_stage = h_stage_buf[0];

    // 4. Quantize MTP's 256 experts to NVFP4 on GPU (supports both fused BF16 gate_up_proj/down_proj
    // and per-expert FP8-E4M3 block-128 weight + weight_scale_inv checkpoints).
    if (has_mtp) {
        auto* d_mtp = static_cast<std::uint8_t*>(w.experts_.p) +
                      std::uint64_t(kLayers) * ExpertLayerBytes::kTotal;
        if (model.contains("mtp.layers.0.mlp.experts.gate_up_proj")) {
            constexpr int kBatch = 32;
            {
                const auto ref = model.at("mtp.layers.0.mlp.experts.gate_up_proj");
                const std::uint64_t exp_bytes =
                    std::uint64_t(2 * kExpertInter) * kHidden * sizeof(__nv_bfloat16);
                if (ref->dtype != "BF16" || ref->bytes != std::uint64_t(kExperts) * exp_bytes) {
                    throw std::runtime_error("weights: mtp gate_up_proj shape/dtype mismatch");
                }
                for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                    const int cnt = std::min(kBatch, kExperts - e0);
                    const std::uint64_t nb = std::uint64_t(cnt) * exp_bytes;
                    ref.file->read_range(ref->offset + std::uint64_t(e0) * exp_bytes, nb,
                                         h_stage.data());
                    CUDA_CHECK(cudaMemcpyAsync(d_stage.p, h_stage.data(), nb,
                                               cudaMemcpyHostToDevice, stream));
                    kernels::quantize_bf16_to_nvfp4_experts(
                        static_cast<const __nv_bfloat16*>(d_stage.p), cnt, 2 * kExpertInter,
                        kHidden, /*interleave_gate_up=*/true,
                        d_mtp + ExpertLayerBytes::kOffW13Codes +
                            std::uint64_t(e0) * (2 * kExpertInter) * (kHidden / 2),
                        d_mtp + ExpertLayerBytes::kOffW13Scales +
                            std::uint64_t(e0) * (2 * kExpertInter) * (kHidden / 16),
                        reinterpret_cast<float*>(d_mtp + ExpertLayerBytes::kOffW13GateF) + e0,
                        stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    bytes_read += nb;
                    h2d_bytes += nb;
                }
                // Same tensor factor for gate and up since gate_up_proj was quantized as one tensor.
                CUDA_CHECK(cudaMemcpyAsync(d_mtp + ExpertLayerBytes::kOffW13UpF,
                                           d_mtp + ExpertLayerBytes::kOffW13GateF,
                                           std::size_t(kExperts) * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
            {
                const auto ref = model.at("mtp.layers.0.mlp.experts.down_proj");
                const std::uint64_t exp_bytes =
                    std::uint64_t(kHidden) * kExpertInter * sizeof(__nv_bfloat16);
                if (ref->dtype != "BF16" || ref->bytes != std::uint64_t(kExperts) * exp_bytes) {
                    throw std::runtime_error("weights: mtp down_proj shape/dtype mismatch");
                }
                for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                    const int cnt = std::min(kBatch, kExperts - e0);
                    const std::uint64_t nb = std::uint64_t(cnt) * exp_bytes;
                    ref.file->read_range(ref->offset + std::uint64_t(e0) * exp_bytes, nb,
                                         h_stage.data());
                    CUDA_CHECK(cudaMemcpyAsync(d_stage.p, h_stage.data(), nb,
                                               cudaMemcpyHostToDevice, stream));
                    kernels::quantize_bf16_to_nvfp4_experts(
                        static_cast<const __nv_bfloat16*>(d_stage.p), cnt, kHidden, kExpertInter,
                        /*interleave_gate_up=*/false,
                        d_mtp + ExpertLayerBytes::kOffW2Codes +
                            std::uint64_t(e0) * kHidden * (kExpertInter / 2),
                        d_mtp + ExpertLayerBytes::kOffW2Scales +
                            std::uint64_t(e0) * kHidden * (kExpertInter / 16),
                        reinterpret_cast<float*>(d_mtp + ExpertLayerBytes::kOffW2F) + e0, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    bytes_read += nb;
                    h2d_bytes += nb;
                }
            }
        } else if (model.contains("mtp.layers.0.mlp.experts.0.gate_proj.weight") &&
                   model.at("mtp.layers.0.mlp.experts.0.gate_proj.weight")->dtype == "BF16") {
            constexpr int kBatch = 32;
            const int nthreads = std::clamp(options.read_threads, 1, 16);
            auto* h_base = static_cast<std::uint8_t*>(h_stage.data());
            {
                const std::uint64_t half_bytes =
                    std::uint64_t(kExpertInter) * kHidden * sizeof(__nv_bfloat16);
                const std::uint64_t exp_bytes = 2 * half_bytes;
                for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                    const int cnt = std::min(kBatch, kExperts - e0);
                    const std::uint64_t nb = std::uint64_t(cnt) * exp_bytes;
                    std::atomic<int> next_i{0};
                    std::exception_ptr err;
                    std::mutex err_mu;
                    auto worker = [&] {
                        try {
                            while (true) {
                                const int i = next_i.fetch_add(1, std::memory_order_relaxed);
                                if (i >= cnt) break;
                                const std::string pfx = "mtp.layers.0.mlp.experts." +
                                                        std::to_string(e0 + i) + ".";
                                const auto gref = model.at(pfx + "gate_proj.weight");
                                const auto uref = model.at(pfx + "up_proj.weight");
                                if (gref->dtype != "BF16" || gref->bytes != half_bytes ||
                                    uref->dtype != "BF16" || uref->bytes != half_bytes) {
                                    throw std::runtime_error("weights: unexpected MTP BF16 gate/up " + pfx);
                                }
                                gref.file->read(*gref.tensor, h_base + std::uint64_t(i) * exp_bytes);
                                uref.file->read(*uref.tensor, h_base + std::uint64_t(i) * exp_bytes + half_bytes);
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            if (!err) err = std::current_exception();
                        }
                    };
                    std::vector<std::thread> pool;
                    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
                    for (auto& th : pool) th.join();
                    if (err) std::rethrow_exception(err);

                    CUDA_CHECK(cudaMemcpyAsync(d_stage.p, h_stage.data(), nb,
                                               cudaMemcpyHostToDevice, stream));
                    kernels::quantize_bf16_to_nvfp4_experts(
                        static_cast<const __nv_bfloat16*>(d_stage.p), cnt, 2 * kExpertInter,
                        kHidden, /*interleave_gate_up=*/true,
                        d_mtp + ExpertLayerBytes::kOffW13Codes +
                            std::uint64_t(e0) * (2 * kExpertInter) * (kHidden / 2),
                        d_mtp + ExpertLayerBytes::kOffW13Scales +
                            std::uint64_t(e0) * (2 * kExpertInter) * (kHidden / 16),
                        reinterpret_cast<float*>(d_mtp + ExpertLayerBytes::kOffW13GateF) + e0,
                        stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    bytes_read += nb;
                    h2d_bytes += nb;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_mtp + ExpertLayerBytes::kOffW13UpF,
                                           d_mtp + ExpertLayerBytes::kOffW13GateF,
                                           std::size_t(kExperts) * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
            {
                const std::uint64_t exp_bytes =
                    std::uint64_t(kHidden) * kExpertInter * sizeof(__nv_bfloat16);
                for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                    const int cnt = std::min(kBatch, kExperts - e0);
                    const std::uint64_t nb = std::uint64_t(cnt) * exp_bytes;
                    std::atomic<int> next_i{0};
                    std::exception_ptr err;
                    std::mutex err_mu;
                    auto worker = [&] {
                        try {
                            while (true) {
                                const int i = next_i.fetch_add(1, std::memory_order_relaxed);
                                if (i >= cnt) break;
                                const std::string pfx = "mtp.layers.0.mlp.experts." +
                                                        std::to_string(e0 + i) + ".";
                                const auto dref = model.at(pfx + "down_proj.weight");
                                if (dref->dtype != "BF16" || dref->bytes != exp_bytes) {
                                    throw std::runtime_error("weights: unexpected MTP BF16 down " + pfx);
                                }
                                dref.file->read(*dref.tensor, h_base + std::uint64_t(i) * exp_bytes);
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            if (!err) err = std::current_exception();
                        }
                    };
                    std::vector<std::thread> pool;
                    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
                    for (auto& th : pool) th.join();
                    if (err) std::rethrow_exception(err);

                    CUDA_CHECK(cudaMemcpyAsync(d_stage.p, h_stage.data(), nb,
                                               cudaMemcpyHostToDevice, stream));
                    kernels::quantize_bf16_to_nvfp4_experts(
                        static_cast<const __nv_bfloat16*>(d_stage.p), cnt, kHidden, kExpertInter,
                        /*interleave_gate_up=*/false,
                        d_mtp + ExpertLayerBytes::kOffW2Codes +
                            std::uint64_t(e0) * kHidden * (kExpertInter / 2),
                        d_mtp + ExpertLayerBytes::kOffW2Scales +
                            std::uint64_t(e0) * kHidden * (kExpertInter / 16),
                        reinterpret_cast<float*>(d_mtp + ExpertLayerBytes::kOffW2F) + e0, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    bytes_read += nb;
                    h2d_bytes += nb;
                }
            }
        } else if (model.contains("mtp.layers.0.mlp.experts.0.gate_proj.weight")) {
            const int nthreads = std::clamp(options.read_threads, 1, 16);
            auto quant_mtp_fp8 = [&](const char* proj, std::int32_t n, std::int32_t k,
                                     std::int32_t dst_stride, std::int32_t dst_off,
                                     std::uint8_t* dst_codes, std::uint8_t* dst_scales,
                                     float* dst_factors) {
                constexpr int kBatch              = 64;
                const std::uint64_t code_exp      = std::uint64_t(n) * std::uint64_t(k);
                const std::uint64_t scale_elems   = std::uint64_t(n / 128) * std::uint64_t(k / 128);
                const std::uint64_t scale_exp     = scale_elems * sizeof(float);
                const std::uint64_t dst_n         = std::uint64_t(n) * std::uint64_t(dst_stride);
                const std::uint64_t dst_code_exp  = dst_n * std::uint64_t(k / 2);
                const std::uint64_t dst_scale_exp = dst_n * std::uint64_t(k / 16);
                auto* h_base                      = static_cast<std::uint8_t*>(h_stage.data());
                auto* d_base_stg                  = static_cast<std::uint8_t*>(d_stage.p);

                for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                    const int cnt                 = std::min(kBatch, kExperts - e0);
                    const std::uint64_t codes_nb  = std::uint64_t(cnt) * code_exp;
                    const std::uint64_t scale_off = align_up_u64(codes_nb);
                    const std::uint64_t total_nb  = scale_off + std::uint64_t(cnt) * scale_exp;

                    std::atomic<int> next_i{0};
                    std::atomic<std::uint64_t> batch_read{0};
                    std::exception_ptr err;
                    std::mutex err_mu;
                    auto worker = [&] {
                        std::uint64_t local_bytes = 0;
                        try {
                            while (true) {
                                const int i = next_i.fetch_add(1, std::memory_order_relaxed);
                                if (i >= cnt) break;
                                const std::string pfx = "mtp.layers.0.mlp.experts." +
                                                        std::to_string(e0 + i) + "." + proj + ".";
                                const auto wref = model.at(pfx + "weight");
                                if (wref->dtype != "F8_E4M3" || wref->bytes != code_exp) {
                                    throw std::runtime_error("weights: unexpected MTP FP8 tensor " +
                                                             pfx + "weight");
                                }
                                wref.file->read(*wref.tensor, h_base + std::uint64_t(i) * code_exp);
                                local_bytes += wref->bytes;

                                const auto sref = model.at(pfx + "weight_scale_inv");
                                if (sref->dtype != "F32" || sref->bytes != scale_exp) {
                                    throw std::runtime_error("weights: unexpected MTP FP8 scale " +
                                                             pfx + "weight_scale_inv");
                                }
                                sref.file->read(*sref.tensor,
                                                h_base + scale_off + std::uint64_t(i) * scale_exp);
                                local_bytes += sref->bytes;
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            if (!err) err = std::current_exception();
                        }
                        batch_read.fetch_add(local_bytes, std::memory_order_relaxed);
                    };
                    std::vector<std::thread> pool;
                    pool.reserve(std::size_t(nthreads));
                    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
                    for (auto& th : pool) th.join();
                    if (err) std::rethrow_exception(err);

                    CUDA_CHECK(cudaMemcpyAsync(d_base_stg, h_base, total_nb, cudaMemcpyHostToDevice,
                                               stream));
                    kernels::quantize_fp8_block128_to_nvfp4_experts(
                        d_base_stg, reinterpret_cast<const float*>(d_base_stg + scale_off), cnt, n,
                        k, dst_stride, dst_off, dst_codes + std::uint64_t(e0) * dst_code_exp,
                        dst_scales + std::uint64_t(e0) * dst_scale_exp, dst_factors + e0, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    bytes_read += batch_read.load();
                    h2d_bytes += total_nb;
                }
            };
            quant_mtp_fp8("gate_proj", kExpertInter, kHidden, 2, 0,
                          d_mtp + ExpertLayerBytes::kOffW13Codes,
                          d_mtp + ExpertLayerBytes::kOffW13Scales,
                          reinterpret_cast<float*>(d_mtp + ExpertLayerBytes::kOffW13GateF));
            quant_mtp_fp8("up_proj", kExpertInter, kHidden, 2, 1,
                          d_mtp + ExpertLayerBytes::kOffW13Codes,
                          d_mtp + ExpertLayerBytes::kOffW13Scales,
                          reinterpret_cast<float*>(d_mtp + ExpertLayerBytes::kOffW13UpF));
            quant_mtp_fp8("down_proj", kHidden, kExpertInter, 1, 0,
                          d_mtp + ExpertLayerBytes::kOffW2Codes,
                          d_mtp + ExpertLayerBytes::kOffW2Scales,
                          reinterpret_cast<float*>(d_mtp + ExpertLayerBytes::kOffW2F));
        } else {
            throw std::runtime_error(
                "weights: unsupported MTP expert layout (expected fused BF16 or per-expert FP8)");
        }
        w.mtp_.experts = bind_experts(d_mtp);
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    w.stats_.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    w.stats_.bytes_read   = bytes_read;
    w.stats_.h2d_bytes    = h2d_bytes;
    w.stats_.dense_vram   = w.dense_.bytes + w.bf16_.bytes;
    w.stats_.experts_vram = std::uint64_t(kLayers) * ExpertLayerBytes::kTotal;
    w.stats_.mtp_vram     = has_mtp ? ExpertLayerBytes::kTotal : 0;

    spdlog::info("loaded Qwen4-35B-A3B in {:.2f}s (dense {:.2f}s, embed {:.2f}s, experts {:.2f}s): dense {:.2f} GiB, experts {:.2f} GiB, mtp {:.2f} GiB, embed {:.2f} GiB ({})",
                 w.stats_.load_seconds,
                 std::chrono::duration<double>(t_p1_end - t0).count(),
                 std::chrono::duration<double>(t_p2_end - t_p1_end).count(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p2_end).count(),
                 double(w.stats_.dense_vram) / double(1ull << 30),
                 double(w.stats_.experts_vram) / double(1ull << 30),
                 double(w.stats_.mtp_vram) / double(1ull << 30),
                 double(w.embed_dev_.bytes ? w.embed_dev_.bytes : w.embed_.size()) / double(1ull << 30),
                 w.embed_dev_.bytes ? "vram" : "host");
    return w;
}

void ModelWeights::build_draft_head(const std::vector<std::int32_t>& vocab, cudaStream_t stream) {
    if (vocab.empty()) return;
    const std::int32_t rows   = static_cast<std::int32_t>(vocab.size());
    const std::uint64_t cb    = align_up_u64(std::uint64_t(rows) * std::uint64_t(kHidden));
    const std::uint64_t sb    = align_up_u64(std::uint64_t(rows) * sizeof(__nv_bfloat16));
    const std::uint64_t vb    = align_up_u64(std::uint64_t(rows) * sizeof(std::int32_t));
    draft_ = DeviceBuffer(cb + sb + vb);
    auto* base  = static_cast<std::uint8_t*>(draft_.p);
    auto* codes = base;
    auto* scales = reinterpret_cast<__nv_bfloat16*>(base + cb);
    auto* d_voc  = reinterpret_cast<std::int32_t*>(base + cb + sb);
    CUDA_CHECK(cudaMemcpyAsync(d_voc, vocab.data(), std::size_t(rows) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    const auto& lh = lm_head_full();
    const bool df_int8_cfg = [] {
        if (const char* d = std::getenv("QWENGINE_DFLASH_INT8"); d != nullptr && *d != '\0') {
            return std::atoi(d) == 1;
        }
        const char* dense = std::getenv("QWENGINE_DENSE_INT8");
        return dense != nullptr && std::atoi(dense) != 0;
    }();
    const bool df_h64_cfg = [] {
        const char* v = std::getenv("QWENGINE_DENSE_INT8_H64");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool use_int8 = df_int8_cfg && df_h64_cfg && !lh.is_int8 &&
                          (rows == 8192 || rows == 16384 || rows == 32768 || rows == 49152);
    if (use_int8) {
        DeviceBuffer tmp_bf16(std::uint64_t(rows) * std::uint64_t(kHidden) * sizeof(__nv_bfloat16));
        auto* d_bf16 = static_cast<__nv_bfloat16*>(tmp_bf16.p);
        gather_fp8_rows_to_bf16(lh.codes, lh.scales, d_voc, rows, kHidden, d_bf16, stream);
        kernels::quantize_bf16_to_int8_h64_row(d_bf16, rows, kHidden, codes, scales, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        draft_head_ = {codes, scales, nullptr, rows, kHidden, true, true};
    } else {
        gather_fp8_rows(lh.codes, lh.scales, d_voc, rows, kHidden, codes, scales, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        draft_head_ = {codes, scales, nullptr, rows, kHidden};
    }
    draft_vocab_ = d_voc;
}

void ModelWeights::attach_peer_draft_weights(const Fp8Weight& peer_draft_head,
                                             const std::int32_t* peer_draft_vocab,
                                             const Fp8Weight& peer_lm_head_full,
                                             cudaStream_t stream) {
    if (!peer_draft_head.codes || !peer_draft_head.scales || !peer_draft_vocab ||
        peer_draft_head.n <= 0) {
        return;
    }
    const std::int32_t rows = peer_draft_head.n;
    const std::uint64_t cb  = align_up_u64(std::uint64_t(rows) * std::uint64_t(peer_draft_head.k));
    const std::uint64_t sb  = align_up_u64(std::uint64_t(rows) * sizeof(__nv_bfloat16));
    const std::uint64_t vb  = align_up_u64(std::uint64_t(rows) * sizeof(std::int32_t));
    draft_                  = DeviceBuffer(cb + sb + vb);
    auto* base              = static_cast<std::uint8_t*>(draft_.p);
    auto* codes             = base;
    auto* scales            = reinterpret_cast<__nv_bfloat16*>(base + cb);
    auto* d_voc             = reinterpret_cast<std::int32_t*>(base + cb + sb);
    CUDA_CHECK(cudaMemcpyAsync(codes, peer_draft_head.codes,
                               std::size_t(rows) * std::size_t(peer_draft_head.k),
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(scales, peer_draft_head.scales,
                               std::size_t(rows) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_voc, peer_draft_vocab, std::size_t(rows) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    draft_head_   = {codes, scales, nullptr, rows, peer_draft_head.k, peer_draft_head.is_int8,
                     peer_draft_head.is_h64};
    draft_vocab_  = d_voc;
    lm_head_full_ = peer_lm_head_full;
}

void ModelWeights::update_fp8_weight(const Fp8Weight& target, const __nv_bfloat16* d_bf16,
                                     cudaStream_t stream) {
    if (!target.codes || !target.scales) {
        throw std::invalid_argument("update_fp8_weight: null target");
    }
    if (target.bf16) {
        CUDA_CHECK(cudaMemcpyAsync(
            const_cast<__nv_bfloat16*>(target.bf16), d_bf16,
            std::size_t(target.n) * std::size_t(target.k) * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));
    }
    if (target.is_int8 && target.is_h64) {
        kernels::quantize_bf16_to_int8_h64_row(d_bf16, target.n, target.k,
                                               const_cast<std::uint8_t*>(target.codes),
                                               const_cast<__nv_bfloat16*>(target.scales), stream);
    } else if (target.is_int8) {
        kernels::quantize_bf16_to_int8_row(d_bf16, target.n, target.k,
                                           const_cast<std::uint8_t*>(target.codes),
                                           const_cast<__nv_bfloat16*>(target.scales), stream);
    } else {
        kernels::quantize_bf16_to_fp8_row(d_bf16, target.n, target.k,
                                          const_cast<std::uint8_t*>(target.codes),
                                          const_cast<__nv_bfloat16*>(target.scales), stream);
    }
}

std::uint64_t ModelWeights::expert_layer_bytes() noexcept { return ExpertLayerBytes::kTotal; }

kernels::Nvfp4Experts ModelWeights::bind_expert_layer(void* base) noexcept {
    return bind_experts(static_cast<std::uint8_t*>(base));
}

const void* ModelWeights::expert_layer_raw(int i) const noexcept {
    return static_cast<const std::uint8_t*>(experts_.p) +
           static_cast<std::uint64_t>(i) * ExpertLayerBytes::kTotal;
}

void ModelWeights::init_cp_peer_dense(const ModelWeights& peer, cudaStream_t stream) {
    if (cp_peer_dense_.bytes != 0) return;
    struct CopyJob { const void* src; std::uint64_t off; std::uint64_t bytes; };
    std::vector<CopyJob> jobs;
    jobs.reserve(512);
    std::uint64_t cur = 0;
    auto stage = [&](const void* src, std::uint64_t bytes) -> std::uint64_t {
        const std::uint64_t off = align_up_u64(cur);
        cur = off + bytes;
        jobs.push_back({src, off, bytes});
        return off;
    };
    struct Fp8Off { std::uint64_t c = 0, s = 0, b = 0; Fp8Weight meta; };
    struct Bf16Off { std::uint64_t d = 0; Bf16Weight meta; };
    struct F32Off { std::uint64_t d = 0; F32Weight meta; };
    auto plan_fp8 = [&](const Fp8Weight& w) {
        Fp8Off o;
        o.meta = w;
        if (w.codes) o.c = stage(w.codes, std::uint64_t(w.n) * std::uint64_t(w.k));
        if (w.scales) o.s = stage(w.scales, std::uint64_t(w.n) * sizeof(__nv_bfloat16));
        if (w.bf16) o.b = stage(w.bf16, std::uint64_t(w.n) * std::uint64_t(w.k) * sizeof(__nv_bfloat16));
        return o;
    };
    auto plan_bf16 = [&](const Bf16Weight& w) {
        Bf16Off o;
        o.meta = w;
        if (w.data) o.d = stage(w.data, std::uint64_t(w.n) * std::uint64_t(w.k) * sizeof(__nv_bfloat16));
        return o;
    };
    auto plan_f32 = [&](const F32Weight& w) {
        F32Off o;
        o.meta = w;
        if (w.data) o.d = stage(w.data, std::uint64_t(w.count) * sizeof(float));
        return o;
    };
    struct LayerOff {
        bool qsa = false;
        Fp8Off g_qkvz, g_out; Bf16Off g_ab; F32Off g_conv, g_alog, g_dt;
        Fp8Off q_qkv, q_o;
        Fp8Off m_sgu, m_sd;
    };
    std::array<LayerOff, dims::kLayers> offs{};
    for (int l = 0; l < dims::kLayers; ++l) {
        const LayerWeights& pl = peer.layer(l);
        LayerOff& lo = offs[std::size_t(l)];
        lo.qsa = pl.qsa;
        if (pl.qsa) {
            lo.q_qkv = plan_fp8(pl.attn.qkv);
            lo.q_o   = plan_fp8(pl.attn.o);
        } else {
            lo.g_qkvz = plan_fp8(pl.gdn.qkvz);
            lo.g_ab   = plan_bf16(pl.gdn.ab);
            lo.g_conv = plan_f32(pl.gdn.conv);
            lo.g_alog = plan_f32(pl.gdn.A_log);
            lo.g_dt   = plan_f32(pl.gdn.dt_bias);
            lo.g_out  = plan_fp8(pl.gdn.out);
        }
        lo.m_sgu = plan_fp8(pl.moe.shared_gate_up);
        lo.m_sd  = plan_fp8(pl.moe.shared_down);
    }
    cp_peer_dense_ = DeviceBuffer(align_up_u64(cur));
    auto* base = static_cast<std::uint8_t*>(cp_peer_dense_.p);
    for (const auto& j : jobs) {
        CUDA_CHECK(cudaMemcpyAsync(base + j.off, j.src, j.bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto bind_fp8 = [&](const Fp8Off& o) {
        Fp8Weight w = o.meta;
        if (w.codes)  w.codes  = base + o.c;
        if (w.scales) w.scales = reinterpret_cast<const __nv_bfloat16*>(base + o.s);
        if (w.bf16)   w.bf16   = reinterpret_cast<const __nv_bfloat16*>(base + o.b);
        return w;
    };
    auto bind_bf16 = [&](const Bf16Off& o) {
        Bf16Weight w = o.meta;
        if (w.data) w.data = reinterpret_cast<const __nv_bfloat16*>(base + o.d);
        return w;
    };
    auto bind_f32 = [&](const F32Off& o) {
        F32Weight w = o.meta;
        if (w.data) w.data = reinterpret_cast<const float*>(base + o.d);
        return w;
    };
    for (int l = 0; l < dims::kLayers; ++l) {
        LayerWeights& dst = peer_layers_[std::size_t(l)];
        dst = layers_[std::size_t(l)];  // copy replicated norms, GR, router, idx_qk
        const LayerOff& lo = offs[std::size_t(l)];
        if (lo.qsa) {
            dst.attn.qkv = bind_fp8(lo.q_qkv);
            dst.attn.o   = bind_fp8(lo.q_o);
        } else {
            dst.gdn.qkvz    = bind_fp8(lo.g_qkvz);
            dst.gdn.ab      = bind_bf16(lo.g_ab);
            dst.gdn.conv    = bind_f32(lo.g_conv);
            dst.gdn.A_log   = bind_f32(lo.g_alog);
            dst.gdn.dt_bias = bind_f32(lo.g_dt);
            dst.gdn.out     = bind_fp8(lo.g_out);
        }
        dst.moe.shared_gate_up = bind_fp8(lo.m_sgu);
        dst.moe.shared_down    = bind_fp8(lo.m_sd);
        peer_expert_raw_[std::size_t(l)] = peer.expert_layer_raw(l);
    }
    const char* res_env = std::getenv("QWENGINE_CP_RES_LAYERS");
    int want_res = (res_env && *res_env) ? std::atoi(res_env) : dims::kLayers;
    if (want_res > 0) {
        want_res = std::min<int>(want_res, dims::kLayers);
        std::size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const std::size_t keep_b = 1536ull << 20;
        const int fit = (free_b > keep_b) ? int((free_b - keep_b) / ExpertLayerBytes::kTotal) : 0;
        cp_peer_res_layers_ = std::min(want_res, fit);
        if (cp_peer_res_layers_ > 0) {
            cp_peer_res_experts_ = DeviceBuffer(std::uint64_t(cp_peer_res_layers_) * ExpertLayerBytes::kTotal);
            auto* rbase = static_cast<std::uint8_t*>(cp_peer_res_experts_.p);
            for (int l = 0; l < cp_peer_res_layers_; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(rbase + std::uint64_t(l) * ExpertLayerBytes::kTotal,
                                           peer_expert_raw_[std::size_t(l)], ExpertLayerBytes::kTotal,
                                           cudaMemcpyDeviceToDevice, stream));
                peer_layers_[std::size_t(l)].experts = bind_experts(rbase + std::uint64_t(l) * ExpertLayerBytes::kTotal);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

void ModelWeights::update_bf16_weight(const Bf16Weight& target, const __nv_bfloat16* d_bf16,
                                      cudaStream_t stream) {
    if (!target.data) {
        throw std::invalid_argument("update_bf16_weight: null target");
    }
    CUDA_CHECK(cudaMemcpyAsync(
        const_cast<__nv_bfloat16*>(target.data), d_bf16,
        std::size_t(target.n) * std::size_t(target.k) * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, stream));
}

}  // namespace qwengine::model
