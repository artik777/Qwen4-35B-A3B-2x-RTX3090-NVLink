#include "model/step_graph.h"
#include "kernels/comm/nvlink_tp2.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

struct DevLayout {
    std::size_t in, out, scratch, dists, config, counts, x_ar, total;
};

DevLayout dev_layout() {
    DevLayout l{};
    std::size_t off = 0;
    l.in      = off; off = align_up(off + sizeof(StepInDev));
    l.out     = off; off = align_up(off + sizeof(StepOutDev));
    l.scratch = off; off = align_up(off + sizeof(StepScratch));
    l.dists   = off; off = align_up(off + sizeof(StepDraftDists));
    l.config  = off; off = align_up(off + sizeof(k::SamplingConfig));
    l.counts  = off; off = align_up(off + sizeof(int32_t) * dims::kVocab);
    l.x_ar    = off; off = align_up(off + sizeof(float) * dims::kStreamHidden);
    l.total   = off;
    return l;
}

constexpr int32_t kDraftPositionOffset = 2;

}  // namespace

StepRunner::StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics,
                       bool dflash)
    : rt_(rt),
      use_graphs_(use_graphs),
      mtp_(mtp),
      dflash_(dflash),
      dmtp_(dflash && rt.has_dmtp()),
      logit_diagnostics_(logit_diagnostics),
      step_slots_(static_cast<std::size_t>(std::max<int32_t>(1, rt.slot_count()))) {
    if (mtp_ && dflash_) {
        throw std::invalid_argument("StepRunner: MTP and DFlash2 are mutually exclusive");
    }
    if (mtp_ && !rt_.options().mtp) {
        throw std::invalid_argument("StepRunner: MTP requires runtime MTP");
    }
    if (dflash_ && !rt_.has_dflash() && !rt_.has_dmtp()) {
        throw std::invalid_argument("StepRunner: DFlash2 requires runtime DFlash2 or DMTP");
    }
    {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sms > 42) {
            bg_fold_ctas_ = std::max(128, sms - 42);
        }
    }
    const DevLayout l         = dev_layout();
    const std::size_t host_sz = align_up(sizeof(StepInDev)) + align_up(sizeof(StepOutDev)) + 64;
    for (auto& ss : step_slots_) {
        ss.dev = DeviceBuffer(l.total);
        ss.dev.fill(0);
        ss.host = MappedHostBuffer(host_sz);
        auto* ple_ready = reinterpret_cast<volatile uint32_t*>(
            static_cast<unsigned char*>(ss.host.data()) + align_up(sizeof(StepInDev)) +
            align_up(sizeof(StepOutDev)));
        *ple_ready = 0u;
    }
    if (const char* env = std::getenv("QWENGINE_ASYNC_PLE")) {
        async_ple_ = (std::atoi(env) != 0);
    }
    for (int32_t i = 0; i < static_cast<int32_t>(step_slots_.size()); ++i) {
        active_slot_ = i;
        bind_slot_ptrs(i);
        set_sampling(k::SamplingConfig{});
        step_slots_[static_cast<std::size_t>(i)].raw_greedy = raw_greedy_;
    }
    active_slot_ = 0;
    bind_slot_ptrs(0);
}

void StepRunner::bind_slot_ptrs(int32_t slot) {
    const DevLayout l = dev_layout();
    auto& ss          = step_slots_[static_cast<std::size_t>(slot)];
    auto* b           = static_cast<unsigned char*>(ss.dev.p);
    in_dev_           = reinterpret_cast<StepInDev*>(b + l.in);
    out_dev_          = reinterpret_cast<StepOutDev*>(b + l.out);
    scratch_          = reinterpret_cast<StepScratch*>(b + l.scratch);
    dists_            = reinterpret_cast<StepDraftDists*>(b + l.dists);
    config_dev_       = reinterpret_cast<k::SamplingConfig*>(b + l.config);
    token_counts_     = reinterpret_cast<int32_t*>(b + l.counts);
    x_ar_             = reinterpret_cast<float*>(b + l.x_ar);
    in_host_          = static_cast<StepInDev*>(ss.host.data());
    out_host_         = reinterpret_cast<StepOutDev*>(static_cast<unsigned char*>(ss.host.data()) +
                                                      align_up(sizeof(StepInDev)));
    ple_ready_host_   = reinterpret_cast<volatile uint32_t*>(
        static_cast<unsigned char*>(ss.host.data()) + align_up(sizeof(StepInDev)) +
        align_up(sizeof(StepOutDev)));
    in_mapped_        = static_cast<const StepInDev*>(ss.host.device_ptr());
    out_mapped_       = reinterpret_cast<StepOutDev*>(
        static_cast<unsigned char*>(ss.host.device_ptr()) + align_up(sizeof(StepInDev)));
    ple_ready_mapped_ = reinterpret_cast<const uint32_t*>(
        static_cast<unsigned char*>(ss.host.device_ptr()) + align_up(sizeof(StepInDev)) +
        align_up(sizeof(StepOutDev)));
    raw_greedy_     = ss.raw_greedy;
    ple_seq_        = ss.ple_seq;
    last_mtp_       = ss.last_mtp;
    last_mtp_count_ = ss.last_mtp_count;
}

void StepRunner::bind_slot(int32_t slot) {
    if (slot < 0 || slot >= static_cast<int32_t>(step_slots_.size())) {
        throw std::out_of_range("StepRunner::bind_slot: slot out of range");
    }
    if (slot == active_slot_) return;
    auto& cur          = step_slots_[static_cast<std::size_t>(active_slot_)];
    cur.raw_greedy     = raw_greedy_;
    cur.ple_seq        = ple_seq_;
    cur.last_mtp       = last_mtp_;
    cur.last_mtp_count = last_mtp_count_;
    active_slot_       = slot;
    bind_slot_ptrs(slot);
}

void StepRunner::set_sampling(const k::SamplingConfig& config) {
    raw_greedy_ = !(config.temperature > 0.0f) && config.presence_penalty == 0.0f &&
                  config.frequency_penalty == 0.0f && !(config.spec_relaxed_tau > 0.0f);
    k::SamplingConfig c = config;
    c.token_counts      = token_counts_;
    cudaStream_t s      = rt_.stream();
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemsetAsync(token_counts_, 0, sizeof(int32_t) * dims::kVocab, s));
    CUDA_CHECK(cudaMemcpyAsync(config_dev_, &c, sizeof(c), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
}

const k::SamplingConfig* StepRunner::sampling_config(int32_t slot) const {
    const auto& ss = step_slots_.at(static_cast<std::size_t>(slot));
    return reinterpret_cast<const k::SamplingConfig*>(static_cast<const unsigned char*>(ss.dev.p) +
                                                      dev_layout().config);
}

bool StepRunner::raw_greedy(int32_t slot) const {
    if (slot == active_slot_) return raw_greedy_;
    return step_slots_.at(static_cast<std::size_t>(slot)).raw_greedy;
}

k::DraftDistribution* StepRunner::next_draft_dists(int32_t slot) const {
    const auto& ss = step_slots_.at(static_cast<std::size_t>(slot));
    auto* d = reinterpret_cast<StepDraftDists*>(static_cast<unsigned char*>(ss.dev.p) +
                                                dev_layout().dists);
    return d->next;
}

std::span<const int32_t> StepRunner::last_drafts(int32_t slot) const {
    if (slot == active_slot_) return {last_mtp_.data(), std::size_t(last_mtp_count_)};
    const auto& ss = step_slots_.at(static_cast<std::size_t>(slot));
    return {ss.last_mtp.data(), std::size_t(ss.last_mtp_count)};
}

void StepRunner::set_last_drafts(int32_t slot, std::span<const int32_t> drafts) {
    if (drafts.size() > std::size_t(kStepMaxTokens)) {
        throw std::invalid_argument("StepRunner::set_last_drafts: too many drafts");
    }
    auto& cnt = slot == active_slot_ ? last_mtp_count_
                                     : step_slots_.at(static_cast<std::size_t>(slot)).last_mtp_count;
    auto& arr = slot == active_slot_ ? last_mtp_ : step_slots_.at(static_cast<std::size_t>(slot)).last_mtp;
    arr.fill(0);
    std::copy(drafts.begin(), drafts.end(), arr.begin());
    cnt = int32_t(drafts.size());
}

void StepRunner::reset_graphs() {
    for (auto& ss : step_slots_) {
        for (auto& bank : ss.graphs) {
            for (auto& g : bank) g.reset();
        }
        ss.dflash_pass2_graph.reset();
    }
    if constexpr (dims::kTpSize > 1) {
        if (auto* tp2 = rt_.tp2_worker()) tp2->reset_graphs();
    }
}

void StepRunner::warmup_graphs() {
    if (!use_graphs_) return;
    cudaStream_t s = rt_.stream();
    const bool saved_raw_greedy = raw_greedy_;
    const bool draft_en         = mtp_ || dflash_;
    std::vector<int32_t> widths;
    if (dflash_ || mtp_) {
        // Warm verify widths T=1..8 (plus 12..15 if chained DFlash is opted in).
        const char* ct = std::getenv("QWENGINE_DFLASH_CHAIN_TAU");
        const bool is_b16 = dflash_ && rt_.dflash_weights().config().block_size == 16;
        if (is_b16 || (ct && std::strtof(ct, nullptr) > 0.0f)) {
            widths = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        } else {
            widths = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
        }
    } else {
        widths = {1};
    }
    try {
        if (std::find(graph_lru_.begin(), graph_lru_.end(), active_slot_) == graph_lru_.end()) {
            graph_lru_.push_back(active_slot_);
        }
        auto& active_graphs = step_slots_[static_cast<std::size_t>(active_slot_)].graphs;
        for (const bool greedy_mode : {false, true}) {
            raw_greedy_ = greedy_mode;
            auto& bank  = active_graphs[greedy_mode ? 1u : 0u];
            for (const int32_t T : widths) {
                if (T > dims::kMaxGraphWidth || bank[std::size_t(T)]) continue;
                DecodeGraphDefinition def;
                def.capture(s, [&] { enqueue_step(T, s, draft_en); });
                auto g = std::make_unique<DecodeGraphExecutable>();
                g->instantiate(def);
                g->upload(s);
                bank[std::size_t(T)] = std::move(g);
                if constexpr (dims::kTpSize > 1) {
                    if (auto* tp2 = rt_.tp2_worker()) {
                        Tp2StepArgs ta;
                        ta.slot           = active_slot_;
                        ta.T              = T;
                        ta.use_graph      = true;
                        ta.async_ple      = async_ple_;
                        ta.sharded_greedy = greedy_mode && !logit_diagnostics_;
                        ta.draft          = draft_en;
                        ta.dflash_use_draft_head = rt_.options().dflash_use_draft_head;
                        ta.in_host_ptr    = in_host_;
                        ta.ple_ready_host = async_ple_ ? const_cast<const uint32_t*>(ple_ready_host_) : nullptr;
                        tp2->warmup_step(ta);
                    }
                }
            }
        }
        const char* tm_env = std::getenv("QWENGINE_TREE_MODE");
        const int tm_val   = (tm_env && *tm_env) ? std::atoi(tm_env) : 0;
        if (tm_val >= 1 && dflash_ && !dmtp_) {
            raw_greedy_ = true;
            auto& tbank = active_graphs[2u];
            const int32_t max_tw = (tm_val >= 2) ? 12 : 8;
            for (int32_t T = 4; T <= max_tw; ++T) {
                if (T > dims::kMaxGraphWidth || tbank[std::size_t(T)]) continue;
                DecodeGraphDefinition def;
                def.capture(s, [&] { enqueue_step(T, s, draft_en, /*is_tree=*/true); });
                auto g = std::make_unique<DecodeGraphExecutable>();
                g->instantiate(def);
                g->upload(s);
                tbank[std::size_t(T)] = std::move(g);
                if constexpr (dims::kTpSize > 1) {
                    if (auto* tp2 = rt_.tp2_worker()) {
                        Tp2StepArgs ta;
                        ta.slot           = active_slot_;
                        ta.T              = T;
                        ta.use_graph      = true;
                        ta.async_ple      = async_ple_;
                        ta.sharded_greedy = !logit_diagnostics_;
                        ta.is_tree        = true;
                        ta.draft          = draft_en;
                        ta.dflash_use_draft_head = rt_.options().dflash_use_draft_head;
                        ta.in_host_ptr    = in_host_;
                        ta.ple_ready_host = async_ple_ ? const_cast<const uint32_t*>(ple_ready_host_) : nullptr;
                        tp2->warmup_step(ta);
                    }
                }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
    } catch (...) {
        raw_greedy_ = saved_raw_greedy;
        throw;
    }
    raw_greedy_ = saved_raw_greedy;
}

void StepRunner::enqueue_mtp(int32_t T, const float* x_src, cudaStream_t s, bool transition_done) {
    Forward& fwd        = rt_.forward();
    Workspace& ws       = rt_.ws();
    const MtpWeights& m = rt_.weights().mtp();
    if (!transition_done) step_mtp_transition(in_dev_, out_dev_, T, scratch_, s);
    StepIo bio;
    bio.T         = T;
    bio.tokens    = scratch_->alignment_ids;
    bio.positions = in_dev_->positions;
    bio.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    if (T == 1) {
        fwd.mtp_layer(x_src, bio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        draft_and_advance(&scratch_->bridge_pos, 0, &dists_->next[0], ws.X_mtp, x_ar_, s);
    } else {
        fwd.mtp_layer_kv_prep(x_src, bio, s);
        step_select_mtp_qsa(ws.q, ws.qkv, ws.q_idx, ws.inj, ws.X_mtp, out_dev_, x_ar_, s);
        StepIo mio1;
        mio1.T         = 1;
        mio1.positions = &scratch_->bridge_pos;
        mio1.pass      = Pass::Decode;
        fwd.mtp_layer_finish_single(x_ar_, mio1, s);
        fwd.final_mixer(m.mixer, x_ar_, 1, ws.mix, s);
        draft_and_advance(&scratch_->bridge_pos, 0, &dists_->next[0], nullptr, nullptr, s);
    }
    for (int32_t i = 0; i + 1 < kMtpDrafts; ++i) {
        StepIo aio;
        aio.T         = 1;
        aio.tokens    = &scratch_->ar_token[i];
        aio.positions = &scratch_->ar_positions[i];
        aio.pass      = Pass::Decode;
        fwd.mtp_layer(x_ar_, aio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
        const bool need_hidden = (i + 2 < kMtpDrafts);
        draft_and_advance(&scratch_->ar_positions[i], i + 1, &dists_->next[i + 1],
                          need_hidden ? ws.X_mtp : nullptr, need_hidden ? x_ar_ : nullptr, s);
    }
}

// DMTP round: native MTP over the verify rows (bridge on the last committed row) gives h_MTP in
// ws.mix, then T1 + the 8-row block + the selector walk write the 7 next drafts.
void StepRunner::enqueue_dmtp(int32_t T, const float* x_src, const int32_t* pos0_dev,
                              const int32_t* add_count_dev, cudaStream_t s, bool mat_aux) {
    Forward& fwd        = rt_.forward();
    Workspace& ws       = rt_.ws();
    const MtpWeights& m = rt_.weights().mtp();
    step_mtp_transition(in_dev_, out_dev_, T, scratch_, s);
    StepIo bio;
    bio.T         = T;
    bio.tokens    = scratch_->alignment_ids;
    bio.positions = in_dev_->positions;
    bio.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    if (T == 1) {
        fwd.mtp_layer(x_src, bio, s);
        fwd.final_mixer(m.mixer, ws.X_mtp, 1, ws.mix, s);
    } else {
        fwd.mtp_layer_kv_prep(x_src, bio, s);
        step_select_mtp_qsa(ws.q, ws.qkv, ws.q_idx, ws.inj, ws.X_mtp, out_dev_, x_ar_, s);
        bool joined_aux = false;
        if (mat_aux) {
            const cudaStream_t aux = fwd.fork_aux_stream(s);
            if (aux) {
                fwd.dmtp_context_materialize(T, pos0_dev, add_count_dev, 0, aux);
                joined_aux = true;
            } else {
                fwd.dmtp_context_materialize(T, pos0_dev, add_count_dev, 0, s);
            }
        }
        StepIo mio1;
        mio1.T         = 1;
        mio1.positions = &scratch_->bridge_pos;
        mio1.pass      = Pass::Decode;
        fwd.mtp_layer_finish_single(x_ar_, mio1, s, joined_aux);
        fwd.final_mixer(m.mixer, x_ar_, 1, ws.mix, s);
    }
    fwd.dmtp_draft(ws.mix, &out_dev_->anchor, pos0_dev, add_count_dev, &in_dev_->seq, config_dev_,
                   out_dev_->mtp_drafts, dists_->next, s);
}

void StepRunner::draft_tokens(int32_t rows, const int32_t* positions, int32_t overlay_len,
                              k::DraftDistribution* dist, cudaStream_t s) {
    Forward& fwd         = rt_.forward();
    Workspace& ws        = rt_.ws();
    const ModelWeights& w = rt_.weights();
    const bool head      = w.draft_head().codes != nullptr;
    const int32_t n      = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, rows, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, rows, ws.logits, s);
    }
    k::sample_drafts(ws.logits, rows, n, n, head ? w.draft_vocab() : nullptr, config_dev_, positions,
                     kDraftPositionOffset, &in_dev_->seq, out_dev_->mtp_drafts, overlay_len,
                     scratch_->mtp_token, dist, ws.sample_ws, ws.sample_ws_bytes, s);
}

void StepRunner::draft_and_advance(const int32_t* position, int32_t slot,
                                   k::DraftDistribution* dist, const float* src_hidden,
                                   float* dst_hidden, cudaStream_t s) {
    if (!raw_greedy_) {
        draft_tokens(1, position, slot, dist, s);
        step_ar_advance(src_hidden, dst_hidden, out_dev_, scratch_, slot, s);
        return;
    }
    Forward& fwd          = rt_.forward();
    Workspace& ws         = rt_.ws();
    const ModelWeights& w = rt_.weights();
    const bool head       = w.draft_head().codes != nullptr;
    const int32_t n       = head ? w.draft_head().n : dims::kVocab;
    if (head) {
        fwd.draft_head(ws.mix, 1, ws.logits, s);
    } else {
        fwd.lm_head(ws.mix, 1, ws.logits, s);
    }
    step_greedy_draft_advance(ws.logits, n, head ? w.draft_vocab() : nullptr, src_hidden,
                              dst_hidden, out_dev_, scratch_, dist, slot, s);
}

void StepRunner::build_stage1_tree(PendingTree& pt, int32_t anchor, int32_t max_T) const {
    pt.valid = false;
    static const int tree_mode = [] {
        const char* v = std::getenv("QWENGINE_TREE_MODE");
        return v ? std::atoi(v) : 0;
    }();
    static const float tree_tau = [] {
        const char* v = std::getenv("QWENGINE_TREE_TAU");
        return v ? std::strtof(v, nullptr) : 0.78f;
    }();
    if (tree_mode <= 0 || !raw_greedy_ || !dflash_ || dmtp_) return;
    if (out_host_->root_top4_probs[0] <= 0.0f || out_host_->root_top4_probs[0] >= tree_tau) return;

    // Collect deduplicated alternate root candidates c1..c3 with their probabilities.
    int32_t alt_id[3] = {};
    float alt_p[3] = {};
    int32_t n_alt = 0;
    const int32_t c0 = out_host_->mtp_drafts[0];
    for (int r = 1; r < 4; ++r) {
        const float pr = out_host_->root_top4_probs[r];
        if (pr <= 0.03f) continue;
        const int32_t cid = out_host_->root_top4_ids[r];
        if (cid == c0) continue;
        bool dup = false;
        for (int u = 0; u < n_alt; ++u) if (alt_id[u] == cid) dup = true;
        if (!dup) { alt_id[n_alt] = cid; alt_p[n_alt] = pr; ++n_alt; }
    }
    if (n_alt == 0) return;

    // Compute cumulative path probability along the primary greedy chain c0..a6.
    float prim_p[k::kDflashDraftSlots] = {};
    float acc = 1.0f;
    for (int j = 0; j < k::kDflashDraftSlots; ++j) {
        acc *= std::clamp(out_host_->draft_conf[j], 0.0f, 1.0f);
        prim_p[j] = acc;
    }
    static const float tree_overhead_ms = [] {
        const char* v = std::getenv("QWENGINE_TREE_OVERHEAD_MS");
        return v ? std::strtof(v, nullptr) : 0.35f;
    }();
    static const float tree_min_rel = [] {
        const char* v = std::getenv("QWENGINE_TREE_MIN_REL");
        return v ? std::strtof(v, nullptr) : 1.03f;
    }();
    static const float tree_min_gain = [] {
        const char* v = std::getenv("QWENGINE_TREE_MIN_GAIN");
        return v ? std::strtof(v, nullptr) : 0.10f;
    }();
    static const int tree_width_override = [] {
        const char* v = std::getenv("QWENGINE_TREE_WIDTH");
        return v ? std::atoi(v) : 0;
    }();
    // Measured TP=2 RTX 3090 step latency curve (ms) for T=1..8 (Wave 34A).
    static constexpr float kLinMs[9] = {5.00f, 5.00f, 5.12f, 5.22f, 5.52f, 5.62f, 5.80f, 6.00f, 6.15f};
    const int32_t w_lin = std::clamp(max_T, 2, 8);
    float e_lin = 1.0f;
    for (int32_t j = 0; j < w_lin - 1 && j < k::kDflashDraftSlots; ++j) e_lin += prim_p[j];
    const float r_lin = e_lin / kLinMs[w_lin];

    const int32_t t_lo = (tree_width_override >= 4 && tree_width_override <= 8) ? tree_width_override : 4;
    const int32_t t_hi = (tree_width_override >= 4 && tree_width_override <= 8) ? tree_width_override : 8;
    int32_t best_prim = 0, best_alt = 0;
    float best_rate = 0.0f;
    float best_e = 0.0f;
    for (int32_t T_cand = t_lo; T_cand <= t_hi; ++T_cand) {
        const int32_t budget = T_cand - 1;
        int32_t p_len = 1;
        int32_t a_len = 0;
        while (p_len + a_len < budget) {
            const float p_next_prim = (p_len < k::kDflashDraftSlots) ? prim_p[p_len] : -1.0f;
            const float p_next_alt  = (a_len < n_alt) ? alt_p[a_len] : -1.0f;
            if (p_next_alt > p_next_prim) {
                ++a_len;
            } else if (p_next_prim >= 0.0f) {
                ++p_len;
            } else {
                break;
            }
        }
        if (a_len == 0) continue;
        float e_tree = 1.0f;
        for (int32_t j = 0; j < p_len; ++j) e_tree += prim_p[j];
        for (int32_t u = 0; u < a_len; ++u) e_tree += alt_p[u];
        const float r_tree = e_tree / (kLinMs[T_cand] + tree_overhead_ms);
        if (r_tree > best_rate) {
            best_rate = r_tree;
            best_e = e_tree;
            best_prim = p_len;
            best_alt = a_len;
        }
    }
    if (best_alt == 0) return;
    if (best_rate <= r_lin * tree_min_rel || (best_e - e_lin) < tree_min_gain) return;
    const int32_t primary_len = best_prim;
    const int32_t alt_len     = best_alt;

    pt.valid       = true;
    pt.anchor      = anchor;
    pt.T           = 1 + primary_len + alt_len;
    pt.max_depth   = primary_len;
    pt.branch_mask = 1u;
    pt.tokens[0]   = anchor;
    pt.parent[0]   = -1;
    pt.depth[0]    = 0;
    pt.anc[0]      = 1u;
    int32_t idx = 1;
    for (int32_t j = 0; j < primary_len; ++j) {
        pt.tokens[idx] = out_host_->mtp_drafts[j];
        pt.parent[idx] = static_cast<int8_t>(idx - 1);
        pt.depth[idx]  = static_cast<int8_t>(j + 1);
        pt.anc[idx]    = static_cast<uint16_t>(pt.anc[idx - 1] | (1u << idx));
        ++idx;
    }
    for (int32_t u = 0; u < alt_len; ++u) {
        pt.tokens[idx] = alt_id[u];
        pt.parent[idx] = 0;
        pt.depth[idx]  = 1;
        pt.anc[idx]    = static_cast<uint16_t>(1u | (1u << idx));
        ++idx;
    }
}

void StepRunner::build_stage2_tree_from_out(PendingTree& pt, int32_t anchor, const Tree4OutDev& t4,
                                            int32_t target_T) const {
    pt.valid = false;
    struct Cand {
        int32_t tok;
        int32_t parent;  // index into cands
        int32_t depth;
        float prob;
    };
    std::vector<Cand> cands;
    cands.reserve(64);
    cands.push_back({anchor, -1, 0, 1.0f});

    // Deduplicated depth-1 root branches c0..c3
    int32_t root_cand_idx[4] = {-1, -1, -1, -1};
    for (int b = 0; b < 4; ++b) {
        const float pb = out_host_->root_top4_probs[b];
        if (b > 0 && pb <= 0.01f) continue;
        const int32_t cid = (b == 0) ? out_host_->mtp_drafts[0] : out_host_->root_top4_ids[b];
        bool dup = false;
        for (int u = 0; u < b; ++u) {
            if (root_cand_idx[u] >= 0 && cands[std::size_t(root_cand_idx[u])].tok == cid) dup = true;
        }
        if (dup) continue;
        root_cand_idx[b] = static_cast<int32_t>(cands.size());
        cands.push_back({cid, 0, 1, pb});
    }

    // For each active root branch b, add:
    //   - top-4 depth-2 candidates (branching at depth 1 -> allowed by 3-slot GDN SMEM stack!)
    //   - greedy continuation chain depths 3..7 off the top-1 depth-2 child
    for (int b = 0; b < 4; ++b) {
        const int32_t ridx = root_cand_idx[b];
        if (ridx < 0) continue;
        const float pb = cands[std::size_t(ridx)].prob;
        const int32_t d2_top = t4.drafts[b][0];
        const float p_d2_top = pb * t4.probs[b][0];
        const int32_t d2_idx = static_cast<int32_t>(cands.size());
        cands.push_back({d2_top, ridx, 2, p_d2_top});
        // Alternate depth-2 children of branch b
        for (int r = 1; r < 4; ++r) {
            const float pr = t4.d2_probs[b][r];
            if (pr <= 0.02f) continue;
            const int32_t alt_tok = t4.d2_ids[b][r];
            if (alt_tok == d2_top) continue;
            bool dup = false;
            for (std::size_t k = std::size_t(d2_idx); k < cands.size(); ++k) {
                if (cands[k].parent == ridx && cands[k].tok == alt_tok) dup = true;
            }
            if (!dup) cands.push_back({alt_tok, ridx, 2, pb * pr});
        }
        // Greedy chain depths 3..7 off d2_idx (linear, no branching at depth >= 2)
        int32_t prev = d2_idx;
        float p_acc = p_d2_top;
        for (int j = 1; j < 6; ++j) {
            p_acc *= t4.probs[b][j];
            const int32_t cur = static_cast<int32_t>(cands.size());
            cands.push_back({t4.drafts[b][j], prev, j + 2, p_acc});
            prev = cur;
        }
    }

    const int32_t T = std::clamp(target_T, 4, kStepMaxTokens);
    std::vector<uint8_t> picked(cands.size(), 0);
    picked[0] = 1;
    int32_t count = 1;
    while (count < T) {
        int32_t best = -1;
        float best_p = -1.0f;
        for (std::size_t i = 1; i < cands.size(); ++i) {
            if (picked[i]) continue;
            if (!picked[std::size_t(cands[i].parent)]) continue;
            if (cands[i].prob > best_p) {
                best_p = cands[i].prob;
                best   = static_cast<int32_t>(i);
            }
        }
        if (best < 0 || best_p <= 0.0f) break;
        picked[std::size_t(best)] = 1;
        ++count;
    }
    if (count < 4) return;

    // Emit selected nodes in DFS pre-order so parent[j] < j and GDN 3-slot stack works cleanly!
    std::vector<int32_t> dfs_order;
    dfs_order.reserve(std::size_t(count));
    std::vector<int32_t> old_to_new(cands.size(), -1);
    auto dfs = [&](auto&& self, int32_t u) -> void {
        const int32_t nid = static_cast<int32_t>(dfs_order.size());
        old_to_new[std::size_t(u)] = nid;
        dfs_order.push_back(u);
        for (std::size_t v = 1; v < cands.size(); ++v) {
            if (picked[v] && cands[v].parent == u) self(self, static_cast<int32_t>(v));
        }
    };
    dfs(dfs, 0);

    // Check if the tree actually branches (if purely linear, skip tree mode overhead).
    int32_t child_cnt[kStepMaxTokens] = {};
    int32_t max_d = 0;
    for (int32_t i = 0; i < count; ++i) {
        const auto& c = cands[std::size_t(dfs_order[std::size_t(i)])];
        pt.tokens[std::size_t(i)] = c.tok;
        const int32_t np = (c.parent < 0) ? -1 : old_to_new[std::size_t(c.parent)];
        pt.parent[std::size_t(i)] = static_cast<int8_t>(np);
        pt.depth[std::size_t(i)]  = static_cast<int8_t>(c.depth);
        pt.anc[std::size_t(i)]    = (np < 0) ? uint16_t(1u)
                                             : static_cast<uint16_t>(pt.anc[std::size_t(np)] | (1u << i));
        if (np >= 0) ++child_cnt[np];
        if (c.depth > max_d) max_d = c.depth;
    }
    uint16_t bmask = 0;
    for (int32_t i = 0; i < count; ++i) {
        if (child_cnt[i] >= 2) bmask |= uint16_t(1u << i);
    }
    if (bmask == 0) return;  // Purely linear -> stay on linear graph!
    pt.valid       = true;
    pt.anchor      = anchor;
    pt.T           = count;
    pt.max_depth   = max_d;
    pt.branch_mask = bmask;
}

void StepRunner::maybe_build_tree(StepSlot& slot_st, int32_t anchor, bool graph, cudaStream_t s) {
    slot_st.pending_tree.valid = false;
    static const int tree_mode = [] {
        const char* v = std::getenv("QWENGINE_TREE_MODE");
        return v ? std::atoi(v) : 0;
    }();
    static const float tree_tau = [] {
        const char* v = std::getenv("QWENGINE_TREE_TAU");
        return v ? std::strtof(v, nullptr) : 0.78f;
    }();
    static const int tree_width = [] {
        const char* v = std::getenv("QWENGINE_TREE_WIDTH");
        return v ? std::atoi(v) : (tree_mode == 1 ? 0 : 12);
    }();
    if (tree_mode <= 0 || !raw_greedy_ || !dflash_ || dmtp_) return;
    if (out_host_->root_top4_probs[0] <= 0.0f || out_host_->root_top4_probs[0] >= tree_tau) return;

    if (tree_mode == 1) {
        // Compute the same adaptive width T the controller would pick (matching SPEC_CONF),
        // or override with QWENGINE_TREE_WIDTH (default 0 = adaptive same-width!).
        int32_t w = tree_width;
        if (w <= 0) {
            static const float conf_cut = [] {
                const char* v = std::getenv("QWENGINE_SPEC_CONF");
                return v ? std::strtof(v, nullptr) : 0.10f;
            }();
            static const int conf_min = [] {
                const char* v = std::getenv("QWENGINE_SPEC_CONF_MIN");
                return v ? std::atoi(v) : 4;
            }();
            int32_t keep = conf_min;
            float cum = 1.0f;
            for (int j = 0; j < k::kDflashDraftSlots; ++j) {
                cum *= std::clamp(out_host_->draft_conf[j], 0.0f, 1.0f);
                if (cum >= conf_cut) keep = std::max(keep, j + 1);
            }
            w = 1 + std::min<int32_t>(keep, k::kDflashDraftSlots);
        }
        build_stage1_tree(slot_st.pending_tree, anchor, w);
        return;
    }
    // Stage 2: Batched 4-branch DFlash2 pass (+0.60 ms) -> optimal max-E[tokens] DFS tree!
    if (!tree4_dev_.p) {
        const std::size_t sb = dflash_batch_scratch_bytes();
        const std::size_t off_drafts = (sb + 255u) & ~std::size_t(255u);
        const std::size_t off_dists  = (off_drafts + 24 * sizeof(int32_t) + 255u) & ~std::size_t(255u);
        const std::size_t off_out    = (off_dists + 24 * sizeof(k::DraftDistribution) + 255u) & ~std::size_t(255u);
        const std::size_t total      = off_out + sizeof(Tree4OutDev);
        tree4_dev_ = DeviceBuffer(total);
        dflash_batch_scratch_carve(tree4_dev_.p, tree4_scratch_);
        auto* base = static_cast<unsigned char*>(tree4_dev_.p);
        tree4_drafts_dev_ = reinterpret_cast<int32_t*>(base + off_drafts);
        tree4_dists_dev_  = reinterpret_cast<k::DraftDistribution*>(base + off_dists);
        tree4_out_dev_    = reinterpret_cast<Tree4OutDev*>(base + off_out);
        tree4_out_host_   = MappedHostBuffer(sizeof(Tree4OutDev));
        tree4_out_mapped_ = static_cast<Tree4OutDev*>(tree4_out_host_.device_ptr());
    }
    auto enqueue_t4 = [&] {
        rt_.forward().dflash_draft_tree4(&out_dev_->anchor, out_dev_->root_top4_ids,
                                         tree4_scratch_, tree4_drafts_dev_, tree4_dists_dev_, s);
        step_extract_tree4(tree4_dists_dev_, tree4_drafts_dev_, tree4_out_dev_, s);
        step_copy(tree4_out_mapped_, tree4_out_dev_, sizeof(Tree4OutDev), s);
    };
    if (graph) {
        auto& g = slot_st.dflash_tree4_graph;
        if (!g) {
            DecodeGraphDefinition def;
            def.capture(s, enqueue_t4);
            g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(s);
            CUDA_CHECK(cudaStreamSynchronize(s));
        }
        g->launch(s);
    } else {
        enqueue_t4();
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const auto* t4 = static_cast<const Tree4OutDev*>(tree4_out_host_.data());
    build_stage2_tree_from_out(slot_st.pending_tree, anchor, *t4, tree_width);
}

void StepRunner::enqueue_step(int32_t T, cudaStream_t s, bool draft, bool is_tree) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    StepIo io;
    io.T               = T;
    io.tokens          = in_dev_->tokens;
    io.positions       = in_dev_->positions;
    io.pass            = T == 1 ? Pass::Decode : Pass::Verify;
    io.ple_history_dev = in_dev_->ple_history;
    if (!rt_.ple_in_vram() && async_ple_) {
        io.ple_ready_flag   = ple_ready_mapped_;
        io.ple_expected_seq = &in_dev_->ple_seq;
    }
    io.rope_delta_dev = &in_dev_->rope_delta;
    if (is_tree) {
        io.tree_parent      = in_dev_->tree_parent;
        io.tree_depth       = in_dev_->tree_depth;
        io.tree_anc         = in_dev_->tree_anc;
        io.tree_branch_mask = &in_dev_->tree_branch_mask;
    }
    fwd.embed(io, s);
    // All 5 DFlash2 target hidden taps are finalized as soon as the last tap layer (layer 36)
    // captures its tap. Fork fc + rmsnorm + 5x kv_proj onto lowest-priority bg_stream right after
    // that layer so it completes behind layers 37..39 + final_mixer + lm_head (zero extra VRAM,
    // disjoint bg_stream linear_ws slice, CUDA-graph capturable).
    const bool overlap_df_ctx =
        dflash_ && !dmtp_ && !rt_.options().dense_bf16 && T <= dims::kMaxGraphWidth;
    cudaStream_t df_bg = nullptr;
    if (overlap_df_ctx) {
        fwd.all_layers(io, s, [&](int32_t l) {
            if (!df_bg && rt_.dflash_weights().tap_slot_for_layer(l) == k::kDflashNumTaps - 1) {
                df_bg = fwd.fork_background(s);
                if (df_bg) fwd.dflash_context_proj(T, df_bg);
            }
        });
        if (!df_bg) {
            df_bg = fwd.fork_background(s);
            if (df_bg) fwd.dflash_context_proj(T, df_bg);
        }
    } else {
        fwd.all_layers(io, s);
    }
    fwd.final_mixer(rt_.weights().mixer(), ws.X, T, ws.mix, s);
    if (dmtp_) fwd.dmtp_capture_final_tap(ws.mix, T, s);
    const bool sharded_greedy =
        (dims::kTpSize > 1) && (rt_.tp2_worker() != nullptr) && raw_greedy_ && !logit_diagnostics_;
    if (sharded_greedy) {
        const auto& comm = rt_.tp2_worker()->rank0_comm();
        if (fwd.lm_head_q4_active(T)) {
            fwd.lm_head_local_head4r(ws.mix, T, comm.argmax_keys_self, s);
            k::tp2_sharded_argmax_keys_reduce(comm, /*flag_idx=*/80, T, dims::kLocalVocab,
                                              out_dev_->target, s);
        } else {
            fwd.lm_head_local(ws.mix, T, ws.logits_half, s);
            k::tp2_sharded_argmax_reduce(comm, /*flag_idx=*/80, T, dims::kLocalVocab,
                                         ws.logits_half, out_dev_->target, s);
        }
    } else {
        fwd.lm_head(ws.mix, T, ws.logits, s);
        if (logit_diagnostics_) step_logit_gaps(ws.logits, T, out_dev_, s);
    }
    bool transition_done = false;
    if (T == 1) {
        if (sharded_greedy) {
            step_greedy_accept_from_targets(1, in_dev_, out_dev_, scratch_, nullptr, config_dev_,
                                            draft && mtp_, s);
            transition_done = draft && mtp_;
        } else if (raw_greedy_) {
            step_greedy_decode_1(ws.logits, dims::kVocab, in_dev_, out_dev_, scratch_, config_dev_,
                                 draft && mtp_, s);
            transition_done = draft && mtp_;
        } else {
            k::sample(ws.logits, 1, dims::kVocab, config_dev_, in_dev_->positions,
                      k::kSamplePurposeDecode, out_dev_->licensed, ws.sample_ws,
                      ws.sample_ws_bytes, s);
            step_finish_single(in_dev_, out_dev_, s);
        }
        if constexpr (dims::kTpSize > 1) {
            if (auto* tp2 = rt_.tp2_worker()) {
                if (draft && dflash_ && !dmtp_ && fwd.dflash_tp2_shard_active()) {
                    k::tp2_bcast_i32(tp2->rank0_comm(), /*flag_idx=*/81, 1, &out_dev_->anchor,
                                     nullptr, s);
                }
            }
        }
        // Decode already folded any prior pending verify columns in-register and updated state.
        if (df_bg) {
            fwd.join_background(s);
            const cudaStream_t bg = fwd.fork_background(s);
            for (int32_t p = 0; p < st.num_loop_passes(); ++p) {
                step_clear_gdn_pending(st.gdn_records(p).pending, bg ? bg : s);
            }
        } else {
            for (int32_t p = 0; p < st.num_loop_passes(); ++p) {
                step_clear_gdn_pending(st.gdn_records(p).pending, s);
            }
        }
    } else {
        if (sharded_greedy) {
            step_greedy_accept_from_targets(T, in_dev_, out_dev_, scratch_, st.gdn_control(),
                                            config_dev_, draft && mtp_, s);
            transition_done = draft && mtp_;
        } else if (raw_greedy_) {
            step_greedy_verify_accept(ws.logits, T, dims::kVocab, in_dev_, out_dev_, scratch_,
                                      st.gdn_control(), config_dev_, draft && mtp_, s);
            transition_done = draft && mtp_;
        } else {
            k::speculative_accept(out_dev_->target, ws.logits, in_dev_->drafts, &in_dev_->k, T - 1,
                                  dims::kVocab, config_dev_, &out_dev_->length, &out_dev_->anchor,
                                  out_dev_->licensed, &out_dev_->licensed_count,
                                  &out_dev_->accepted, ws.accept_ws, ws.accept_ws_bytes, s,
                                  dists_->next, &in_dev_->draft_kind, &in_dev_->length,
                                  &st.gdn_control()->commit);
        }
        // Defer GDN state folding into the next step's gdn_conv/gdn_recurrent kernels in-register
        // (using double-buffered 8-column record banks, zero extra HBM pass). Join df_bg first
        // (already finished during layers 37..39 + lm_head) so record_gdn_pending + ple_fold
        // overlap on bg_stream with dflash_context_kv_write_all + dflash_draft_block.
        const int8_t* win_nodes_ptr =
            is_tree ? reinterpret_cast<const int8_t*>(&out_dev_->bcast_commit[1]) : nullptr;
        if constexpr (dims::kTpSize > 1) {
            if (auto* tp2 = rt_.tp2_worker()) {
                if (is_tree) {
                    k::tp2_bcast_i32(tp2->rank0_comm(), /*flag_idx=*/81, 6, out_dev_->bcast_commit,
                                     nullptr, s);
                } else {
                    k::tp2_bcast_i32(tp2->rank0_comm(), /*flag_idx=*/81, 3,
                                     &out_dev_->licensed_count, nullptr, s);
                }
            }
        }
        if (df_bg) {
            fwd.join_background(s);
        }
        const bool overlap_fold   = draft || dflash_;
        const cudaStream_t bg     = overlap_fold ? fwd.fork_background(s) : nullptr;
        const cudaStream_t fold_s = bg ? bg : s;
        for (int32_t p = 0; p < st.num_loop_passes(); ++p) {
            step_record_gdn_pending(out_dev_, st.gdn_records(p).pending, fold_s, is_tree);
        }
        k::ple_fold(st.ple_conv_state(), ws.c_record, &out_dev_->licensed_count, T, fold_s,
                    win_nodes_ptr);
        if (is_tree) {
            fwd.qsa_tree_commit(&in_dev_->positions[0], &out_dev_->licensed_count, win_nodes_ptr,
                                &in_dev_->rope_delta, fold_s);
        }
    }
    if (dmtp_) {
        static const bool dmtp_mat_aux_cfg = [] {
            const char* e = std::getenv("QWENGINE_DMTP_MAT_AUX");
            return e == nullptr || e[0] != '0';
        }();
        const bool mat_aux = dmtp_mat_aux_cfg && draft && T >= 2;
        if (!mat_aux) {
            fwd.dmtp_context_materialize(T, &in_dev_->positions[0], &out_dev_->licensed_count, 0, s);
        }
        if (draft) {
            enqueue_dmtp(T, ws.X, &in_dev_->positions[0], &out_dev_->licensed_count, s, mat_aux);
        }
    } else if (dflash_) {
        const int8_t* win_nodes_ptr =
            (is_tree && T > 1) ? reinterpret_cast<const int8_t*>(&out_dev_->bcast_commit[1])
                               : nullptr;
        if (df_bg) {
            fwd.dflash_context_kv_write_all(T, &in_dev_->positions[0], &out_dev_->licensed_count, 0,
                                            s, win_nodes_ptr);
        } else {
            fwd.dflash_context_materialize(T, &in_dev_->positions[0], &out_dev_->licensed_count, 0,
                                           s);
        }
        if (draft) {
            fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->positions[0],
                                   &out_dev_->licensed_count, &in_dev_->seq, config_dev_,
                                   out_dev_->mtp_drafts, dists_->next,
                                   rt_.options().dflash_use_draft_head, s,
                                   /*tp2_sharded=*/fwd.dflash_tp2_shard_active());
        }
    } else if (draft && mtp_) {
        enqueue_mtp(T, ws.X, s, transition_done);
    }
    const int32_t df_slots = dflash_ ? (rt_.dflash_weights().config().block_size - 1) : k::kDflashDraftSlots;
    if (draft && dflash_) step_draft_confidence(dists_->next, out_dev_, df_slots, s);
    fwd.join_background(s);
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
}

StepResult StepRunner::finish(double seconds, bool draft, int32_t dflash_drafts) {
    StepResult r;
    r.count    = out_host_->licensed_count;
    r.accepted = out_host_->accepted;
    if (r.count < 1 || r.count > kStepMaxTokens) {
        throw std::runtime_error("step produced an invalid token count");
    }
    std::memcpy(r.licensed, out_host_->licensed, sizeof(int32_t) * std::size_t(r.count));
    const int32_t df_slots = dflash_ ? (rt_.dflash_weights().config().block_size - 1) : k::kDflashDraftSlots;
    const int32_t max_d = dflash_ ? (dflash_drafts > 0 ? dflash_drafts : df_slots) : kMtpDrafts;
    r.mtp_count         = draft ? max_d : 0;
    if (draft) std::memcpy(r.mtp_drafts, out_host_->mtp_drafts, sizeof(int32_t) * std::size_t(max_d));
    if (draft && dflash_) {
        std::memcpy(r.mtp_conf, out_host_->draft_conf, sizeof(float) * std::size_t(max_d));
        std::memcpy(r.mtp_conf_expected, out_host_->draft_conf_expected, sizeof(float) * std::size_t(max_d));
    }
    if (logit_diagnostics_) {
        std::memcpy(r.target_gap, out_host_->target_gap, sizeof(float) * std::size_t(r.count));
    }
    r.seconds       = seconds;
    last_mtp_count_ = r.mtp_count;
    last_mtp_.fill(0);
    if (r.mtp_count > 0) {
        std::copy_n(r.mtp_drafts, r.mtp_count, last_mtp_.begin());
    }
    return r;
}

StepResult StepRunner::first_token(int32_t length) {
    const int32_t rows = rt_.last_rows();
    if (rows <= 0) throw std::logic_error("first_token: no prefill rows");
    cudaStream_t s = rt_.stream();
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    const auto t0  = std::chrono::steady_clock::now();
    std::memset(in_host_, 0, sizeof(StepInDev));
    in_host_->positions[0] = rt_.position() - 1;
    in_host_->length       = length;
    in_host_->seq          = rt_.next_seq();
    step_copy(in_dev_, in_mapped_, sizeof(StepInDev), s);
    const float* x_last = ws.X + std::size_t(rows - 1) * dims::kStreamHidden;
    if constexpr (dims::kTpSize > 1) {
        if (auto* tp2 = rt_.tp2_worker()) {
            tp2->begin_first_token_lm_head(rows - 1);
            k::tp2_begin_step(tp2->rank0_comm(), s);
        }
    }
    fwd.final_mixer(rt_.weights().mixer(), x_last, 1, ws.mix, s);
    fwd.lm_head(ws.mix, 1, ws.logits, s);
    if (logit_diagnostics_) step_logit_gaps(ws.logits, 1, out_dev_, s);
    k::sample(ws.logits, 1, dims::kVocab, config_dev_, in_dev_->positions, k::kSamplePurposePrefill,
              out_dev_->licensed, ws.sample_ws, ws.sample_ws_bytes, s);
    step_finish_single(in_dev_, out_dev_, s);
    const bool draft_mtp    = mtp_ && rt_.options().max_context - rt_.position() >= kMtpDrafts - 1;
    const bool draft_dflash = dflash_ && rt_.options().max_context - rt_.position() >= 1;
    const bool draft        = draft_mtp || draft_dflash;
    if (draft_mtp || (draft_dflash && dmtp_)) {
        rt_.state().ensure_capacity(
            std::min(rt_.state().capacity(), rt_.position() + kMtpDrafts));
    }
    if (draft_dflash && dmtp_) {
        rt_.sync_dflash_supplement(s);
        // Prompt taps and context K/V were materialized by the prefill; the anchor sits at `length`.
        enqueue_dmtp(1, x_last, &in_dev_->length, nullptr, s);
    } else if (draft_dflash) {
        rt_.sync_dflash_supplement(s);
        fwd.dflash_draft_block(&out_dev_->anchor, &in_dev_->length, nullptr, &in_dev_->seq,
                               config_dev_, out_dev_->mtp_drafts, dists_->next,
                               rt_.options().dflash_use_draft_head, s);
    } else if (draft_mtp) {
        CUDA_CHECK(cudaMemcpyAsync(x_ar_, x_last, sizeof(float) * dims::kStreamHidden,
                                   cudaMemcpyDeviceToDevice, s));
        enqueue_mtp(1, x_ar_, s, /*transition_done=*/false);
    }
    const int32_t df_slots = dflash_ ? (rt_.dflash_weights().config().block_size - 1) : k::kDflashDraftSlots;
    if (draft_dflash) step_draft_confidence(dists_->next, out_dev_, df_slots, s);
    step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    if constexpr (dims::kTpSize > 1) {
        if (auto* tp2 = rt_.tp2_worker()) tp2->wait();
    }
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    StepResult r = finish(secs, draft);
    auto& slot_st = step_slots_[static_cast<std::size_t>(active_slot_)];
    slot_st.pending_tree.valid = false;
    if (draft_dflash) {
        maybe_build_tree(slot_st, out_host_->anchor, use_graphs_, s);
        r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return r;
}

StepResult StepRunner::step(int32_t anchor, std::span<const int32_t> drafts, bool mtp_drafts) {
    const int32_t p0 = rt_.position();
    auto& slot_st    = step_slots_[static_cast<std::size_t>(active_slot_)];
    const PendingTree pt = slot_st.pending_tree;
    slot_st.pending_tree.valid = false;

    const bool qsa_tree_exact =
        pt.valid && ((p0 + pt.max_depth <= dims::kIndexerTopBlocks * dims::kIndexerBlock + 2) ||
                     ((p0 + pt.max_depth + 1) / dims::kIndexerBlock == p0 / dims::kIndexerBlock));
    const bool is_tree =
        pt.valid && qsa_tree_exact && mtp_drafts && raw_greedy_ && dflash_ && !dmtp_ &&
        (pt.anchor == anchor) && (int32_t(drafts.size()) >= 2) &&
        (pt.max_depth <= int32_t(drafts.size())) &&
        (pt.T <= dims::kMaxGraphWidth) && (pt.T <= rt_.options().max_context - p0);

    const int32_t T = is_tree ? pt.T : (int32_t(drafts.size()) + 1);
    const int32_t k = T - 1;
    if (T > dims::kMaxGraphWidth) throw std::invalid_argument("step: too many drafts");
    if (T > rt_.options().max_context - p0) {
        throw std::length_error("step exceeds the context capacity");
    }
    rt_.state().ensure_capacity(
        std::min(rt_.state().capacity(), p0 + T + (mtp_ ? kMtpDrafts : 0)));
    const bool draft = (mtp_ && rt_.options().max_context - p0 - T >= kMtpDrafts - 1) ||
                       (dflash_ && rt_.options().max_context - p0 - T >= 1);
    const bool graph = use_graphs_ && ((!mtp_ && !dflash_) || draft);
    cudaStream_t s   = rt_.stream();
    const uint32_t seq = rt_.next_seq();

    std::memset(in_host_, 0, sizeof(StepInDev));
    if (is_tree) {
        in_host_->is_tree          = 1;
        in_host_->tree_branch_mask = pt.branch_mask;
        for (int32_t j = 0; j < T; ++j) {
            in_host_->tokens[j]      = pt.tokens[std::size_t(j)];
            in_host_->positions[j]   = p0 + int32_t(pt.depth[std::size_t(j)]);
            in_host_->tree_parent[j] = pt.parent[std::size_t(j)];
            in_host_->tree_depth[j]  = pt.depth[std::size_t(j)];
            in_host_->tree_anc[j]    = pt.anc[std::size_t(j)];
        }
    } else {
        in_host_->tokens[0] = anchor;
        for (int32_t j = 0; j < k; ++j) {
            in_host_->tokens[j + 1] = drafts[std::size_t(j)];
            in_host_->drafts[j]     = drafts[std::size_t(j)];
        }
        for (int32_t j = 0; j < T; ++j) in_host_->positions[j] = p0 + j;
    }
    in_host_->k              = k;
    in_host_->length         = p0;
    in_host_->seq            = seq;
    in_host_->draft_kind     = !is_tree && mtp_drafts && k > 0 && k <= last_mtp_count_ &&
                               std::equal(drafts.begin(), drafts.end(), last_mtp_.begin());
    in_host_->ple_history[0] = rt_.ngram_history().prev1;
    in_host_->ple_history[1] = rt_.ngram_history().prev2;
    const uint32_t ple_seq   = ++ple_seq_;
    in_host_->ple_seq        = ple_seq;
    in_host_->rope_delta     = rt_.rope_delta();

    const std::size_t gbank = is_tree ? 2u : (raw_greedy_ ? 1u : 0u);
    auto& graph_slot = slot_st.graphs[gbank][std::size_t(T)];
    if (graph) {
        auto it = std::find(graph_lru_.begin(), graph_lru_.end(), active_slot_);
        if (it != graph_lru_.end()) {
            graph_lru_.erase(it);
        } else {
            while (graph_lru_.size() >= 8) {
                const int32_t evict = graph_lru_.front();
                graph_lru_.erase(graph_lru_.begin());
                for (auto& bank : step_slots_[static_cast<std::size_t>(evict)].graphs) {
                    for (auto& g : bank) g.reset();
                }
            }
        }
        graph_lru_.push_back(active_slot_);
    }
    if (graph && !graph_slot) {
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue_step(T, s, draft, is_tree); });
        graph_slot = std::make_unique<DecodeGraphExecutable>();
        graph_slot->instantiate(def);
        graph_slot->upload(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool overlap_ple = !rt_.ple_in_vram() && async_ple_;
    // Kick off parallel host PLE gather BEFORE sync_dflash_supplement + CUDA graph launch so
    // worker threads resolve minor page faults and gather rows concurrently with launch + Layer 0.
    struct PleAsyncGuard {
        io::PleStore* store      = nullptr;
        volatile uint32_t* flag  = nullptr;
        uint32_t seq             = 0;
        bool started             = false;
        bool launched            = false;
        ~PleAsyncGuard() {
            if (started) store->gather_tokens_finish();
            if (launched) {
                std::atomic_thread_fence(std::memory_order_release);
                *flag = seq;
            }
        }
    } ple_guard{&rt_.ple_store(), ple_ready_host_, ple_seq, false, false};

    if (rt_.ple_in_vram()) {
        rt_.ple_store().note_lookups(static_cast<std::uint64_t>(T) * io::kNgramHeads);
    } else if (is_tree) {
        io::NgramHistory thist[kStepMaxTokens];
        thist[0] = rt_.ngram_history();
        const int32_t eos = dims::kEosToken;
        for (int32_t j = 1; j < T; ++j) {
            const int32_t p1 = int32_t(in_host_->tree_parent[j]);
            const int32_t h1 = in_host_->tokens[p1];
            const int32_t h2 = (h1 == eos) ? eos
                                           : (p1 == 0 ? thist[0].prev1
                                                      : in_host_->tokens[in_host_->tree_parent[p1]]);
            thist[j] = {h1, h2};
        }
        rt_.ple_store().gather_rows_begin(in_host_->tokens, thist, T, rt_.ple_staging_host(),
                                          overlap_ple ? ple_ready_host_ : nullptr, ple_seq);
        if (overlap_ple) {
            ple_guard.started = true;
        } else {
            rt_.ple_store().gather_tokens_finish();
        }
    } else if (overlap_ple) {
        rt_.ple_store().gather_tokens_begin(in_host_->tokens, T, rt_.ngram_history(),
                                            rt_.ple_staging_host(), ple_ready_host_, ple_seq);
        ple_guard.started = true;
    } else {
        rt_.ple_store().gather_tokens(in_host_->tokens, T, rt_.ngram_history(), rt_.ple_staging_host());
    }
    if (dflash_) {
        rt_.note_dflash_tokens(std::span<const int32_t>(&anchor, 1));
        rt_.sync_dflash_supplement(s);
    }
    if constexpr (dims::kTpSize > 1) {
        if (auto* tp2 = rt_.tp2_worker()) {
            Tp2StepArgs ta;
            ta.slot           = active_slot_;
            ta.T              = T;
            ta.use_graph      = graph;
            ta.async_ple      = overlap_ple;
            ta.sharded_greedy = raw_greedy_ && !logit_diagnostics_;
            ta.is_tree        = is_tree;
            ta.draft          = draft;
            ta.dflash_use_draft_head = rt_.options().dflash_use_draft_head;
            ta.in_host_ptr    = in_host_;
            ta.ple_ready_host = overlap_ple ? const_cast<const uint32_t*>(ple_ready_host_) : nullptr;
            ta.ensure_cap     = p0 + T + (mtp_ ? kMtpDrafts : 0);
            tp2->begin_step(ta);
        }
    }
    if (graph) {
        graph_slot->launch(s);
    } else {
        enqueue_step(T, s, draft, is_tree);
    }
    if (overlap_ple) {
        ple_guard.launched = true;
        // Flush graph submission to the GPU immediately so Layer 0 runs concurrently with gather.
        (void)cudaStreamQuery(s);
        rt_.ple_store().gather_tokens_finish();
        ple_guard.started = false;
        std::atomic_thread_fence(std::memory_order_release);
        *ple_ready_host_   = ple_seq;
        ple_guard.launched = false;
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    if constexpr (dims::kTpSize > 1) {
        if (auto* tp2 = rt_.tp2_worker()) tp2->wait();
    }
    const int32_t df_slots = dflash_ ? (rt_.dflash_weights().config().block_size - 1) : k::kDflashDraftSlots;
    int32_t dflash_drafts = df_slots;
    static const float chain_tau = [] {
        const char* v = std::getenv("QWENGINE_DFLASH_CHAIN_TAU");
        return v ? std::strtof(v, nullptr) : 0.0f;
    }();
    if (dflash_ && draft && !dmtp_ && df_slots <= k::kDflashDraftSlots && chain_tau > 0.0f &&
        rt_.options().max_context - (p0 + out_host_->licensed_count) >= 15) {
        float prod7 = 1.0f;
        for (int i = 0; i < k::kDflashDraftSlots; ++i) prod7 *= out_host_->draft_conf[i];
        if (prod7 >= chain_tau) {
            auto& p2g = step_slots_[static_cast<std::size_t>(active_slot_)].dflash_pass2_graph;
            auto enqueue_p2 = [&] {
                rt_.forward().dflash_draft_block_chained(
                    &out_dev_->anchor, out_dev_->mtp_drafts, &in_dev_->seq, config_dev_,
                    out_dev_->mtp_drafts + k::kDflashDraftSlots,
                    dists_->next + k::kDflashDraftSlots,
                    rt_.options().dflash_use_draft_head, s);
                step_draft_confidence(dists_->next, out_dev_, 2 * k::kDflashDraftSlots, s);
                step_copy(out_mapped_, out_dev_, sizeof(StepOutDev), s);
            };
            if (graph) {
                if (!p2g) {
                    DecodeGraphDefinition def;
                    def.capture(s, enqueue_p2);
                    p2g = std::make_unique<DecodeGraphExecutable>();
                    p2g->instantiate(def);
                    p2g->upload(s);
                    CUDA_CHECK(cudaStreamSynchronize(s));
                }
                p2g->launch(s);
            } else {
                enqueue_p2();
            }
            CUDA_CHECK(cudaStreamSynchronize(s));
            dflash_drafts = 2 * k::kDflashDraftSlots;
        }
    }
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    StepResult r = finish(secs, draft, dflash_drafts);
    r.verified_width = T;
    if (dflash_ && draft && !dmtp_) {
        maybe_build_tree(slot_st, out_host_->anchor, graph, s);
        r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    int32_t processed[kStepMaxTokens];
    processed[0] = anchor;
    for (int32_t j = 0; j < r.accepted; ++j) processed[j + 1] = r.licensed[j];
    rt_.commit(std::span<const int32_t>(processed, std::size_t(r.accepted + 1)));
    return r;
}

}  // namespace qwengine::model
