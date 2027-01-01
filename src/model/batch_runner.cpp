#include "model/batch_runner.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/comm/nvlink_tp2.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/tp2_worker.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
constexpr std::size_t align_up16(std::size_t v) { return (v + 15) / 16 * 16; }

constexpr std::size_t kInOff      = 0;
constexpr std::size_t kOutOff     = align_up(sizeof(BatchStepInDev));
constexpr std::size_t kScratchOff = kOutOff + align_up(sizeof(BatchStepOutDev));
constexpr std::size_t kDevBytes   = kScratchOff + align_up(sizeof(BatchStepScratch));
constexpr std::size_t kFlagOff    = kOutOff + align_up(sizeof(BatchStepOutDev));
constexpr std::size_t kHostBytes  = kFlagOff + 64;

// Verify step buffers.
constexpr int32_t kSuppStride      = 4 + k::kDflashMaxSupplement;  // {count, pad x3, ids}
constexpr std::size_t kVInOff      = 0;
constexpr std::size_t kVOutOff     = align_up(sizeof(BatchVerifyInDev));
constexpr std::size_t kVScratchOff = kVOutOff + align_up(sizeof(BatchVerifyOutDev));
constexpr std::size_t kVCfgOff     = kVScratchOff + align_up(sizeof(BatchVerifyScratch));
constexpr std::size_t kVDistOff    = kVCfgOff + align_up(sizeof(k::SamplingConfig) * kBatchMaxRows);
constexpr std::size_t kVSuppOff =
    kVDistOff + align_up(sizeof(k::DraftDistribution) * kBatchMaxRows * k::kDflashDraftSlots);
constexpr std::size_t kVDevBytes =
    kVSuppOff + align_up(sizeof(int32_t) * kSuppStride * kBatchMaxRows);
constexpr std::size_t kVFlagOff  = kVOutOff + align_up(sizeof(BatchVerifyOutDev));
constexpr std::size_t kVHSuppOff = kVFlagOff + 256;
constexpr std::size_t kVHostBytes =
    kVHSuppOff + align_up(sizeof(int32_t) * kSuppStride * kBatchMaxRows);

BatchStateViews all_slot_views(ModelRuntime& rt) {
  std::vector<const ModelState*> states;
  states.reserve(static_cast<std::size_t>(rt.slot_count() + (rt.has_pad_slot() ? 1 : 0)));
  for (int32_t i = 0; i < rt.slot_count(); ++i) states.push_back(&rt.slot_state(i));
  if (rt.has_pad_slot()) states.push_back(&rt.pad_state());
  return BatchStateViews(states);
}

int32_t pad_verify_bucket(int32_t B, int32_t W, int32_t max_b) {
  static constexpr int32_t kBuckets[] = {2, 4, 8, 12, 16, 20, 24, 28, 32};
  const int32_t limit                 = std::min(max_b, kBatchMaxVerifyRows / W);
  for (int32_t cand : kBuckets) {
    if (cand >= B && cand <= limit) return cand;
  }
  return B;
}

}  // namespace

bool BatchRunner::supported(const ModelRuntime& rt, std::string* why) {
  const auto no = [&](const char* reason) {
    if (why != nullptr) *why = reason;
    return false;
  };
  if (rt.slot_count() < 2) return no("needs --slots >= 2");
  if (rt.options().mtp) return no("the MTP head is not batched");
  if (rt.has_dmtp()) return no("the DMTP drafter is not batched");
  if (rt.has_loop()) return no("the recurrent-depth loop adapter is not batched");
  if (rt.options().dense_bf16) return no("BF16 dense validation mode is not batched");
  return true;
}

BatchRunner::BatchRunner(ModelRuntime& rt, StepRunner& steps, bool use_graphs)
    : rt_(rt), steps_(steps), views_(all_slot_views(rt)), use_graphs_(use_graphs) {
  std::string why;
  if (!supported(rt, &why)) throw std::invalid_argument("BatchRunner: " + why);
  dflash_ = rt.has_dflash();
  if (dflash_ && views_.dflash() == nullptr) {
    throw std::logic_error("BatchRunner: DFlash2 is loaded but the slots have no rings");
  }
  const Workspace& ws = rt.ws();
  // Decode steps: B <= 8 rows. Verify steps (with the drafter): B <= 8 entries x W <= 8 rows,
  // B * W <= kMaxVerifyRows.
  const int32_t max_rows = dflash_ ? kMaxVerifyRows : kBatchMaxRows;
  bool fits = ws.options.max_tokens >= max_rows && ws.options.logit_rows >= max_rows &&
              ws.ple_ws_bytes >= k::ple_mix_workspace_bytes(max_rows) &&
              (!dflash_ || (ws.dflash_max_ctx_rows >= max_rows &&
                            ws.dflash_ctx_kv_rows >= k::kDflashLayers * max_rows));
  for (int32_t W = 1; W <= (dflash_ ? k::kMaxBatchWidth : 1); ++W) {
    const int32_t B = std::min(kBatchMaxRows, max_rows / W);
    fits = fits &&
           ws.score_ws_bytes >= k::indexer_score_batched_workspace_bytes(B, W, views_.max_blocks()) &&
           ws.attn_ws_bytes >= k::qsa_attention_batched_workspace_bytes(B, W);
  }
  for (int32_t r = 1; r <= std::min<int32_t>(max_rows, 16); ++r) {
    fits = fits && ws.attn_ws_bytes >= k::qsa_attention_batched_workspace_bytes(r, 1);
  }
  if (!fits) {
    throw std::invalid_argument("BatchRunner: workspace too small for " + std::to_string(max_rows) +
                                " batched rows");
  }
  dev_ = DeviceBuffer(kDevBytes);
  dev_.fill(0);
  host_ = MappedHostBuffer(kHostBytes);
  std::memset(host_.data(), 0, kHostBytes);
  auto* d          = static_cast<unsigned char*>(dev_.p);
  auto* h          = static_cast<unsigned char*>(host_.data());
  auto* m          = static_cast<unsigned char*>(host_.device_ptr());
  in_dev_          = reinterpret_cast<BatchStepInDev*>(d + kInOff);
  out_dev_         = reinterpret_cast<BatchStepOutDev*>(d + kOutOff);
  scratch_         = reinterpret_cast<BatchStepScratch*>(d + kScratchOff);
  in_host_         = reinterpret_cast<BatchStepInDev*>(h + kInOff);
  out_host_        = reinterpret_cast<BatchStepOutDev*>(h + kOutOff);
  ple_ready_host_  = reinterpret_cast<volatile uint32_t*>(h + kFlagOff);
  in_mapped_       = reinterpret_cast<const BatchStepInDev*>(m + kInOff);
  out_mapped_      = reinterpret_cast<BatchStepOutDev*>(m + kOutOff);
  ple_ready_mapped_ = reinterpret_cast<const uint32_t*>(m + kFlagOff);

  if (dflash_) {
    if (ws.accept_ws_bytes < max_verify_accept_ws_bytes()) {
      throw std::invalid_argument("BatchRunner: acceptance workspace too small for B x W rows");
    }
    use_draft_head_ = rt.options().dflash_use_draft_head;
    const char* bd  = std::getenv("QWENGINE_BATCH_DRAFT");
    // The batched drafter needs the FP8 draft head (not --dense bf16).
    batch_draft_ok_ = use_draft_head_ && !rt.options().dense_bf16 &&
                      rt.weights().draft_head().codes != nullptr;
    batched_draft_  = batch_draft_ok_ && !(bd != nullptr && std::string_view(bd) == "0");
    if (use_draft_head_) {
      ddev_ = DeviceBuffer(dflash_batch_scratch_bytes());
      ddev_.fill(0);
      dflash_batch_scratch_carve(ddev_.p, dscratch_);
      const char* lv  = std::getenv("QWENGINE_DRAFT_LANES");
      const int lanes = std::clamp(lv != nullptr ? std::atoi(lv) : kDefaultDraftLanes, 0,
                                   int(DflashBatchDraft::kMaxLanes));
      if (lanes >= 2) {
        int lo = 0, hi = 0, prio = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        if (cudaStreamGetPriority(rt.stream(), &prio) != cudaSuccess) prio = lo;
        for (int l = 0; l < lanes; ++l) {
          CUDA_CHECK(cudaStreamCreateWithPriority(&lanes_.streams[std::size_t(l)],
                                                  cudaStreamNonBlocking, prio));
          dscratch_.lane[l] = lanes_.streams[std::size_t(l)];
        }
        for (auto& e : lanes_.events) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        dscratch_.lane_fork = lanes_.events[0];
        for (int l = 0; l < lanes; ++l) dscratch_.lane_join[l] = lanes_.events[std::size_t(l) + 1];
        dscratch_.lanes = lanes;
      }
    }
    vdev_ = DeviceBuffer(kVDevBytes);
    vdev_.fill(0);
    vhost_ = MappedHostBuffer(kVHostBytes);
    std::memset(vhost_.data(), 0, kVHostBytes);
    auto* vd           = static_cast<unsigned char*>(vdev_.p);
    auto* vh           = static_cast<unsigned char*>(vhost_.data());
    auto* vm           = static_cast<unsigned char*>(vhost_.device_ptr());
    vin_dev_           = reinterpret_cast<BatchVerifyInDev*>(vd + kVInOff);
    vout_dev_          = reinterpret_cast<BatchVerifyOutDev*>(vd + kVOutOff);
    vscratch_          = reinterpret_cast<BatchVerifyScratch*>(vd + kVScratchOff);
    cfg_local_         = reinterpret_cast<k::SamplingConfig*>(vd + kVCfgOff);
    dists_local_       = reinterpret_cast<k::DraftDistribution*>(vd + kVDistOff);
    supp_dev_          = reinterpret_cast<int32_t*>(vd + kVSuppOff);
    vin_host_          = reinterpret_cast<BatchVerifyInDev*>(vh + kVInOff);
    vout_host_         = reinterpret_cast<BatchVerifyOutDev*>(vh + kVOutOff);
    vple_ready_host_   = reinterpret_cast<volatile uint32_t*>(vh + kVFlagOff);
    supp_host_         = reinterpret_cast<int32_t*>(vh + kVHSuppOff);
    vin_mapped_        = reinterpret_cast<const BatchVerifyInDev*>(vm + kVInOff);
    vout_mapped_       = reinterpret_cast<BatchVerifyOutDev*>(vm + kVOutOff);
    vple_ready_mapped_ = reinterpret_cast<const uint32_t*>(vm + kVFlagOff);
    supp_mapped_       = reinterpret_cast<const int32_t*>(vm + kVHSuppOff);
    supp_uploaded_.assign(kBatchMaxRows, {});
    supp_valid_.assign(kBatchMaxRows, true);  // vdev_ is zeroed: every entry holds count 0
  }
}

std::size_t BatchRunner::max_verify_accept_ws_bytes() {
  std::size_t bytes = 0;
  for (int32_t W = 1; W <= k::kMaxBatchWidth; ++W) {
    const int32_t B = std::min(kBatchMaxRows, kBatchMaxVerifyRows / W);
    bytes = std::max(bytes, k::speculative_accept_batched_workspace_bytes(dims::kVocab, B, W));
  }
  return bytes;
}

DecodeGraphExecutable& BatchRunner::step_graph(int32_t B, bool host_ple, bool sharded_greedy) {
  auto& g = step_graphs_[std::size_t((host_ple ? 2 : 0) + (sharded_greedy ? 1 : 0))][std::size_t(B)];
  if (!g) {
    cudaStream_t s = rt_.stream();
    DecodeGraphDefinition def;
    def.capture(s, [&] { enqueue(B, s, host_ple, sharded_greedy, /*all_greedy=*/true, {}); });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    g = std::move(exec);
  }
  return *g;
}

void BatchRunner::enqueue(int32_t B, cudaStream_t s, bool host_ple, bool sharded_greedy,
                          bool all_greedy, const std::function<void()>& ple_ready) {
  Forward& fwd  = rt_.forward();
  Workspace& ws = rt_.ws();
  step_copy(in_dev_, in_mapped_, sizeof(BatchStepInDev), s);
  BatchStepIo bio;
  bio.seqs          = in_dev_->seqs;
  bio.row_positions = in_dev_->positions;
  bio.ple_history   = &in_dev_->ple_history[0][0];
  bio.views         = &views_;
  bio.B             = B;
  bio.W             = 1;
  StepIo io;
  io.T         = B;
  io.tokens    = in_dev_->tokens;
  io.positions = in_dev_->positions;
  io.pass      = Pass::Decode;
  io.batch     = &bio;
  if (host_ple) {
    io.ple_ready_flag   = ple_ready_mapped_;
    io.ple_expected_seq = &in_dev_->ple_seq;
  }
  fwd.embed(io, s);
  // As in StepRunner: the DFlash2 context projection of the taps (fc + hidden norm + 5 kv_proj)
  // runs on the background stream behind the last layers once the last tap layer captured its tap.
  cudaStream_t df_bg = nullptr;
  bool df_proj       = false;
  fwd.all_layers(io, s, [&](int32_t l) {
    if (l == 0 && host_ple && ple_ready) ple_ready();
    if (dflash_ && !df_proj &&
        rt_.dflash_weights().tap_slot_for_layer(l) == k::kDflashNumTaps - 1) {
      df_bg   = fwd.fork_background(s);
      df_proj = true;
      fwd.dflash_context_proj(B, df_bg ? df_bg : s, /*batched=*/true);
    }
  });
  if (dflash_ && !df_proj) fwd.dflash_context_proj(B, s, /*batched=*/true);
  fwd.final_mixer(rt_.weights().mixer(), ws.X, B, ws.mix, s, /*batched=*/true);
  if (sharded_greedy) {
    const auto& comm = rt_.tp2_worker()->rank0_comm();
    if (fwd.lm_head_q4_active(B)) {
      fwd.lm_head_local_head4r(ws.mix, B, comm.argmax_keys_self, s);
      k::tp2_sharded_argmax_keys_reduce(comm, /*flag_idx=*/80, B, dims::kLocalVocab,
                                        scratch_->targets, s);
    } else {
      fwd.lm_head_local(ws.mix, B, ws.logits_half, s, /*batched=*/true);
      k::tp2_sharded_argmax_reduce(comm, /*flag_idx=*/80, B, dims::kLocalVocab,
                                   ws.logits_half, scratch_->targets, s);
    }
    step_batch_greedy_from_targets(scratch_->targets, B, in_dev_, out_dev_, s);
  } else {
    fwd.lm_head(ws.mix, B, ws.logits, s, /*batched=*/true);
    if (all_greedy) {
      step_batch_greedy(ws.logits, dims::kVocab, B, in_dev_, out_dev_, scratch_, s);
    } else {
      bool any_greedy = false;
      for (int32_t b = 0; b < B; ++b) any_greedy = any_greedy || in_host_->greedy[b] != 0;
      if (any_greedy) step_batch_greedy(ws.logits, dims::kVocab, B, in_dev_, out_dev_, scratch_, s);
      for (int32_t b = 0; b < B; ++b) {
        if (in_host_->greedy[b] != 0) continue;
        k::sample(ws.logits + std::size_t(b) * dims::kVocab, 1, dims::kVocab, in_host_->configs[b],
                  &in_dev_->positions[b], k::kSamplePurposeDecode, &out_dev_->tokens[b], ws.sample_ws,
                  ws.sample_ws_bytes, s);
      }
    }
  }
  // The decode kernels folded every slot's pending verify columns in place.
  for (int32_t p = 0; p < views_.num_loop_passes(); ++p) {
    k::gdn_pending_clear_batched(views_.gdn(p), in_dev_->seqs, B, s);
  }
  if (dflash_) {
    if (df_bg) fwd.join_background(s);
    fwd.dflash_context_kv_write_all_batched(bio, nullptr, 0, s);
  }
  fwd.join_background(s);
  step_copy(out_mapped_, out_dev_, sizeof(BatchStepOutDev), s);
}

BatchStepResult BatchRunner::step(std::span<const BatchRow> rows) {
  const auto B = static_cast<int32_t>(rows.size());
  if (B < 1 || B > kBatchMaxRows) throw std::invalid_argument("BatchRunner::step: 1..32 rows");
  for (int32_t b = 0; b < B; ++b) {
    const int32_t slot = rows[std::size_t(b)].slot;
    if (slot < 0 || slot >= rt_.slot_count()) {
      throw std::out_of_range("BatchRunner::step: slot out of range");
    }
    for (int32_t c = 0; c < b; ++c) {
      if (rows[std::size_t(c)].slot == slot) {
        throw std::invalid_argument("BatchRunner::step: duplicate slot");
      }
    }
  }
  cudaStream_t s = rt_.stream();
  std::memset(in_host_, 0, sizeof(BatchStepInDev));
  io::NgramHistory hist[kBatchMaxRows];
  Tp2BatchStepArgs ta{};
  ta.B = B;
  bool all_greedy = true;
  for (int32_t b = 0; b < B; ++b) {
    const BatchRow& row = rows[std::size_t(b)];
    rt_.bind_slot(row.slot);
    const int32_t p0 = rt_.position();
    if (p0 + 1 > rt_.options().max_context) {
      throw std::length_error("batched step exceeds the context capacity");
    }
    const int32_t cap = std::min(rt_.state().capacity(), p0 + 1);
    rt_.state().ensure_capacity(cap);
    ta.slots[b]                 = row.slot;
    ta.ensure_caps[b]           = cap;
    in_host_->seqs[b]           = k::BatchSeq{row.slot, p0, rt_.rope_delta(), 1};
    in_host_->tokens[b]         = row.anchor;
    in_host_->positions[b]      = p0;
    hist[b]                     = rt_.ngram_history();
    in_host_->ple_history[b][0] = hist[b].prev1;
    in_host_->ple_history[b][1] = hist[b].prev2;
    in_host_->configs[b]        = steps_.sampling_config(row.slot);
    in_host_->greedy[b]         = steps_.raw_greedy(row.slot) ? 1 : 0;
    all_greedy                  = all_greedy && (in_host_->greedy[b] != 0);
  }
  in_host_->B             = B;
  const uint32_t ple_seq  = ++ple_seq_;
  in_host_->ple_seq       = ple_seq;
  const bool host_ple     = !rt_.ple_in_vram();
  auto* tp2               = rt_.tp2_worker();
  const bool sharded_greedy = (tp2 != nullptr) && all_greedy;
  const bool use_step_graph = use_graphs_ && all_greedy;
  DecodeGraphExecutable* graph =
      use_step_graph ? &step_graph(B, host_ple, sharded_greedy) : nullptr;

  // The host PLE gather of the B rows overlaps the launch of the embedding and layer 0; layer 1's
  // dequant waits for the ready flag, which is set right after layer 0 is enqueued.
  struct PleAsyncGuard {
    io::PleStore* store     = nullptr;
    volatile uint32_t* flag = nullptr;
    uint32_t seq            = 0;
    bool started            = false;
    void release() {
      if (started) store->gather_tokens_finish();
      started = false;
      std::atomic_thread_fence(std::memory_order_release);
      *flag = seq;
    }
    ~PleAsyncGuard() { release(); }
  } ple_guard{&rt_.ple_store(), ple_ready_host_, ple_seq, false};

  const auto t0 = std::chrono::steady_clock::now();
  if (host_ple) {
    rt_.ple_store().gather_rows_begin(in_host_->tokens, hist, B, rt_.ple_staging_host());
    ple_guard.started = true;
  } else {
    rt_.ple_store().note_lookups(static_cast<std::uint64_t>(B) * io::kNgramHeads);
  }
  if (tp2 != nullptr) {
    ta.use_graph      = use_step_graph;
    ta.async_ple      = host_ple;
    ta.sharded_greedy = sharded_greedy;
    ta.in_host_ptr    = in_host_;
    ta.ple_ready_host = host_ple ? const_cast<uint32_t*>(ple_ready_host_) : nullptr;
    tp2->begin_batch_step(ta);
  }
  if (graph != nullptr) {
    graph->launch(s);
    (void)cudaStreamQuery(s);
    ple_guard.release();
  } else {
    enqueue(B, s, host_ple, sharded_greedy, all_greedy, [&] {
      (void)cudaStreamQuery(s);
      ple_guard.release();
    });
  }
  ple_guard.release();
  CUDA_CHECK(cudaStreamSynchronize(s));
  if (tp2 != nullptr) tp2->wait();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  BatchStepResult r;
  r.count   = B;
  r.seconds = secs;
  for (int32_t b = 0; b < B; ++b) {
    const int32_t tok = out_host_->tokens[b];
    if (tok < 0 || tok >= dims::kVocab) throw std::runtime_error("batched step produced an invalid token");
    r.tokens[b] = tok;
  }
  for (int32_t b = 0; b < B; ++b) {
    const BatchRow& row = rows[std::size_t(b)];
    rt_.bind_slot(row.slot);
    rt_.commit(std::span<const int32_t>(&row.anchor, 1));
  }
  return r;
}

void BatchRunner::enqueue_verify(int32_t B, int32_t W, cudaStream_t s, bool host_ple,
                                 bool sharded_greedy, const std::function<void()>& ple_ready) {
  Forward& fwd   = rt_.forward();
  Workspace& ws  = rt_.ws();
  const int32_t rows = B * W;
  step_copy(vin_dev_, vin_mapped_, sizeof(BatchVerifyInDev), s);
  // Per-entry config copies at fixed addresses for the drafter (its config pointer is captured).
  step_batch_gather_configs(vin_dev_, B, cfg_local_, s);
  BatchStepIo bio;
  bio.seqs          = vin_dev_->seqs;
  bio.row_positions = vin_dev_->positions;
  bio.ple_history   = &vin_dev_->ple_history[0][0];
  bio.views         = &views_;
  bio.B             = B;
  bio.W             = W;
  StepIo io;
  io.T         = rows;
  io.tokens    = vin_dev_->tokens;
  io.positions = vin_dev_->positions;
  io.pass      = W == 1 ? Pass::Decode : Pass::Verify;
  io.batch     = &bio;
  if (host_ple) {
    io.ple_ready_flag   = vple_ready_mapped_;
    io.ple_expected_seq = &vin_dev_->ple_seq;
  }
  fwd.embed(io, s);
  // DFlash2 context projection of the B*W taps on the background stream behind the last layers.
  cudaStream_t df_bg = nullptr;
  bool df_proj       = false;
  fwd.all_layers(io, s, [&](int32_t l) {
    if (l == 0 && host_ple && ple_ready) ple_ready();
    if (!df_proj && rt_.dflash_weights().tap_slot_for_layer(l) == k::kDflashNumTaps - 1) {
      df_bg   = fwd.fork_background(s);
      df_proj = true;
      fwd.dflash_context_proj(rows, df_bg ? df_bg : s, /*batched=*/true);
    }
  });
  if (!df_proj) fwd.dflash_context_proj(rows, s, /*batched=*/true);
  fwd.final_mixer(rt_.weights().mixer(), ws.X, rows, ws.mix, s, /*batched=*/true);
  if (sharded_greedy) {
    const auto& comm = rt_.tp2_worker()->rank0_comm();
    if (fwd.lm_head_q4_active(rows)) {
      fwd.lm_head_local_head4r(ws.mix, rows, comm.argmax_keys_self, s);
      k::tp2_sharded_argmax_keys_reduce(comm, /*flag_idx=*/80, rows, dims::kLocalVocab,
                                        vscratch_->targets, s);
    } else if (rows >= 17 && rows <= 256 && !rt_.options().dense_bf16) {
      k::tp2_sharded_argmax_keys_init(comm, rows, s);
      fwd.lm_head_local_argmax(ws.mix, rows, comm.argmax_keys_self, s, /*batched=*/true);
      k::tp2_sharded_argmax_keys_reduce(comm, /*flag_idx=*/80, rows, dims::kLocalVocab,
                                        vscratch_->targets, s);
    } else {
      fwd.lm_head_local(ws.mix, rows, ws.logits_half, s, /*batched=*/true);
      k::tp2_sharded_argmax_reduce(comm, /*flag_idx=*/80, rows, dims::kLocalVocab,
                                   ws.logits_half, vscratch_->targets, s);
    }
    step_batch_greedy_verify_from_targets(vscratch_->targets, B, W, vin_dev_, vout_dev_, s);
  } else {
    fwd.lm_head(ws.mix, rows, ws.logits, s, /*batched=*/true);

    // Acceptance: raw greedy entries by argmax, all others by 2.1's speculative acceptance.
    step_batch_greedy_verify(ws.logits, dims::kVocab, B, W, vin_dev_, vout_dev_, vscratch_, s);
    k::SpecAcceptBatchArgs a;
    a.drafts           = &vin_dev_->drafts[0][0];
    a.drafts_stride    = kStepMaxTokens;
    a.extent           = vin_dev_->k;
    a.in_length        = vin_dev_->length;
    a.configs          = vin_dev_->configs;
    a.dists            = vin_dev_->dists;
    a.draft_kind       = vin_dev_->draft_kind;
    a.skip             = vin_dev_->greedy;
    a.positions        = vin_dev_->positions;
    a.positions_stride = W;
    a.licensed         = vout_dev_->out[0].licensed;
    a.licensed_count   = &vout_dev_->out[0].licensed_count;
    a.accepted         = &vout_dev_->out[0].accepted;
    a.anchor           = &vout_dev_->out[0].anchor;
    a.length           = &vout_dev_->out[0].length;
    a.out_stride       = kStepOutStride;
    k::speculative_accept_batched(ws.logits, B, W, dims::kVocab, a, ws.accept_ws,
                                  ws.accept_ws_bytes, s);
  }
  const bool dp_dflash = (W > 1) && batched_draft_ && (B >= 4) &&
                         (rt_.tp2_worker() != nullptr) && rt_.tp2_worker()->has_dp_dflash();
  if (W > 1 && rt_.tp2_worker() != nullptr) {
    step_pack_batch_commits(vout_dev_, B, vscratch_->committed, s);
    k::tp2_bcast_i32(rt_.tp2_worker()->rank0_comm(), /*flag_idx=*/81,
                     dp_dflash ? (2 * B) : B, vscratch_->committed, nullptr, s);
  }
  const int32_t* n_commit = &vout_dev_->out[0].licensed_count;

  if (df_bg) fwd.join_background(s);
  // GDN deferred folds and PLE conv fold of the committed rows overlap the drafting on bg.
  const cudaStream_t bg     = fwd.fork_background(s);
  const cudaStream_t fold_s = bg ? bg : s;
  if (W == 1) {
    // The decode kernels folded every slot's pending verify columns in place (and PLE committed).
    for (int32_t p = 0; p < views_.num_loop_passes(); ++p) {
      k::gdn_pending_clear_batched(views_.gdn(p), vin_dev_->seqs, B, fold_s);
    }
  } else {
    for (int32_t p = 0; p < views_.num_loop_passes(); ++p) {
      k::gdn_pending_record_batched(views_.gdn(p), vin_dev_->seqs, B, n_commit, kStepOutStride,
                                    fold_s);
    }
    k::ple_fold_batched(views_.ple(), vin_dev_->seqs, ws.c_record, n_commit, kStepOutStride, B, W,
                        fold_s);
  }
  fwd.dflash_context_kv_write_all_batched(bio, n_commit, kStepOutStride, s);
  const int32_t drafted = batch_draft_slots(B, W);
  if (dp_dflash) {
    const int32_t B0 = B / 2;
    BatchStepIo bio0 = bio;
    bio0.B           = B0;
    enqueue_drafting(bio0, B0, W, drafted, /*batched=*/true, s);
    k::tp2_barrier(rt_.tp2_worker()->rank0_comm(), /*flag_idx=*/82, s);
  } else {
    enqueue_drafting(bio, B, W, drafted, batched_draft_, s);
  }
  step_batch_draft_confidence(dists_local_, drafted, vout_dev_, B, s);
  step_batch_scatter_dists(dists_local_, drafted, vin_dev_, B, s);
  fwd.join_background(s);
  step_copy(vout_mapped_, vout_dev_, sizeof(BatchVerifyOutDev), s);
}

BatchRunner::DraftLanes::~DraftLanes() {
  for (cudaEvent_t e : events) {
    if (e != nullptr) cudaEventDestroy(e);
  }
  for (cudaStream_t st : streams) {
    if (st != nullptr) cudaStreamDestroy(st);
  }
}

void BatchRunner::enqueue_drafting(const BatchStepIo& bio, int32_t B, int32_t W, int32_t draft_slots,
                                   bool batched, cudaStream_t s) {
  Forward& fwd = rt_.forward();
  if (batched) {
    DflashBatchDraft d = dscratch_;
    d.anchor           = &vout_dev_->out[0].anchor;
    d.anchor_stride    = kStepOutStride;
    d.pos0             = &vin_dev_->positions[0];
    d.pos0_stride      = W;
    d.add_count        = &vout_dev_->out[0].licensed_count;
    d.add_stride       = kStepOutStride;
    d.seq              = vin_dev_->draft_seq;
    d.cfg              = cfg_local_;
    d.drafts           = vout_dev_->out[0].mtp_drafts;
    d.drafts_stride    = kStepOutStride;
    d.dists            = dists_local_;
    d.supp_ids         = supp_dev_ + 4;
    d.supp_count       = supp_dev_;
    d.supp_stride      = kSuppStride;
    d.draft_slots      = draft_slots;
    fwd.dflash_draft_block_batched(bio, d, s);
    return;
  }
  for (int32_t b = 0; b < B; ++b) {
    StepOutDev* o = &vout_dev_->out[b];
    fwd.dflash_draft_block_entry(bio, b, supp_dev_ + std::size_t(b) * kSuppStride + 4,
                                 supp_dev_ + std::size_t(b) * kSuppStride, &o->anchor,
                                 &vin_dev_->positions[b * W], &o->licensed_count,
                                 &vin_dev_->draft_seq[b], &cfg_local_[b], o->mtp_drafts,
                                 dists_local_ + std::size_t(b) * k::kDflashDraftSlots,
                                 use_draft_head_, s);
  }
}

DecodeGraphExecutable& BatchRunner::verify_graph(int32_t B, int32_t W, bool host_ple,
                                                 bool sharded_greedy) {
  auto& g = graphs_[std::size_t((host_ple ? 2 : 0) + (sharded_greedy ? 1 : 0))][std::size_t(B)]
                   [std::size_t(W)];
  if (!g) {
    cudaStream_t s = rt_.stream();
    DecodeGraphDefinition def;
    // Nothing runs during capture: the host PLE flag is set after each launch instead.
    def.capture(s, [&] { enqueue_verify(B, W, s, host_ple, sharded_greedy, {}); });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    g = std::move(exec);
  }
  return *g;
}

int64_t BatchRunner::warmup_verify_graphs(int32_t max_batch, std::span<const int> widths) {
  if (!dflash_ || !use_graphs_) return 0;
  const bool host_ple       = !rt_.ple_in_vram();
  const bool sharded_greedy = rt_.tp2_worker() != nullptr;
  std::size_t free_before = 0, free_after = 0, total = 0;
  CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
  const int32_t b_hi = std::min(max_batch, kBatchMaxRows);
  auto* tp2          = rt_.tp2_worker();
  for (int32_t B : {2, 4, 8, 12, 16, 20, 24, 28, b_hi}) {
    if (B < 2 || B > b_hi) continue;
    const int32_t wmax = std::size_t(B) < widths.size() ? widths[std::size_t(B)] : 1;
    if (wmax <= 1) continue;
    const int32_t W = std::min({wmax, k::kMaxBatchWidth, kMaxVerifyRows / B});
    auto warm_one = [&](int32_t wt) {
      if (wt < 1 || wt > k::kMaxBatchWidth || B * wt > kMaxVerifyRows) return;
      verify_graph(B, wt, host_ple, sharded_greedy);
      if (tp2 != nullptr) {
        Tp2BatchVerifyArgs wa{};
        wa.B               = B;
        wa.W               = wt;
        wa.use_graph       = true;
        wa.async_ple       = host_ple;
        wa.sharded_greedy  = sharded_greedy;
        wa.dp_dflash       = (wt > 1) && batched_draft_ && (B >= 4) && tp2->has_dp_dflash();
        wa.vin_host_ptr    = vin_host_;
        wa.vple_ready_host = host_ple ? const_cast<uint32_t*>(vple_ready_host_) : nullptr;
        wa.r0_supp_dev     = supp_dev_;
        wa.r0_vout_dev     = vout_dev_;
        wa.r0_dists_local  = dists_local_;
        wa.r0_cfg_local    = cfg_local_;
        tp2->warmup_batch_verify(wa);
      }
    };
    if (W >= 1) {
      warm_one(W);
      if (B >= 16 && W >= 6) {
        warm_one(4);
        warm_one(3);
      } else if (B == 8 && W >= 6) {
        warm_one(6);
        warm_one(4);
      }
    }
    if (B * k::kMaxBatchWidth <= kMaxVerifyRows) {
      prefill_graph(B, k::kMaxBatchWidth, host_ple);
      if (tp2 != nullptr) {
        Tp2BatchVerifyArgs pa{};
        pa.B               = B;
        pa.W               = k::kMaxBatchWidth;
        pa.use_graph       = true;
        pa.async_ple       = host_ple;
        pa.sharded_greedy  = false;
        pa.prefill_only    = true;
        pa.vin_host_ptr    = vin_host_;
        pa.vple_ready_host = host_ple ? const_cast<uint32_t*>(vple_ready_host_) : nullptr;
        tp2->warmup_batch_verify(pa);
      }
    }
  }
  CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
  return int64_t(free_before) - int64_t(free_after);
}

BatchVerifyResult BatchRunner::verify(std::span<const BatchVerifyEntry> entries, int32_t W) {
  if (!dflash_) throw std::logic_error("BatchRunner::verify: needs the DFlash2 drafter");
  const auto B = static_cast<int32_t>(entries.size());
  if (B < 1 || B > kBatchMaxRows || W < 1 || W > k::kMaxBatchWidth || B * W > kMaxVerifyRows) {
    throw std::invalid_argument("BatchRunner::verify: B or W out of range");
  }
  for (int32_t b = 0; b < B; ++b) {
    const BatchVerifyEntry& e = entries[std::size_t(b)];
    if (e.slot < 0 || e.slot >= rt_.slot_count()) {
      throw std::out_of_range("BatchRunner::verify: slot out of range");
    }
    if (e.k < 0 || e.k > W - 1) throw std::invalid_argument("BatchRunner::verify: k > W - 1");
    for (int32_t c = 0; c < b; ++c) {
      if (entries[std::size_t(c)].slot == e.slot) {
        throw std::invalid_argument("BatchRunner::verify: duplicate slot");
      }
    }
  }
  cudaStream_t s = rt_.stream();
  std::memset(vin_host_, 0, sizeof(BatchVerifyInDev));
  io::NgramHistory hist[kBatchMaxRows];
  Tp2BatchVerifyArgs ta{};
  ta.B = B;
  ta.W = W;
  bool all_greedy = true;
  struct DirtySupp { int32_t b; std::size_t bytes; };
  DirtySupp dirty_supps[kBatchMaxRows];
  int32_t dirty_supp_n = 0;
  for (int32_t b = 0; b < B; ++b) {
    const BatchVerifyEntry& e = entries[std::size_t(b)];
    rt_.bind_slot_local(e.slot);
    const int32_t p0 = rt_.position();
    if (p0 + W + 1 > rt_.options().max_context) {
      throw std::length_error("batched verify exceeds the context capacity");
    }
    const int32_t cap = std::min(rt_.state().capacity(), p0 + W);
    rt_.state().ensure_capacity(cap);
    ta.slots[b]        = e.slot;
    ta.ensure_caps[b]  = cap;
    vin_host_->seqs[b] = k::BatchSeq{e.slot, p0, rt_.rope_delta(), e.k + 1};
    for (int32_t j = 0; j < W; ++j) {
      vin_host_->tokens[b * W + j]    = j == 0 ? e.anchor : (j <= e.k ? e.drafts[j - 1] : e.anchor);
      vin_host_->positions[b * W + j] = p0 + j;
    }
    for (int32_t j = 0; j < e.k; ++j) vin_host_->drafts[b][j] = e.drafts[j];
    vin_host_->k[b]      = e.k;
    vin_host_->length[b] = p0;
    hist[b]              = rt_.ngram_history();
    vin_host_->ple_history[b][0] = hist[b].prev1;
    vin_host_->ple_history[b][1] = hist[b].prev2;
    vin_host_->draft_seq[b]      = rt_.next_seq();
    const std::span<const int32_t> last = steps_.last_drafts(e.slot);
    vin_host_->draft_kind[b] = e.dflash_drafts && e.k > 0 && std::size_t(e.k) <= last.size() &&
                               std::equal(e.drafts, e.drafts + e.k, last.begin());
    vin_host_->greedy[b]  = steps_.raw_greedy(e.slot) ? 1 : 0;
    all_greedy            = all_greedy && (vin_host_->greedy[b] != 0);
    vin_host_->configs[b] = steps_.sampling_config(e.slot);
    vin_host_->dists[b]   = steps_.next_draft_dists(e.slot);
    // The slot's out-of-vocabulary supplement as StepRunner::step would upload it (the anchor
    // noted first), into entry b's buffers when it changed.
    rt_.note_dflash_tokens(std::span<const int32_t>(&e.anchor, 1));
    const std::span<const int32_t> supp = rt_.dflash_supplement();
    auto& up = supp_uploaded_[std::size_t(b)];
    if (!supp_valid_[std::size_t(b)] || up.size() != supp.size() ||
        !std::equal(supp.begin(), supp.end(), up.begin())) {
      int32_t* stage = supp_host_ + std::size_t(b) * kSuppStride;
      stage[0]       = int32_t(supp.size());
      std::copy(supp.begin(), supp.end(), stage + 4);
      const std::size_t bytes = align_up16(sizeof(int32_t) * (4 + supp.size()));
      dirty_supps[dirty_supp_n++] = {b, bytes};
      up.assign(supp.begin(), supp.end());
      supp_valid_[std::size_t(b)] = true;
    }
  }
  for (int32_t i = 0; i < dirty_supp_n; ++i) {
    const int32_t db = dirty_supps[i].b;
    step_copy(supp_dev_ + std::size_t(db) * kSuppStride,
              supp_mapped_ + std::size_t(db) * kSuppStride, dirty_supps[i].bytes, s);
  }
  static const bool pad_env = [] {
    const char* v = std::getenv("QWENGINE_PAD_BATCH_GRAPHS");
    return v == nullptr || std::atoi(v) != 0;
  }();
  const bool use_vgraph = use_graphs_ && (W > 1);
  const int32_t B_run =
      (pad_env && use_vgraph && rt_.has_pad_slot() && B >= 2)
          ? pad_verify_bucket(B, W, kBatchMaxRows)
          : B;
  if (B_run > B) {
    const int32_t ps = rt_.pad_slot();
    for (int32_t b = B; b < B_run; ++b) {
      ta.slots[b]        = ps;
      ta.ensure_caps[b]  = W;
      vin_host_->seqs[b] = k::BatchSeq{ps, 0, 0, 1};
      for (int32_t j = 0; j < W; ++j) {
        vin_host_->tokens[b * W + j]    = 0;
        vin_host_->positions[b * W + j] = j;
      }
      vin_host_->k[b]              = 0;
      vin_host_->length[b]         = 0;
      hist[b]                      = io::NgramHistory{dims::kEosToken, dims::kEosToken};
      vin_host_->ple_history[b][0] = dims::kEosToken;
      vin_host_->ple_history[b][1] = dims::kEosToken;
      vin_host_->draft_seq[b]      = 0;
      vin_host_->draft_kind[b]     = 0;
      vin_host_->greedy[b]         = 1;
      vin_host_->configs[b]        = steps_.sampling_config(entries[0].slot);
      vin_host_->dists[b]          = nullptr;
      if (supp_valid_[std::size_t(b)]) {
        int32_t* stage = supp_host_ + std::size_t(b) * kSuppStride;
        stage[0]       = 0;
        step_copy(supp_dev_ + std::size_t(b) * kSuppStride,
                  supp_mapped_ + std::size_t(b) * kSuppStride, 16, s);
        supp_uploaded_[std::size_t(b)].clear();
        supp_valid_[std::size_t(b)] = false;
      }
    }
  }
  ta.B                   = B_run;
  vin_host_->B           = B_run;
  vin_host_->W           = W;
  const uint32_t ple_seq = ++ple_seq_;
  vin_host_->ple_seq     = ple_seq;
  const bool host_ple    = !rt_.ple_in_vram();
  auto* tp2                 = rt_.tp2_worker();
  const bool sharded_greedy = (tp2 != nullptr) && all_greedy;
  DecodeGraphExecutable* graph =
      use_vgraph ? &verify_graph(B_run, W, host_ple, sharded_greedy) : nullptr;

  struct PleAsyncGuard {
    io::PleStore* store     = nullptr;
    volatile uint32_t* flag = nullptr;
    uint32_t seq            = 0;
    bool started            = false;
    void release() {
      if (started) store->gather_tokens_finish();
      started = false;
      std::atomic_thread_fence(std::memory_order_release);
      *flag = seq;
    }
    ~PleAsyncGuard() { release(); }
  } ple_guard{&rt_.ple_store(), vple_ready_host_, ple_seq, false};

  const auto t0 = std::chrono::steady_clock::now();
  if (host_ple) {
    rt_.ple_store().gather_seqs_begin(vin_host_->tokens, W, hist, B_run, rt_.ple_staging_host(),
                                      vple_ready_host_, ple_seq);
    ple_guard.started = true;
  } else {
    rt_.ple_store().note_lookups(static_cast<std::uint64_t>(B_run) * W * io::kNgramHeads);
  }
  if (tp2 != nullptr) {
    ta.use_graph       = (graph != nullptr);
    ta.async_ple       = host_ple;
    ta.sharded_greedy  = sharded_greedy;
    ta.dp_dflash       = (W > 1) && batched_draft_ && (B_run >= 4) && tp2->has_dp_dflash();
    ta.vin_host_ptr    = vin_host_;
    ta.vple_ready_host = host_ple ? const_cast<uint32_t*>(vple_ready_host_) : nullptr;
    ta.r0_supp_dev     = supp_dev_;
    ta.r0_vout_dev     = vout_dev_;
    ta.r0_dists_local  = dists_local_;
    ta.r0_cfg_local    = cfg_local_;
    tp2->begin_batch_verify(ta);
  }
  double launch_secs = 0;
  if (graph != nullptr) {
    const auto tl = std::chrono::steady_clock::now();
    graph->launch(s);
    launch_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl).count();
    (void)cudaStreamQuery(s);
    ple_guard.release();
  } else {
    enqueue_verify(B_run, W, s, host_ple, sharded_greedy, [&] {
      (void)cudaStreamQuery(s);
      ple_guard.release();
    });
  }
  ple_guard.release();
  const double ple_secs =
      host_ple ? std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() : 0.0;
  CUDA_CHECK(cudaStreamSynchronize(s));
  if (tp2 != nullptr) tp2->wait();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  BatchVerifyResult res;
  res.physical_batch = B_run;
  res.B       = B;
  res.W       = W;
  res.seconds = secs;
  res.launch_seconds = launch_secs;
  res.ple_seconds    = ple_secs;
  constexpr int32_t S = k::kDflashDraftSlots;
  // Every entry is checked before any is committed: a bad result throws with no slot's host
  // state (position, n-gram history, last drafts) advanced. The device side of every entry has
  // advanced by then; the caller fails all of them, and a failed slot is reset (or restored from
  // a snapshot) before it serves again.
  for (int32_t b = 0; b < B; ++b) {
    const BatchVerifyEntry& e = entries[std::size_t(b)];
    const StepOutDev& o       = vout_host_->out[b];
    StepResult& r             = res.results[b];
    r.count    = o.licensed_count;
    r.accepted = o.accepted;
    if (r.count < 1 || r.count > e.k + 1 || r.accepted != r.count - 1) {
      throw std::runtime_error("batched verify produced an invalid token count");
    }
    std::memcpy(r.licensed, o.licensed, sizeof(int32_t) * std::size_t(r.count));
    for (int32_t i = 0; i < r.count; ++i) {
      if (r.licensed[i] < 0 || r.licensed[i] >= dims::kVocab) {
        throw std::runtime_error("batched verify produced an invalid token");
      }
    }
  }
  // Use the same physical bucket that was captured on both ranks.
  const int32_t drafted = std::min(batch_draft_slots(B_run, W), S);
  for (int32_t b = 0; b < B; ++b) {
    const BatchVerifyEntry& e = entries[std::size_t(b)];
    const StepOutDev& o       = vout_host_->out[b];
    StepResult& r             = res.results[b];
    r.verified_width = W;
    r.mtp_count = drafted;
    std::memcpy(r.mtp_drafts, o.mtp_drafts, sizeof(int32_t) * std::size_t(drafted));
    std::memcpy(r.mtp_conf, o.draft_conf, sizeof(float) * std::size_t(drafted));
    std::memcpy(r.mtp_conf_expected, o.draft_conf_expected, sizeof(float) * std::size_t(drafted));
    r.seconds = secs;
    int32_t processed[kStepMaxTokens];
    processed[0] = e.anchor;
    for (int32_t j = 0; j < r.accepted; ++j) processed[j + 1] = r.licensed[j];
    rt_.bind_slot_local(e.slot);
    rt_.commit(std::span<const int32_t>(processed, std::size_t(r.accepted + 1)));
    steps_.set_last_drafts(e.slot, std::span<const int32_t>(r.mtp_drafts, std::size_t(drafted)));
  }
  return res;
}

void BatchRunner::enqueue_prefill_batch(int32_t B, int32_t W, cudaStream_t s, bool host_ple,
                                        const std::function<void()>& after_layer0) {
  Forward& fwd       = rt_.forward();
  Workspace& ws      = rt_.ws();
  const int32_t rows = B * W;
  step_copy(vin_dev_, vin_mapped_, sizeof(BatchVerifyInDev), s);
  BatchStepIo bio;
  bio.seqs          = vin_dev_->seqs;
  bio.row_positions = vin_dev_->positions;
  bio.ple_history   = &vin_dev_->ple_history[0][0];
  bio.views         = &views_;
  bio.B             = B;
  bio.W             = W;
  StepIo io;
  io.T         = rows;
  io.tokens    = vin_dev_->tokens;
  io.positions = vin_dev_->positions;
  io.pass      = Pass::Verify;
  io.batch     = &bio;
  io.x_gather  = XGatherMode::None;
  if (host_ple) {
    io.ple_ready_flag   = vple_ready_mapped_;
    io.ple_expected_seq = &vin_dev_->ple_seq;
  }
  fwd.embed(io, s);
  bool df_proj           = false;
  cudaStream_t df_bg     = nullptr;
  fwd.all_layers(io, s, [&](int32_t l) {
    if (l == 0 && after_layer0) after_layer0();
    if (!df_proj && rt_.dflash_weights().tap_slot_for_layer(l) == k::kDflashNumTaps - 1) {
      df_proj = true;
      df_bg   = fwd.fork_background(s);
      fwd.dflash_context_proj(rows, df_bg ? df_bg : s, /*batched=*/true);
    }
  });
  if (!df_proj) fwd.dflash_context_proj(rows, s, /*batched=*/true);
  if (df_bg) fwd.join_background(s);
  const cudaStream_t bg     = fwd.fork_background(s);
  const cudaStream_t fold_s = bg ? bg : s;
  for (int32_t p = 0; p < views_.num_loop_passes(); ++p) {
    k::gdn_pending_record_batched(views_.gdn(p), vin_dev_->seqs, B, vin_dev_->k, /*stride=*/1,
                                  fold_s);
  }
  k::ple_fold_batched(views_.ple(), vin_dev_->seqs, ws.c_record, vin_dev_->k, /*stride=*/1, B, W,
                      fold_s);
  fwd.dflash_context_kv_write_all_batched(bio, vin_dev_->k, /*stride=*/1, s);
  fwd.join_background(s);
}

DecodeGraphExecutable& BatchRunner::prefill_graph(int32_t B, int32_t W, bool host_ple) {
  auto& g = prefill_graphs_[host_ple ? 1u : 0u][std::size_t(B)][std::size_t(W)];
  if (!g) {
    cudaStream_t s = rt_.stream();
    DecodeGraphDefinition def;
    def.capture(s, [&] { enqueue_prefill_batch(B, W, s, host_ple); });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    g = std::move(exec);
  }
  return *g;
}

double BatchRunner::prefill_batch(std::span<const BatchPrefillEntry> entries, int32_t W) {
  if (!dflash_) throw std::logic_error("BatchRunner::prefill_batch: needs DFlash2");
  const auto B = static_cast<int32_t>(entries.size());
  if (B < 1 || B > kBatchMaxRows || W < 2 || W > k::kMaxBatchWidth || B * W > kMaxVerifyRows) {
    throw std::invalid_argument("BatchRunner::prefill_batch: B or W out of range");
  }
  cudaStream_t s = rt_.stream();
  io::NgramHistory hist[kBatchMaxRows];
  Tp2BatchVerifyArgs ta;
  ta.B            = B;
  ta.W            = W;
  ta.prefill_only = true;
  for (int32_t b = 0; b < B; ++b) {
    const BatchPrefillEntry& e = entries[std::size_t(b)];
    rt_.bind_slot(e.slot);
    const int32_t p0  = rt_.position();
    const int32_t cap = std::min(rt_.state().capacity(), p0 + W);
    rt_.state().ensure_capacity(cap);
    ta.slots[b]        = e.slot;
    ta.ensure_caps[b]  = cap;
    vin_host_->seqs[b] = k::BatchSeq{e.slot, p0, rt_.rope_delta(), e.k};
    for (int32_t j = 0; j < W; ++j) {
      vin_host_->tokens[b * W + j]    = j < e.k ? e.tokens[j] : e.tokens[e.k - 1];
      vin_host_->positions[b * W + j] = p0 + j;
    }
    vin_host_->k[b]              = e.k;
    vin_host_->length[b]         = p0;
    hist[b]                      = rt_.ngram_history();
    vin_host_->ple_history[b][0] = hist[b].prev1;
    vin_host_->ple_history[b][1] = hist[b].prev2;
  }
  static const bool pad_pf_env = [] {
    const char* v = std::getenv("QWENGINE_PAD_BATCH_GRAPHS");
    return v == nullptr || std::atoi(v) != 0;
  }();
  const bool use_pgraph = use_graphs_ && (W == k::kMaxBatchWidth);
  const int32_t B_run =
      (pad_pf_env && use_pgraph && rt_.has_pad_slot() && B >= 2)
          ? pad_verify_bucket(B, W, kBatchMaxRows)
          : B;
  if (B_run > B) {
    const int32_t ps = rt_.pad_slot();
    for (int32_t b = B; b < B_run; ++b) {
      ta.slots[b]        = ps;
      ta.ensure_caps[b]  = W;
      vin_host_->seqs[b] = k::BatchSeq{ps, 0, 0, 1};
      for (int32_t j = 0; j < W; ++j) {
        vin_host_->tokens[b * W + j]    = 0;
        vin_host_->positions[b * W + j] = j;
      }
      vin_host_->k[b]              = 1;
      vin_host_->length[b]         = 0;
      hist[b]                      = io::NgramHistory{dims::kEosToken, dims::kEosToken};
      vin_host_->ple_history[b][0] = dims::kEosToken;
      vin_host_->ple_history[b][1] = dims::kEosToken;
    }
  }
  ta.B                   = B_run;
  vin_host_->B           = B_run;
  vin_host_->W           = W;
  const uint32_t ple_seq = ++ple_seq_;
  vin_host_->ple_seq     = ple_seq;
  const bool host_ple    = !rt_.ple_in_vram();
  auto* tp2              = rt_.tp2_worker();
  DecodeGraphExecutable* graph =
      use_pgraph ? &prefill_graph(B_run, W, host_ple) : nullptr;

  struct PleAsyncGuard {
    io::PleStore* store     = nullptr;
    volatile uint32_t* flag = nullptr;
    uint32_t seq            = 0;
    bool started            = false;
    void release() {
      if (started) store->gather_tokens_finish();
      started = false;
      std::atomic_thread_fence(std::memory_order_release);
      *flag = seq;
    }
    ~PleAsyncGuard() { release(); }
  } ple_guard{&rt_.ple_store(), vple_ready_host_, ple_seq, false};

  const auto t0 = std::chrono::steady_clock::now();
  if (host_ple) {
    rt_.ple_store().gather_seqs_begin(vin_host_->tokens, W, hist, B_run, rt_.ple_staging_host(),
                                      vple_ready_host_, ple_seq);
    ple_guard.started = true;
  } else {
    rt_.ple_store().note_lookups(static_cast<std::uint64_t>(B_run) * W * io::kNgramHeads);
  }
  if (tp2 != nullptr) {
    ta.use_graph       = (graph != nullptr);
    ta.async_ple       = host_ple;
    ta.sharded_greedy  = false;
    ta.vin_host_ptr    = vin_host_;
    ta.vple_ready_host = host_ple ? const_cast<uint32_t*>(vple_ready_host_) : nullptr;
    tp2->begin_batch_verify(ta);
  }
  if (graph != nullptr) {
    graph->launch(s);
    (void)cudaStreamQuery(s);
    ple_guard.release();
  } else {
    enqueue_prefill_batch(B_run, W, s, host_ple, [&] {
      (void)cudaStreamQuery(s);
      ple_guard.release();
    });
  }
  ple_guard.release();
  CUDA_CHECK(cudaStreamSynchronize(s));
  if (tp2 != nullptr) tp2->wait();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  for (int32_t b = 0; b < B; ++b) {
    const BatchPrefillEntry& e = entries[std::size_t(b)];
    rt_.bind_slot(e.slot);
    rt_.commit(std::span<const int32_t>(e.tokens, std::size_t(e.k)));
    rt_.note_dflash_tokens(std::span<const int32_t>(e.tokens, std::size_t(e.k)));
  }
  return secs;
}

double BatchRunner::time_drafting(int32_t B, int32_t W, int32_t iters, bool batched) {
  if (!dflash_ || B < 1 || B > kBatchMaxRows || W < 1 || B * W > kMaxVerifyRows || iters < 1 ||
      (batched && !batch_draft_ok_)) {
    throw std::invalid_argument("BatchRunner::time_drafting: bad arguments");
  }
  Forward& fwd   = rt_.forward();
  cudaStream_t s = rt_.stream();
  BatchStepIo bio;
  bio.seqs          = vin_dev_->seqs;
  bio.row_positions = vin_dev_->positions;
  bio.ple_history   = &vin_dev_->ple_history[0][0];
  bio.views         = &views_;
  bio.B             = B;
  bio.W             = W;
  DecodeGraphDefinition def;
  def.capture(s, [&] {
    enqueue_drafting(bio, B, W, batch_draft_slots(B, W), batched, s);
    fwd.join_background(s);
  });
  DecodeGraphExecutable exec;
  exec.instantiate(def);
  exec.upload(s);
  exec.launch(s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0, s));
  for (int32_t i = 0; i < iters; ++i) exec.launch(s);
  CUDA_CHECK(cudaEventRecord(e1, s));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return double(ms) / iters;
}

int64_t BatchRunner::compare_drafting(int32_t B, int32_t W) {
  if (!dflash_ || !batch_draft_ok_ || B < 1 || B > kBatchMaxRows || W < 1 ||
      B * W > kMaxVerifyRows) {
    throw std::invalid_argument("BatchRunner::compare_drafting: bad arguments");
  }
  cudaStream_t s = rt_.stream();
  BatchStepIo bio;
  bio.seqs          = vin_dev_->seqs;
  bio.row_positions = vin_dev_->positions;
  bio.ple_history   = &vin_dev_->ple_history[0][0];
  bio.views         = &views_;
  bio.B             = B;
  bio.W             = W;
  const std::size_t dist_bytes = sizeof(k::DraftDistribution) * std::size_t(B) * k::kDflashDraftSlots;
  auto run = [&](bool batched, std::vector<unsigned char>& out) {
    // Poison the outputs so that a skipped or partial write shows up as a difference.
    CUDA_CHECK(cudaMemsetAsync(dists_local_, 0xA5, dist_bytes, s));
    for (int32_t b = 0; b < B; ++b) {
      CUDA_CHECK(cudaMemsetAsync(vout_dev_->out[b].mtp_drafts, 0xA5,
                                 sizeof(vout_dev_->out[b].mtp_drafts), s));
    }
    enqueue_drafting(bio, B, W, batch_draft_slots(B, W), batched, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    out.resize(dist_bytes + std::size_t(B) * sizeof(StepOutDev::mtp_drafts));
    CUDA_CHECK(cudaMemcpy(out.data(), dists_local_, dist_bytes, cudaMemcpyDeviceToHost));
    for (int32_t b = 0; b < B; ++b) {
      CUDA_CHECK(cudaMemcpy(out.data() + dist_bytes + std::size_t(b) * sizeof(StepOutDev::mtp_drafts),
                            vout_dev_->out[b].mtp_drafts, sizeof(StepOutDev::mtp_drafts),
                            cudaMemcpyDeviceToHost));
    }
  };
  std::vector<unsigned char> entry_wise, batched;
  run(false, entry_wise);
  run(true, batched);
  int64_t diff = 0;
  for (std::size_t i = 0; i < entry_wise.size(); ++i) diff += entry_wise[i] != batched[i];
  return diff;
}

}  // namespace qwengine::model
