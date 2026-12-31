#pragma once

// Lock-free, CUDA-Graph-capturable 2-GPU NVLink4 P2P collectives for Qwen4-35B-A3B TP2.
// Single-process symmetric P2P: rank 0 on dev0, rank 1 on dev1 with bidirectional peer access.
// All device pointers on peer are directly dereferenced over NVLink4 via ld/st.sys.

#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>

namespace qwengine::kernels {

inline constexpr int kTp2RingSlots  = 4;
inline constexpr int kTp2MaxFlags   = 256;
inline constexpr int kTp2BcastWords = 4096;
inline constexpr int kTp2Ll16MaxT   = 32;
inline constexpr int kTp2Ll16U64PerTok = 1024;  // 256 threads x 4 x (u32 bf16x2 + u32 tag)

// Per-rank view passed to kernels (value-copied into kernel args, CUDA-graph safe).
struct Tp2RankComm {
    int rank               = 0;
    int device             = 0;
    int peer_device        = 1;
    int max_tokens         = 0;
    __nv_bfloat16* ar_self[kTp2RingSlots]{};
    __nv_bfloat16* ar_peer[kTp2RingSlots]{};
    std::uint64_t* ll16_self[kTp2RingSlots]{};
    std::uint64_t* ll16_peer[kTp2RingSlots]{};
    std::uint32_t* flags_self = nullptr;  // [kTp2MaxFlags] on self GPU
    std::uint32_t* flags_peer = nullptr;  // [kTp2MaxFlags] on peer GPU
    std::uint32_t* step_seq   = nullptr;  // [1] monotonic step counter on self GPU
    std::uint64_t* argmax_keys_self = nullptr;  // [max_tokens] packed (ord_f32<<32 | ~idx) on self GPU
    std::uint64_t* argmax_keys_peer = nullptr;  // [max_tokens] on peer GPU
    std::int32_t* bcast_self  = nullptr;  // [kTp2BcastWords] on self GPU
    std::int32_t* bcast_peer  = nullptr;  // [kTp2BcastWords] on peer GPU
    __nv_bfloat16* mix_self   = nullptr;  // ws.mix on self GPU (for SP-GR AllGather)
    __nv_bfloat16* mix_peer   = nullptr;  // ws.mix on peer GPU
    float* x_self             = nullptr;  // ws.X on self GPU (for SP-GR exit AllGather)
    float* x_peer             = nullptr;  // ws.X on peer GPU

    [[nodiscard]] __nv_bfloat16* partial_buf(int slot) const noexcept {
        return ar_self[slot & (kTp2RingSlots - 1)];
    }
    [[nodiscard]] __nv_bfloat16* peer_partial_buf(int slot) const noexcept {
        return ar_peer[slot & (kTp2RingSlots - 1)];
    }
};

// Owns symmetric NVLink4 P2P buffers on both GPUs.
class Tp2Comm {
public:
    Tp2Comm(int dev0, int dev1, int max_tokens);
    ~Tp2Comm();
    Tp2Comm(const Tp2Comm&)            = delete;
    Tp2Comm& operator=(const Tp2Comm&) = delete;

    [[nodiscard]] const Tp2RankComm& rank(int r) const noexcept { return ranks_[r]; }
    [[nodiscard]] int device(int r) const noexcept { return ranks_[r].device; }
    [[nodiscard]] int max_tokens() const noexcept { return max_tokens_; }

    // Bind peer workspace pointers for Sequence-Parallel GR (call once after workspaces exist).
    void set_peer_ws(__nv_bfloat16* r0_mix, __nv_bfloat16* r1_mix, float* r0_x, float* r1_x);

    // Reset sequence counters and flags on both GPUs (call outside CUDA graph if needed).
    void reset();

private:
    int max_tokens_ = 0;
    std::array<Tp2RankComm, 2> ranks_{};
};

// Increment per-GPU step sequence counter (call once at the start of every forward/graph).
void tp2_begin_step(const Tp2RankComm& comm, cudaStream_t stream);

// Pure 2-GPU NVLink4 barrier at `flag_idx` (uses *comm.step_seq).
void tp2_barrier(const Tp2RankComm& comm, int flag_idx, cudaStream_t stream);

// AllReduce partial FP32 [T, 2048] in comm.partial_buf(ar_idx) across NVLink4 and fuse
// 4-stream GR residual write: X[t, s*2048 + d] += inj[t, s] * (self + peer).
// For T <= 32, executes as ONE single fused barrier+reduce+gr_write kernel launch!
void tp2_allreduce_gr_write(const Tp2RankComm& comm, int ar_idx, int T, const float* inj,
                            float* X, cudaStream_t stream);

// FUSED_AR_MHC: AllReduce partial FP32 [T, 2048] + 4-stream GR write into X +
// immediately compute NEXT block's RMSNorm(X, next_hc_norm) -> Xn (BF16 [T, 8192]) and
// optional next_inj (FP32 [T, 4] = dot(Xn, next_inject)).
// Eliminates 80 kernel launches + 80 x 32 KB DRAM roundtrips per step!
void tp2_allreduce_gr_write_norm(const Tp2RankComm& comm, int ar_idx, int T, const float* inj,
                                 float* X, const float* next_hc_norm,
                                 const __nv_bfloat16* next_inject, __nv_bfloat16* Xn,
                                 float* next_inj_out, cudaStream_t stream);

// Plain AllReduce sum in-place into dst (FP32 [T, 2048]) from comm.partial_buf(ar_idx).
void tp2_allreduce_f32(const Tp2RankComm& comm, int ar_idx, int T, float* dst, cudaStream_t stream);

// Plain 1-hop LL16 NVLink4 AllReduce sum from comm.partial_buf(ar_idx) -> dst (BF16 [T, 2048])
// on both ranks (T <= kTp2Ll16MaxT; falls back to barrier+reduce for larger T).
void tp2_allreduce_bf16_ll16(const Tp2RankComm& comm, int ar_idx, int T, __nv_bfloat16* dst,
                             cudaStream_t stream);

// Rank 1 copies its [T, local_vocab] logits slice directly into Rank 0's [T, full_vocab]
// at column offset `local_vocab` over NVLink4, then signals `flag_idx`.
// Rank 0 waits on `flag_idx`.
void tp2_gather_logits_half(const Tp2RankComm& comm, int flag_idx, int T, int local_vocab,
                            int full_vocab, const float* local_logits, float* rank0_full_logits,
                            cudaStream_t stream);

// Rank 0 copies `n_words` int32 words from `src_self` into Rank 1's `dst_peer` (via bcast_peer)
// and signals `flag_idx`; Rank 1 waits on `flag_idx` and copies into `dst_self`.
void tp2_bcast_i32(const Tp2RankComm& comm, int flag_idx, int n_words, const std::int32_t* src_r0,
                   std::int32_t* dst_r1, cudaStream_t stream);

// Sharded TP2 greedy argmax over local [T, local_vocab] FP32 logits without gathering full logits.
void tp2_sharded_argmax_reduce(const Tp2RankComm& comm, int flag_idx, int T, int local_vocab,
                               const float* local_logits, std::int32_t* out_targets_r0,
                               cudaStream_t stream);

// Zero packed argmax keys [0..T-1] before fused lm_head_local_argmax.
void tp2_sharded_argmax_keys_init(const Tp2RankComm& comm, int T, cudaStream_t stream);

// Exchange packed uint64 argmax keys across NVLink4 and write final vocab ids on rank 0.
void tp2_sharded_argmax_keys_reduce(const Tp2RankComm& comm, int flag_idx, int T, int local_vocab,
                                    std::int32_t* out_targets_r0, cudaStream_t stream);

// Sequence-Parallel GR collectives (100% bit-exact, T even):
// 1. AllGather ws.mix [T, 2048] BF16: each rank already wrote its T/2 half into mix_self[t_off..].
void tp2_allgather_mix_bf16(const Tp2RankComm& comm, int flag_idx, int T, cudaStream_t stream);

// 2. Reduce-Scatter AR + GR write + next GR norm over this rank's T/2 slice (t_off = rank * T/2).
void tp2_reduce_scatter_gr_write_norm(const Tp2RankComm& comm, int ar_idx, int T,
                                      const float* inj_half, float* X_half,
                                      const float* next_hc_norm, const __nv_bfloat16* next_inject,
                                      __nv_bfloat16* Xn_half, float* next_inj_half,
                                      cudaStream_t stream, bool local_peer_inbox = false,
                                      std::uint8_t* a8_codes = nullptr, float* a8_scales = nullptr);

// 3. Reduce-Scatter AR + GR write over this rank's T/2 slice (Layer 39 exit).
void tp2_reduce_scatter_gr_write(const Tp2RankComm& comm, int ar_idx, int T,
                                 const float* inj_half, float* X_half, cudaStream_t stream, bool local_peer_inbox = false);

// 4. AllGather ws.X [T, 8192] FP32 across ranks at the end of SP-GR.
void tp2_allgather_x_f32(const Tp2RankComm& comm, int flag_idx, int T, cudaStream_t stream);

// 5. Gather only the last row (T - 1) of ws.X [1, 8192] FP32 from Rank 1 to Rank 0 (32 KB vs 67 MB).
void tp2_gather_x_last_row_f32(const Tp2RankComm& comm, int flag_idx, int T, cudaStream_t stream);

// -----------------------------------------------------------------------------
// D3 Context-Parallel (CP2) 1-layer-staggered P2P state push & wait over NVLink4.
// Uses comm.flags_self/peer[200 + layer] (layer in 0..39) with monotonic sequence
// numbers so consecutive CP2 prefills never race or require global resets.
inline constexpr int kTp2CpFlagBase = 200;
inline constexpr int kTp2CpMaxSegs  = 12;

struct CpSeg {
    const void* src   = nullptr;
    void* dst         = nullptr;
    std::size_t bytes = 0;
};

struct CpLayerPushDesc {
    int nsegs = 0;
    CpSeg segs[kTp2CpMaxSegs]{};
    void add(const void* src, void* dst, std::size_t bytes) noexcept {
        if (bytes == 0 || src == nullptr || dst == nullptr || nsegs >= kTp2CpMaxSegs) return;
        segs[nsegs++] = {src, dst, bytes};
    }
};

// Spin until peer has pushed layer `layer` with sequence >= `seq`.
void tp2_cp_wait_layer(const Tp2RankComm& comm, int layer, std::uint32_t seq, cudaStream_t stream);

// Push all state segments in `desc` to peer over NVLink4 (16-CTA P2P kernel) and
// release `comm.flags_peer[kTp2CpFlagBase + layer] = seq`.
void tp2_cp_push_layer(const Tp2RankComm& comm, int layer, std::uint32_t seq,
                       const CpLayerPushDesc& desc, cudaStream_t stream);

// Local (zero-NVLink) sum of two BF16 partials [T, 2048] + 4-stream GR write into X +
// fused next-block RMSNorm (Xn) and inject (next_inj) in ONE pass over X.
void tp2_cp_local_add_gr_write_norm(const __nv_bfloat16* a, const __nv_bfloat16* b, int T,
                                    const float* inj, float* X,
                                    const float* next_hc_norm, const __nv_bfloat16* next_inject,
                                    __nv_bfloat16* Xn, float* next_inj, cudaStream_t stream,
                                    std::uint8_t* a8_codes = nullptr, float* a8_scales = nullptr);

}  // namespace qwengine::kernels
