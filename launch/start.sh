#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/home/artik/models/Qwen4-35B-A3B-NVIDIA-QAD-SM86-pi-unc}"
DFLASH_DIR="${DFLASH_DIR:-/home/artik/models/qwen4-dflash2-dari-d10-w7-onpolicy}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8020}"
CTX="${CTX:-32768}"
SLOTS="${SLOTS:-32}"

# Wave C unified SM86 profile (strictly 250 W/card). Set QWENGINE_STRICT_HEAD=1 for full FP8 head.
export QWENGINE_STRICT_HEAD="${QWENGINE_STRICT_HEAD:-0}"
export QWENGINE_CP_PREFILL="${QWENGINE_CP_PREFILL:-0}"
export QWENGINE_TP2_LL16_MAX_T="${QWENGINE_TP2_LL16_MAX_T:-32}"
export QWENGINE_TP=2
export QWENGINE_DENSE_INT8=1
export QWENGINE_DENSE_INT8_H64=1
# Per-shape INT8-A8 min_tokens (48 with BM=64/128 tiles) active by default; override via QWENGINE_INT8_A8_MIN_T
export QWENGINE_DFLASH_FP4="${QWENGINE_DFLASH_FP4:-2}"
export QWENGINE_TP2_SP_GR=1
export QWENGINE_TP2_DP_DFLASH=1
export QWENGINE_PAD_BATCH_GRAPHS=1
export QWENGINE_BATCH_W="${QWENGINE_BATCH_W:-13:6,14:6,15:6,16:6,17:6,18:6,19:6,20:6,21:6,22:6,23:6,24:6,25:6,26:6,27:6,28:6,29:6,30:6,31:6,32:6}"

exec "${QWENGINE_BUILD_DIR:-$ROOT/build-tp2-sm86}/apps/qwengine-serve" \
  --model-dir "$MODEL_DIR" \
  --dflash-dir "$DFLASH_DIR" \
  --host "$HOST" --port "$PORT" \
  --no-vision --no-thinking --snapshots 0 \
  --slots "$SLOTS" --max-active "$SLOTS" --max-batch "$SLOTS" --max-pending 64 \
  --ctx "$CTX" --prefill-chunk 4096 "$@"
