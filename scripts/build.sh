#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PATH="/usr/local/cuda-13.5/bin:/usr/local/cuda/bin:$PATH"
cmake --preset tp2-sm86
cmake --build build-tp2-sm86 --target qwengine-serve qwengine-bench qwengine-profile test_nvlink_tp2 test_nvfp4_moe test_ple_and_kernels -j "$(nproc)"
echo "[build.sh] Built build-tp2-sm86 cleanly."
