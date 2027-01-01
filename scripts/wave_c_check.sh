#!/usr/bin/env bash
# Run manually in a disposable Wave C checkout on a dedicated, idle TP2 test host.
# No power setting, service control, production build directory or model access.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == cpu ]]; then
    d=$(mktemp -d "${TMPDIR:-/tmp}/wave-c-cpu.XXXXXXXX")
    trap 'rm -rf -- "$d"' EXIT
    unset QWENGINE_GREEDY_TAU QWENGINE_SPEC_CONF QWENGINE_BATCH_SPEC_CONF
    "${CXX:-c++}" -std=c++20 -Wall -Wextra -Werror -Iinclude -Isrc \
        -fsanitize=address,undefined -g src/engine/speculation.cpp tests/test_verify_policy.cpp -o "$d/verify"
    "$d/verify"
    QWENGINE_GREEDY_TAU=0.25 "$d/verify" 2 2
    QWENGINE_GREEDY_TAU=0 "$d/verify" 7 2
    QWENGINE_GREEDY_TAU=nan "$d/verify" 3 2
    QWENGINE_SPEC_CONF=0.18/2 QWENGINE_GREEDY_TAU=0.25 "$d/verify" 3 3
    python3 -B tests/test_wave_c_http.py -v
    exit
fi
if [[ ${1:-} != isolated-gpu ]]; then
    echo 'Usage: bash scripts/wave_c_check.sh cpu|isolated-gpu' >&2
    exit 2
fi
check_host() {
    local state pids
    state=$(nvidia-smi --query-gpu=name,power.limit,memory.used,utilization.gpu --format=csv,noheader,nounits)
    printf '%s\n' "$state"
    awk -F, 'NF!=4 || $1 !~ /RTX 3090$/ || $2+0!=250 || $3 !~ /^ *[0-9]+$/ || $3+0>256 || $4 !~ /^ *0$/ {bad=1} END{exit (bad || NR!=2)}' <<<"$state" || { echo 'Need two idle 3090s, 250 W each' >&2; exit 1; }
    pids=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits \
        | awk -F', *' 'NF>=3 && !($2 ~ /\/(lightdm-gtk-greeter|Xorg)$/ && $3+0 <= 64) {print}')
    [[ -z $pids ]] || { echo "GPU already in use: $pids" >&2; exit 1; }
    [[ $(df -Pk . | awk 'END{print $4}') -gt $((170*1024*1024)) ]] || { echo 'Keep disk reserve' >&2; exit 1; }
}
check_host
export PATH="/usr/local/cuda-13.5/bin:$PATH"
command -v nvcc && nvcc --version
command -v compute-sanitizer >/dev/null
export QWENGINE_STRICT_HEAD=1 QWENGINE_TP2_LL16=1
unset QWENGINE_MOE_TM_BATCH QWENGINE_GREEDY_TAU QWENGINE_SPEC_CONF QWENGINE_BATCH_SPEC_CONF
build=$(mktemp -d "$PWD/build-wave-c.XXXXXXXX")
echo "Isolated build: $build"
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DQWENGINE_BUILD_TESTS=ON -DQWENGINE_TP_SIZE=2 -DCMAKE_CUDA_COMPILER="$(command -v nvcc)"
cmake --build "$build" -j "${JOBS:-6}" --target qwengine-serve test_batching test_head_b1 \
    test_verify_policy test_text_and_spec test_nvfp4_moe test_nvlink_tp2 test_dflash2 test_ple_and_kernels
sha256sum "$build"/apps/qwengine-serve "$build"/tests/test_* > "$build/binaries.sha256"
check_host
ctest --test-dir "$build" --output-on-failure --no-tests=error -j1 --timeout 240 \
    -R '^(draft_stride|verify_policy|verify_policy_greedy|text_and_spec|nvlink_tp2|dflash2|nvfp4_moe|ple_and_kernels|batching)$'
for tm in 8 16 32 64; do
    QWENGINE_MOE_TM_BATCH="$tm" timeout 120 "$build/tests/test_nvfp4_moe"
done
# B1 intentionally bypasses the strict runtime dispatch here. A mismatch means
# experimental screening is NOT exact, never a PASS for that mode.
set +e
timeout 120 "$build/tests/test_head_b1" --strict-b1 > "$build/b1.log" 2>&1
rc=$?
set -e
if [[ $rc == 1 ]] && [[ $(grep -c '^WaveC strict B1 ' "$build/b1.log") == 12 ]] && grep -Eq 'mismatches=[1-9]' "$build/b1.log"; then
    echo 'B1-INEXACT: excluded from strict profile'
elif [[ $rc != 0 ]] || [[ $(grep -c '^WaveC strict B1 .*mismatches=0$' "$build/b1.log") != 12 ]]; then
    echo 'B1 diagnostic failed or missing' >&2; exit 1
fi
timeout 300 compute-sanitizer --tool memcheck --error-exitcode 40 "$build/tests/test_batching" --wave-c-only
timeout 900 compute-sanitizer --tool racecheck --error-exitcode 41 "$build/tests/test_batching"
echo 'Kernel checks completed; HTTP, quality and model parity still required.'
