#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# The GEMM + all-scatter performance regression suite: each example runs on 8
# ranks with --validate, and must reach its TFLOPs threshold
# (run_perf_benchmark.sh). Every benchmark runs even if an earlier one fails;
# the exit code is nonzero if any did.
#
# Usage: run_perf_suite.sh
#   PERF_MEASURE_ONLY=1  report TFLOPs without enforcing thresholds (for
#                        re-measuring them on new hardware)
#   PERF_REPEAT=N        run the suite N times (default 1)
#
# Thresholds are for 8x AMD Instinct MI355X, the CI runner's GPUs: 90% of the
# slowest of 6 runs on two nodes (2026-11-30; min/median TFLOPs 2770/2818,
# 1841/1866, 2247/2252, 1777/1789 in the order below). Re-measure with
# PERF_MEASURE_ONLY=1 PERF_REPEAT=3 when the hardware or the examples change.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# example | TFLOPs threshold | benchmark arguments
BENCHMARKS=(
    "10_gemm_all_scatter_wg_specialization|2493|-m 16384 -n 16384 -k 16384 --BLK_M 128 --BLK_N 128 --BLK_K 64 --gsize_m 6 --gemm_sms 192"
    "07_gemm_all_scatter|1656|-m 16384 -n 16384 -k 16384 --BLK_M 256 --BLK_N 64 --BLK_K 64 --gsize_m 6 --gemm_sms 256"
    "11_gemm_all_scatter_producer_consumer|2021|-m 16384 -n 16384 -k 16384 --BLK_M 128 --BLK_N 128 --BLK_K 64 --gsize_m 6 --gemm_sms 256 --comm_sms 48"
    "12_gemm_all_scatter_bulk_synchronous|1599|-m 16384 -n 16384 -k 16384 --BLK_M 128 --BLK_N 128 --BLK_K 64 --gsize_m 6 --gemm_sms 256"
)

failed=()
for ((rep = 1; rep <= ${PERF_REPEAT:-1}; rep++)); do
    for entry in "${BENCHMARKS[@]}"; do
        IFS='|' read -r example threshold args <<< "$entry"
        if [ "${PERF_MEASURE_ONLY:-0}" = 1 ]; then
            threshold=0
        fi
        echo "::group::$example (run $rep, threshold $threshold)"
        # shellcheck disable=SC2086  # args is a list of flags
        if ! bash "$SCRIPT_DIR/run_perf_benchmark.sh" "$example" "$threshold" $args; then
            failed+=("$example(run $rep)")
        fi
        echo "PERF_RESULT $example run=$rep tflops=$(jq -r '.tflops // "none"' perf_result.json 2>/dev/null || echo none)"
        rm -f perf_result.json
        echo "::endgroup::"
    done
done

if [ ${#failed[@]} -gt 0 ]; then
    echo "[PERF-SUITE] FAILED: ${failed[*]}"
    exit 1
fi
echo "[PERF-SUITE] all benchmarks passed"
