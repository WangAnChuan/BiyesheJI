#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/audited_suite_20261225
PY=/root/miniconda3/bin/python

rm -f V5_GPU_ALL_DONE
echo "=== [1/4] Stage M4 Unit-Test & Zero-Leakage Assertions ($(date -Is)) ===" | tee v5_gpu_master.log
$PY step5_run_tm_v5_audited.py --run-unit-tests 2>&1 | tee step5_m4_unit_tests.log | tee -a v5_gpu_master.log

echo "=== [2/4] Uncontended Single-Process RTX 3090 Latency & VRAM Profiling ($(date -Is)) ===" | tee -a v5_gpu_master.log
if [ ! -f final_audited_summaries/hardware_efficiency_profile_with_v5.csv ]; then
    $PY step5_run_tm_v5_audited.py --profile-only 2>&1 | tee step5_v5_hardware_profile.log | tee -a v5_gpu_master.log
else
    echo "  [SKIP] hardware_efficiency_profile_with_v5.csv already recorded uncontended." | tee -a v5_gpu_master.log
fi

echo "=== [3/4] Launching 4-Shard Parallel Zero-Leakage V5 Suite (375 Runs: MSU 259 + Aalto 116) ($(date -Is)) ===" | tee -a v5_gpu_master.log
pids=()
for sid in 0 1 2 3; do
    $PY step5_run_tm_v5_audited.py --dataset both --num-shards 4 --shard-id "$sid" > "v5_gpu_shard_${sid}.log" 2>&1 &
    pids+=($!)
    echo "  Started shard $sid (PID=${pids[$sid]})" | tee -a v5_gpu_master.log
done

fail=0
for sid in 0 1 2 3; do
    if wait "${pids[$sid]}"; then
        echo "  [OK] Shard $sid completed cleanly ($(date -Is))" | tee -a v5_gpu_master.log
    else
        echo "  [FAIL] Shard $sid exited with error ($(date -Is))" | tee -a v5_gpu_master.log
        fail=1
    fi
done

if [ "$fail" -ne 0 ]; then
    echo "ERROR: One or more V5 GPU shards failed!" | tee -a v5_gpu_master.log
    exit 1
fi

echo "=== [4/4] Stage M5 Lossless Float64 Recompute Verification & Exact Paired Statistical Tests ($(date -Is)) ===" | tee -a v5_gpu_master.log
$PY step5_run_tm_v5_audited.py --summarize-and-test 2>&1 | tee step5_m5_verify_and_stats.log | tee -a v5_gpu_master.log

touch V5_GPU_ALL_DONE
echo "=== [V5_GPU_ALL_DONE] All 475 V5 runs verified & summarized cleanly at $(date -Is) ===" | tee -a v5_gpu_master.log
