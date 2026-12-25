#!/usr/bin/env bash
set -euo pipefail

cd /root/autodl-tmp/audited_suite_20261225
PY=/root/miniconda3/bin/python

echo "=== [GPU SUITE LAUNCH] Starting 4 parallel CUDA shards on RTX 3090 ==="
date -u +"%Y-%m-%dT%H:%M:%SZ"
rm -f GPU_ALL_DONE GPU_FAILED msu_deep/failures_shard*.jsonl aalto_deep/failures_shard*.jsonl gpu_shard_*.log
nvidia-smi

NUM_SHARDS=4
pids=()
for sid in 0 1 2 3; do
    $PY step3_run_audited_gpu_deep_suite.py \
        --dataset both \
        --num-shards $NUM_SHARDS \
        --shard-id $sid \
        --skip-profile \
        > gpu_shard_${sid}.log 2>&1 &
    pids+=($!)
    echo "Started shard $sid (PID=${pids[$sid]})"
done

fail=0
for sid in 0 1 2 3; do
    if ! wait "${pids[$sid]}"; then
        echo "ERROR: Shard $sid exited with failure!"
        fail=1
    else
        echo "Shard $sid finished cleanly."
    fi
done

if [ "$fail" -ne 0 ]; then
    touch GPU_FAILED
    echo "=== GPU SUITE ENCOUNTERED ERRORS; CHECK failures_shard*.jsonl ==="
    exit 1
fi

echo "=== Running Uncontended Single-Process Hardware Latency Profile ==="
$PY step3_run_audited_gpu_deep_suite.py --profile-only | tee gpu_hardware_profile.log

echo "=== Running Step 4 Full Forensic Verification & Multi-Seed Summarizer ==="
$PY step4_verify_and_summarize.py --mode full | tee step4_full_verification.log
touch GPU_ALL_DONE
echo "=== ALL AUDITED GPU EXPERIMENTS & VERIFICATION 100% COMPLETE ==="
date -u +"%Y-%m-%dT%H:%M:%SZ"
