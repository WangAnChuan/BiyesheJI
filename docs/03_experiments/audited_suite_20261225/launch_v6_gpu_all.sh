#!/usr/bin/env bash
set -euo pipefail
export PATH="/root/miniconda3/bin:${PATH}"

SUITE_DIR="/root/autodl-tmp/audited_suite_20261225"
cd "${SUITE_DIR}"

NUM_SHARDS="${1:-4}"
EXTRA_ARGS="${2:-}"

echo "[$(date -Iseconds)] Launching Thermal-Mamba V6 GPU Suite (${NUM_SHARDS} shards) ${EXTRA_ARGS}"

pids=()
for ((s=0; s<NUM_SHARDS; s++)); do
    python -u step6_run_tm_v6_audited.py \
        --dataset both \
        --num-shards "${NUM_SHARDS}" \
        --shard-id "${s}" \
        ${EXTRA_ARGS} \
        > "step6_v6_shard${s}.log" 2>&1 &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        fail=1
    fi
done

if [[ "${fail}" -ne 0 ]]; then
    echo "[ERROR] One or more V6 GPU shards failed! Check step6_v6_shard*.log" >&2
    exit 1
fi

echo "[$(date -Iseconds)] All ${NUM_SHARDS} V6 shards completed!"
