#!/usr/bin/env bash
set -euo pipefail
export PATH="/root/miniconda3/bin:${PATH}"

SUITE_DIR="/root/autodl-tmp/audited_suite_20261225"
cd "${SUITE_DIR}"

STAGE="${1:-fast_gate}"   # "preflight" | "fast_gate" | "finals" | "tournament" | "full"
NUM_SHARDS="${2:-4}"
ARG3="${3:-v7p_proposal_bissd}"

run_sharded() {
    local log_prefix="$1"
    shift
    local pids=()
    for ((s=0; s<NUM_SHARDS; s++)); do
        python -u step7_run_tm_v7_audited.py \
            --num-shards "${NUM_SHARDS}" \
            --shard-id "${s}" \
            "$@" \
            > "${log_prefix}_shard${s}.log" 2>&1 &
        pids+=($!)
    done
    local fail=0
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then fail=1; fi
    done
    if [[ "${fail}" -ne 0 ]]; then
        echo "[ERROR] One or more shards failed! Check ${log_prefix}_shard*.log" >&2
        exit 1
    fi
}

case "${STAGE}" in
    preflight)
        echo "[$(date -Iseconds)] Stage 0: Server Zero-Leakage Unit Tests + RTX 3090 Hardware Profile"
        python -u step7_run_tm_v7_audited.py --run-unit-tests > step7_v7_unittests.log 2>&1
        cat step7_v7_unittests.log
        python -u step7_run_tm_v7_audited.py --profile-only > step7_v7_hardware_profile.log 2>&1
        cat step7_v7_hardware_profile.log
        ;;

    fast_gate)
        echo "[$(date -Iseconds)] Stage 1A: 7-Candidate Fast Gate (MSU S4 + Aalto A3_LOBO3F, Seed 0, 63 runs, ${NUM_SHARDS} shards)"
        run_sharded "step7_v7_fast_msu" --mode tournament --dataset msu --protocols S4 --seeds 0
        run_sharded "step7_v7_fast_aalto" --mode tournament --dataset aalto --protocols A3_LOBO3F --seeds 0
        python -u step7_run_tm_v7_audited.py --summarize-tournament > step7_v7_fast_gate_summary.log 2>&1
        cat step7_v7_fast_gate_summary.log
        ;;

    finals)
        # ARG3 = comma-separated finalists, e.g. "v7p_proposal_bissd,v7d_vssd_sam,v7e_multiscale_vssd_sam"
        echo "[$(date -Iseconds)] Stage 1B: Finalists Full Core Protocols (${ARG3}, Seed 0, ${NUM_SHARDS} shards)"
        run_sharded "step7_v7_finals" --mode tournament --dataset both --models "${ARG3}" --seeds 0
        python -u step7_run_tm_v7_audited.py --summarize-tournament > step7_v7_finals_summary.log 2>&1
        cat step7_v7_finals_summary.log
        ;;

    tournament)
        echo "[$(date -Iseconds)] Full 7-Candidate Seed-0 Tournament (238 runs, ${NUM_SHARDS} shards)"
        run_sharded "step7_v7_tourney" --mode tournament --dataset both --seeds 0
        python -u step7_run_tm_v7_audited.py --summarize-tournament > step7_v7_tourney_summary.log 2>&1
        cat step7_v7_tourney_summary.log
        ;;

    full)
        # ARG3 = single winner model name, e.g. "v7p_proposal_bissd"
        echo "[$(date -Iseconds)] Stage 2: Full 3-Seed + 4 Subtractive Ablations for winner=${ARG3} (${NUM_SHARDS} shards)"
        run_sharded "step7_v7_full" --mode full --winner-model "${ARG3}" --dataset both
        python -u step7_run_tm_v7_audited.py --summarize-full --winner-model "${ARG3}" > step7_v7_full_summary.log 2>&1
        cat step7_v7_full_summary.log
        echo "[$(date -Iseconds)] V7_FULL_DONE (winner=${ARG3})"
        ;;

    *)
        echo "Usage: $0 [preflight|fast_gate|finals|tournament|full] [num_shards=4] [models_or_winner]" >&2
        exit 1
        ;;
esac
