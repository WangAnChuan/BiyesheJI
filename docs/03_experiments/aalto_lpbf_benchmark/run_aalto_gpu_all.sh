#!/usr/bin/env bash
set -e
cd /root/autodl-tmp/aalto_lpbf_benchmark
echo "=== [1/3] GPU Smoke Test (9 models x 1 fold x 2 epochs) ==="
/root/miniconda3/bin/python -u run_aalto_deep_suite.py --smoke
echo "=== [2/3] Full Aalto Deep Suite (9 models x 18 folds x 25 epochs = 162 runs) ==="
/root/miniconda3/bin/python -u run_aalto_deep_suite.py --epochs 25 --batch-size 32
echo "=== [3/3] Generate Final Summary ==="
/root/miniconda3/bin/python -u summarize_aalto.py
echo "=== ALL AALTO GPU EXPERIMENTS COMPLETE ==="
