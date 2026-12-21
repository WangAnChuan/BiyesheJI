#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/tm_v4_sci_20261221
/root/miniconda3/bin/python -u run_tm_v4_sci_suite.py --stage all --epochs 35
/root/miniconda3/bin/python -u summarize_tm_v4.py
