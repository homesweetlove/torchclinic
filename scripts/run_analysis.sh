#!/usr/bin/env bash
# Rebuild processed results, tables and figures from raw data (CPU only).
source "$(dirname "$0")/common.sh"
md_cmd env CUDA_VISIBLE_DEVICES="" nice -n 10 python -u -m experiments.analysis.make_results 2>&1 | tee -a logs/analysis.log
