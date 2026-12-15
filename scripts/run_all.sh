#!/usr/bin/env bash
# Full pipeline. Completed steps are skipped; failed ones can be rerun individually.
source "$(dirname "$0")/common.sh"
echo "[$(ts)] run_all.sh  host=$(hostname)  cwd=$(pwd)  approved=${MD_USER_APPROVED:-0}"
fails=0
for s in run_smoke run_baseline run_benchmark run_validation run_ablation run_analysis; do
  md_cmd bash "scripts/$s.sh" || { echo "[$(ts)] [FAIL] $s (see logs/)"; fails=$((fails+1)); }
done
bash scripts/status.sh
echo "[$(ts)] run_all finished with $fails failing step(s). Results: results/  Logs: logs/"
