#!/usr/bin/env bash
# v2 confirmatory round (pre-registered: docs/preregistration_v2.md).
#   EXP-011  bottleneck detection on a fresh confirm split, relative ground truth   (GPU, ~2 h)
#   EXP-012  recommendation validation, 20 new seeds + ResNet-50 / Transformer-base (GPU, ~1-1.5 h)
#   EXP-013  baseline analysis on 25-90 M parameter models                          (GPU, ~20 min)
#   EXP-014  profiling overhead on 25-90 M parameter models                         (GPU, ~20 min)
#   then the CUDA unit tests that were skipped after the last code change, and the tables.
#
# Start (inside screen "pm"):   MD_USER_APPROVED=1 MD_WAIT_PIDS="<pid ...>" bash scripts/start_screen.sh scripts/run_v2.sh
#   MD_WAIT_PIDS : optional PIDs of jobs that must finish first (e.g. your own running chain).
#                  They are only waited for, never signalled.  In addition every GPU step waits
#                  for 300 s without any other GPU compute process (no timeout, never forced).
source "$(dirname "$0")/common.sh"
echo "[$(ts)] run_v2.sh  approved=${MD_USER_APPROVED:-0}  wait_pids=${MD_WAIT_PIDS:-none}"
if [ "${MD_USER_APPROVED:-0}" != "1" ]; then
  echo "[$(ts)] [BLOCKED] v2 GPU experiments need the user's approval (MD_USER_APPROVED=1). Nothing was run."
  exit 3
fi

for pid in ${MD_WAIT_PIDS:-}; do
  case "$pid" in ''|*[!0-9]*) echo "[$(ts)] [ERROR] MD_WAIT_PIDS must contain numeric PIDs: '$pid'"; exit 2;; esac
  if kill -0 "$pid" 2>/dev/null; then
    echo "[$(ts)] [WAIT] PID $pid ($(ps -o user=,etime= -p "$pid" | xargs)) is running; v2 starts after it exits (checked every 300 s)"
    while kill -0 "$pid" 2>/dev/null; do sleep 300; done
    echo "[$(ts)] PID $pid finished"
  else
    echo "[$(ts)] PID $pid is not running"
  fi
done

rc=0
# CUDA unit tests (skipped on the CPU-only checks after the final code changes)
md_cmd python -c "from experiments.common.runner import GPUGuard; GPUGuard.wait_free(log=lambda m: print(m, flush=True))"
md_cmd python -m pytest -q tests 2>&1 | tee -a logs/v2_pytest_cuda.log
[ "${PIPESTATUS[0]}" = "0" ] || { echo "[$(ts)] [FAIL] unit tests on CUDA (see logs/v2_pytest_cuda.log)"; rc=1; }

md_run EXP-011 gpu EXP-011-confirm experiments.bottleneck.exp003_bottleneck --config exp011_bottleneck_confirm.yaml --split confirm || rc=1
md_run EXP-012 gpu EXP-012 experiments.algorithms.exp009_recommendations --config exp012_recommendations_v2.yaml || rc=1
md_run EXP-013 gpu EXP-013 experiments.baseline.exp001_baseline --config exp013_baseline_large.yaml || rc=1
md_run EXP-014 gpu EXP-014 experiments.profiling.exp008_overhead --config exp014_overhead_large.yaml || rc=1

md_cmd python -m experiments.analysis.make_results_v2 2>&1 | tee -a logs/v2_analysis.log || rc=1
bash "$(dirname "$0")/status.sh"
echo "[$(ts)] run_v2 finished, exit=$rc. Tables: results/tables/exp01[1-4]_*  Raw: results/raw/EXP-01[1-4]/"
exit $rc
