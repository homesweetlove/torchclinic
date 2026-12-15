#!/usr/bin/env bash
# v3 confirmatory round (pre-registered: docs/preregistration_v3.md).
#   EXP-015  bottleneck typing vs the roofline regime, 150 synthetic scenarios        (GPU, ~2.5-3.5 h)
#   EXP-016  real architectures with injected anti-patterns, 8 models x 25 scenarios (GPU, ~2-3 h)
#   EXP-017  discrimination of rule-based recommendations, 3 x 40 cells               (GPU, ~0.5-1 h)
#   then the CUDA unit tests and the tables (make_results_v3).
#
# Start (inside screen "pm"):   MD_USER_APPROVED=1 MD_WAIT_PIDS="<pid ...>" bash scripts/start_screen.sh scripts/run_v3.sh
#   MD_WAIT_PIDS : optional PIDs of jobs that must finish first.  They are only waited for, never signalled.
#                  In addition every GPU step waits until no other GPU compute process is present (never forced).
source "$(dirname "$0")/common.sh"
echo "[$(ts)] run_v3.sh  approved=${MD_USER_APPROVED:-0}  wait_pids=${MD_WAIT_PIDS:-none}"
if [ "${MD_USER_APPROVED:-0}" != "1" ]; then
  echo "[$(ts)] [BLOCKED] v3 GPU experiments need the user's approval (MD_USER_APPROVED=1). Nothing was run."
  exit 3
fi

for pid in ${MD_WAIT_PIDS:-}; do
  case "$pid" in ''|*[!0-9]*) echo "[$(ts)] [ERROR] MD_WAIT_PIDS must contain numeric PIDs: '$pid'"; exit 2;; esac
  if kill -0 "$pid" 2>/dev/null; then
    echo "[$(ts)] [WAIT] PID $pid ($(ps -o user=,etime= -p "$pid" | xargs)) is running; v3 starts after it exits (checked every 300 s)"
    while kill -0 "$pid" 2>/dev/null; do sleep 300; done
    echo "[$(ts)] PID $pid finished"
  else
    echo "[$(ts)] PID $pid is not running"
  fi
done

rc=0
md_cmd python -c "from experiments.common.runner import GPUGuard; GPUGuard.wait_free(log=lambda m: print(m, flush=True))"
md_cmd python -m pytest -q tests 2>&1 | tee -a logs/v3_pytest_cuda.log
[ "${PIPESTATUS[0]}" = "0" ] || { echo "[$(ts)] [FAIL] unit tests on CUDA (see logs/v3_pytest_cuda.log)"; rc=1; }

md_run EXP-015 gpu EXP-015 experiments.bottleneck.exp003_bottleneck --config exp015_typing_regime.yaml --split typing || rc=1
md_run EXP-016 gpu EXP-016 experiments.bottleneck.exp016_real_models --config exp016_real_models.yaml || rc=1
md_run EXP-017 gpu EXP-017 experiments.algorithms.exp017_rec_discrimination --config exp017_rec_discrimination.yaml || rc=1

md_cmd python -m experiments.analysis.make_results_v3 2>&1 | tee -a logs/v3_analysis.log || rc=1
bash "$(dirname "$0")/status.sh"
echo "[$(ts)] run_v3 finished, exit=$rc. Tables: results/tables/exp01[5-7]_*  Raw: results/raw/EXP-01[5-7]/"
exit $rc
