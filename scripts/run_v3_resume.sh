#!/usr/bin/env bash
# v3 amendment A1-v3 (docs/preregistration_v3.md): resume EXP-016, which stopped after 150 of 200
# scenarios (run EXP-016_20261215-151435_311a4a) on an experiment-code bug in the 7th model.
# Only the two models that never ran are run, with their original seeds; the analysis merges the
# 150 stored scenarios of the stopped run with this run.
#
# Start (inside screen "pm"):   MD_USER_APPROVED=1 bash scripts/start_screen.sh scripts/run_v3_resume.sh
source "$(dirname "$0")/common.sh"
STOPPED=EXP-016_20261215-151435_311a4a
echo "[$(ts)] run_v3_resume.sh  approved=${MD_USER_APPROVED:-0}  resume_of=$STOPPED"
if [ "${MD_USER_APPROVED:-0}" != "1" ]; then
  echo "[$(ts)] [BLOCKED] GPU experiments need the user's approval (MD_USER_APPROVED=1). Nothing was run."
  exit 3
fi
if [ ! -d "results/raw/EXP-016/$STOPPED/scenarios" ]; then
  echo "[$(ts)] [ERROR] stopped run results/raw/EXP-016/$STOPPED not found"
  exit 2
fi

rc=0
md_cmd python -c "from experiments.common.runner import GPUGuard; GPUGuard.wait_free(log=lambda m: print(m, flush=True))"
md_run EXP-016 gpu EXP-016 experiments.bottleneck.exp016_real_models --config exp016_real_models.yaml \
  --only transformer_base,unet_w64 --resume-of "$STOPPED" || rc=1
md_cmd python -m experiments.analysis.make_results_v3 2>&1 | tee -a logs/v3_resume_analysis.log || rc=1
bash "$(dirname "$0")/status.sh"
echo "[$(ts)] run_v3_resume finished, exit=$rc. Tables: results/tables/exp016_*"
exit $rc
