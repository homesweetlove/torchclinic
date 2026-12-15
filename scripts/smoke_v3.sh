#!/usr/bin/env bash
# CPU-only code-path check of the v3 experiments (MD_QUICK=1, exploratory output only:
# results/exploratory, never used in final tables; seeds 900000+ lie outside every final split).
# Safe while other jobs use the GPU.
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES="" MD_EXPLORATORY=1 MD_QUICK=1 OMP_NUM_THREADS="${MD_CPU_THREADS:-4}"
rc=0
for step in \
  "experiments.bottleneck.exp003_bottleneck --config exp015_typing_regime.yaml --split typing" \
  "experiments.bottleneck.exp016_real_models --config exp016_real_models.yaml" \
  "experiments.algorithms.exp017_rec_discrimination --config exp017_rec_discrimination.yaml"; do
  # shellcheck disable=SC2086
  md_cmd nice -n 15 python -u -m $step 2>&1 | tee -a logs/v3_smoke_cpu.log | grep -E "EXPERIMENT|SUCCESS|FAILED|Error|ERROR" || true
  [ "${PIPESTATUS[0]}" = "0" ] || rc=1
done
md_cmd env MD_ANALYSIS_SOURCE=exploratory python -m experiments.analysis.make_results_v3 2>&1 | tee -a logs/v3_smoke_cpu.log | tail -30
exit $rc
