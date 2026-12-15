#!/usr/bin/env bash
# CPU-only code-path check of the v2 experiments (MD_QUICK=1, exploratory output only:
# results/exploratory, never used in final tables). Safe while other jobs use the GPU.
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES="" MD_EXPLORATORY=1 MD_QUICK=1 OMP_NUM_THREADS="${MD_CPU_THREADS:-4}"
rc=0
for step in \
  "experiments.bottleneck.exp003_bottleneck --config exp011_bottleneck_confirm.yaml --split confirm" \
  "experiments.algorithms.exp009_recommendations --config exp012_recommendations_v2.yaml" \
  "experiments.baseline.exp001_baseline --config exp013_baseline_large.yaml" \
  "experiments.profiling.exp008_overhead --config exp014_overhead_large.yaml"; do
  # shellcheck disable=SC2086
  md_cmd nice -n 15 python -u -m $step 2>&1 | tee -a logs/v2_smoke_cpu.log | grep -E "EXPERIMENT|SUCCESS|FAILED|Error|ERROR" || true
  [ "${PIPESTATUS[0]}" = "0" ] || rc=1
done
md_cmd env MD_ANALYSIS_SOURCE=exploratory python -m experiments.analysis.make_results_v2 2>&1 | tee -a logs/v2_smoke_cpu.log | tail -30
exit $rc
