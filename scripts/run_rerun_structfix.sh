#!/usr/bin/env bash
# Re-run after the unused_module fix (2026-12-09): EXP-001 and EXP-009 store
# recommendation lists; EXP-006/007 re-analyse EXP-009; then rebuild tables.
# Approved by the maintainer on 2026-12-09. Run with MD_FORCE=1.
source "$(dirname "$0")/common.sh"
rc=0
md_run EXP-001 gpu EXP-001 experiments.baseline.exp001_baseline || rc=1
md_run EXP-009 gpu EXP-009 experiments.algorithms.exp009_recommendations || rc=1
md_run EXP-006 cpu EXP-006 experiments.algorithms.exp006_algorithms || rc=1
md_run EXP-007 cpu EXP-007 experiments.ablation.exp007_ablation || rc=1
bash "$(dirname "$0")/run_analysis.sh" || rc=1
exit $rc
