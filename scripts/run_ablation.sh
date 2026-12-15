#!/usr/bin/env bash
# Algorithm comparison (EXP-006) and ablation (EXP-007): offline analyses of final raw data, CPU only.
source "$(dirname "$0")/common.sh"
rc=0
md_run EXP-006 cpu EXP-006 experiments.algorithms.exp006_algorithms || rc=1
md_run EXP-007 cpu EXP-007 experiments.ablation.exp007_ablation || rc=1
exit $rc
