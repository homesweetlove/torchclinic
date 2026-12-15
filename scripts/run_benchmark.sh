#!/usr/bin/env bash
# Final GPU benchmarks (sequential). Validation splits only; dev splits are exploratory.
source "$(dirname "$0")/common.sh"
rc=0
md_run EXP-002 gpu EXP-002 experiments.profiling.exp002_tools || rc=1
md_run EXP-003 gpu EXP-003-validation experiments.bottleneck.exp003_bottleneck --split validation || rc=1
md_run EXP-004 gpu EXP-004-validation experiments.activation.exp004_activation --split validation || rc=1
md_run EXP-005 gpu EXP-005 experiments.gradient.exp005_gradient || rc=1
md_run EXP-008 gpu EXP-008 experiments.profiling.exp008_overhead || rc=1
exit $rc
