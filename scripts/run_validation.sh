#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
rc=0
md_run EXP-009 gpu EXP-009 experiments.algorithms.exp009_recommendations || rc=1
md_run EXP-010 cpu EXP-010-cpu experiments.reproducibility.exp010_reproducibility --device cpu || rc=1
md_run EXP-010 gpu EXP-010-cuda experiments.reproducibility.exp010_reproducibility --device cuda || rc=1
exit $rc
