#!/usr/bin/env bash
# Work that is safe while another researcher uses the GPU: no CUDA context, low priority.
source "$(dirname "$0")/common.sh"
export MD_CPU_THREADS="${MD_CPU_THREADS:-2}"
md_cmd env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 19 python -m pytest -q -p no:cacheprovider tests 2>&1 | tee -a logs/tests_cpu.log
md_run EXP-010 cpu EXP-010-cpu experiments.reproducibility.exp010_reproducibility --device cpu
