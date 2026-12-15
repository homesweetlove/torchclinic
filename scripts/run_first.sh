#!/usr/bin/env bash
# First GPU batch (approved 2026-12-08): smoke test, then baseline, to measure real durations.
source "$(dirname "$0")/common.sh"
bash scripts/run_smoke.sh || { echo "[$(ts)] [STOP] smoke failed; baseline not started"; exit 1; }
bash scripts/run_baseline.sh
bash scripts/status.sh
