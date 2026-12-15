#!/usr/bin/env bash
# Resume: rerun the pipeline; completed steps are skipped, failed/contended/aborted steps rerun.
source "$(dirname "$0")/common.sh"
md_cmd bash scripts/run_all.sh
