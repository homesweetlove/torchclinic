#!/usr/bin/env bash
# Shared helpers for TorchClinic experiment scripts.
set -o pipefail
MD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$MD_ROOT/src/torchclinic/__init__.py" ] || { echo "[ERROR] unexpected project root: $MD_ROOT" >&2; exit 2; }
cd "$MD_ROOT" || exit 2
[ -x .venv/bin/python ] || { echo "[ERROR] .venv missing: run bash scripts/setup.sh" >&2; exit 2; }
export PYTHONUNBUFFERED=1
export PATH="$MD_ROOT/.venv/bin:$PATH"
mkdir -p logs/commands results/state logs/.locks logs/.pids
CMDLOG="logs/commands/commands.log"

ts() { date '+%Y-%m-%d %H:%M:%S%z'; }

# md_cmd <cmd...> : print and record the exact command (no secrets are ever passed on command lines)
md_cmd() {
  echo "[$(ts)] cwd=$(pwd) \$ $*" | tee -a "$CMDLOG"
  "$@"
}

state_of() { python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('state',''))" "results/state/$1.json" 2>/dev/null || echo none; }

gpu_others() {
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -v "^$" || true
}

# md_run <EXP-ID> <gpu|cpu> <log-name> <python module> [args...]
md_run() {
  local exp="$1" kind="$2" logname="$3"; shift 3
  local st; st=$(state_of "$logname")
  if [ "${MD_FORCE:-0}" != "1" ] && [ "$st" = "success" ]; then
    echo "[$(ts)] [SKIP] $logname already completed (results/state/$logname.json). MD_FORCE=1 to rerun."
    return 0
  fi
  if [ "$kind" = "gpu" ] && [ "${MD_USER_APPROVED:-0}" != "1" ]; then
    echo "[$(ts)] [BLOCKED] $logname needs the GPU: final GPU experiments start only with user approval (MD_USER_APPROVED=1)."
    return 3
  fi
  exec 9>"logs/.locks/$logname.lock"
  if ! flock -n 9; then echo "[$(ts)] [SKIP] $logname is already running (lock held)"; return 4; fi
  echo "================================================================================================"
  echo "[$(ts)] START $exp ($logname, $kind)"
  if [ "$kind" = "gpu" ]; then
    local o; o=$(gpu_others)
    [ -n "$o" ] && echo "[$(ts)] [WAIT] other GPU jobs present -> the experiment will wait (never forced):" && echo "$o"
  fi
  local rc
  if [ "$kind" = "cpu" ]; then
    md_cmd env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="${MD_CPU_THREADS:-4}" nice -n 15 python -u -m "$@" 2>&1 | tee -a "logs/$logname.log"
  else
    md_cmd python -u -m "$@" 2>&1 | tee -a "logs/$logname.log"
  fi
  rc=${PIPESTATUS[0]}
  # the python Run writes results/state/<EXP>.json; mirror it under the per-step log name
  [ -f "results/state/$exp.json" ] && cp "results/state/$exp.json" "results/state/$logname.json"
  echo "[$(ts)] END $logname exit_code=$rc state=$(state_of "$logname")"
  flock -u 9
  return $rc
}
