#!/usr/bin/env bash
# Start (or reuse) GNU Screen session "pm" and run a script inside a new window of it.
# Usage: bash scripts/start_screen.sh [script=scripts/run_all.sh]   (MD_USER_APPROVED=1 to allow GPU runs)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
SCRIPT="${1:-scripts/run_all.sh}"
command -v screen >/dev/null || { echo "[ERROR] GNU screen is not installed; not using sudo. Please install it."; exit 2; }
[ -f "$SCRIPT" ] || { echo "[ERROR] no such script $SCRIPT"; exit 2; }
if ! screen -ls | grep -qE "[0-9]+\.pm[[:space:]]"; then
  screen -dmS pm -t shell bash --login
  echo "created screen session pm"
else
  echo "screen session pm exists; adding a new window (existing windows are not touched)"
fi
WIN="md-$(date +%H%M%S)"
screen -S pm -X screen -t "$WIN" bash --login
sleep 0.5
WAITP="${MD_WAIT_PIDS:-}"
case "$WAITP" in *[!0-9\ ]*) echo "[ERROR] MD_WAIT_PIDS must be space-separated numeric PIDs"; exit 2;; esac
CMD="cd '$ROOT' && export PYTHONUNBUFFERED=1 MD_USER_APPROVED=${MD_USER_APPROVED:-0} MD_FORCE=${MD_FORCE:-0} MD_WAIT_PIDS='$WAITP' && set -o pipefail && bash $SCRIPT; rc=\$?; echo; echo \"[done] \$(date) exit=\$rc -- shell kept open\""
screen -S pm -p "$WIN" -X stuff "$CMD$(printf '\r')"
echo "started '$SCRIPT' in screen pm window '$WIN'. Attach with:  screen -x pm"
