#!/usr/bin/env bash
# Stop ONLY TorchClinic processes started from this project.
# A process is stopped only if ALL hold: owned by the current user, cwd inside this
# project, and its command line is a TorchClinic pipeline script (scripts/run_*.sh)
# or an experiment module (python -m experiments.*).  Pipeline shells are stopped
# first so that no further step starts.  Other users' / researchers' processes are
# never touched.
source "$(dirname "$0")/common.sh" >/dev/null
me=$(whoami)
n=0
verified() {  # pid -> 0 if it is one of ours
  local pid=$1 cmd cwd owner
  cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
  cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null || true)
  owner=$(stat -c %U "/proc/$pid" 2>/dev/null || true)
  [[ "$owner" == "$me" && "$cwd" == "$MD_ROOT"* ]] || return 1
  [[ "$cmd" == "bash scripts/run_"*".sh"* || "$cmd" == *" -m experiments."* ]] || return 1
  return 0
}
# 1) pipeline shells
for pid in $(pgrep -u "$me" -f "bash scripts/run_" || true); do
  if verified "$pid"; then
    echo "stopping pipeline shell $pid: $(tr '\0' ' ' < /proc/$pid/cmdline)"; kill -TERM "$pid" 2>/dev/null && n=$((n+1))
  fi
done
# 2) experiment processes (including ones still waiting for the GPU)
for pid in $(pgrep -u "$me" -f " -m experiments\." || true); do
  if verified "$pid"; then
    echo "stopping experiment $pid: $(tr '\0' ' ' < /proc/$pid/cmdline)"; kill -INT "$pid" 2>/dev/null && n=$((n+1))
  fi
done
sleep 5
for pid in $(pgrep -u "$me" -f " -m experiments\." || true); do
  if verified "$pid"; then echo "still running after SIGINT, sending SIGTERM to $pid"; kill -TERM "$pid" 2>/dev/null; fi
done
echo "signalled $n process(es); screen session 'pm' is left running."
