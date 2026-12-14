#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" >/dev/null
echo "== screen sessions =="; screen -ls 2>/dev/null | sed -n '1,10p'
echo "== GPU =="; nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu --format=csv,noheader 2>/dev/null
o=$(gpu_others); [ -n "$o" ] && echo "GPU compute processes:" && echo "$o" || echo "no GPU compute processes"
echo "== experiment state (results/state) =="
for f in results/state/*.json; do [ -f "$f" ] && python3 - "$f" <<'PY'
import json,sys; d=json.load(open(sys.argv[1]))
print(f"{sys.argv[1].split('/')[-1][:-5]:22s} {d.get('state',''):10s} {d.get('time','')}  {d.get('dir','')}")
PY
done
echo "== running TorchClinic processes =="
for p in logs/.pids/*.pid; do [ -f "$p" ] && { pid=$(cat "$p"); ps -o pid=,etime=,args= -p "$pid" 2>/dev/null | cut -c1-150; }; done
