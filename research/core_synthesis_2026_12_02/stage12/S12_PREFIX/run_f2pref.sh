#!/usr/bin/env bash
# lab, follow-up to run.sh: nohup setsid bash run_f2pref.sh >run_f2pref.log 2>&1 </dev/null &
# GPU starts once run.sh's calib_fix.py has exited (its CPU metrics may still be running);
# the F2-PREF metrics merge waits for run.sh to exit with the PX-A1 gate passed.
set -eu
source "$(dirname "$0")/env.sh"
exec 8>run_f2pref.lock
flock -n 8
echo $$ >run_f2pref.pid
trap 'echo "exit=$? $(date -Is)" >exit_f2pref.status' EXIT
CUDA_VISIBLE_DEVICES= "$py" test_prefix.py
echo "waiting for prefix.py CALIB_GPU_RELEASED $(date -Is)"
until grep -q '^CALIB_GPU_RELEASED' run.log; do
    kill -0 "$(cat run.pid)" 2>/dev/null || { echo "run.sh ended without CALIB_GPU_RELEASED"; exit 4; }
    sleep 120
done
while pgrep -f "venv/bin/python (prefix|calib_fix)\.py$" >/dev/null ||
      ! awk '/MemAvailable:/{exit ($2 < 6291456)}' /proc/meminfo ||
      test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; do
    sleep 60
done
echo "GPU start $(date -Is)"
"$py" prefix_f2pref.py
echo "waiting for run.sh $(date -Is)"
tail --pid="$(cat run.pid)" -f /dev/null
grep -q '^exit=0 ' exit.status
echo "CPU metrics F2-PREF $(date -Is)"
"$py" metrics.py add F2-PREF 10
"$py" metrics.py check
sha256sum arms.json controls.json check.json priors.json priors_pref.json >outputs.sha256
echo "DONE $(date -Is)"
