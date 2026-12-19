#!/usr/bin/env bash
# lab: nohup setsid bash run.sh >run.log 2>&1 </dev/null &
set -eu
source "$(dirname "$0")/env.sh"
exec 9>run.lock
flock -n 9
echo $$ >run.pid
trap 'echo "exit=$? $(date -Is)" >exit.status' EXIT
CUDA_VISIBLE_DEVICES= "$py" test_prefix.py
echo "waiting for S12-PROBES GPU exit $(date -Is)"
while pgrep -f "S12_PROBES/.*views.py" >/dev/null ||
      test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ||
      ! awk '/MemAvailable:/{exit ($2 < 6291456)}' /proc/meminfo; do
    sleep 60
done
echo "GPU start $(date -Is)"
"$py" prefix.py
"$py" calib_fix.py
echo "CALIB_GPU_RELEASED $(date -Is)"
echo "CPU metrics $(date -Is)"
"$py" metrics.py score 10
echo "check $(date -Is)"
"$py" metrics.py check
sha256sum arms.json check.json priors.json >outputs.sha256
echo "DONE $(date -Is)"
