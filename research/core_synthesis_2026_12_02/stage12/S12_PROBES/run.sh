#!/bin/bash
source "$(dirname "$0")/env.sh"
exec 9>run.lock
flock -n 9
trap 'echo "exit=$? $(date -Is)" >exit.status' EXIT
echo "waiting for PERIOD GPU exit and completed CPU scores"
until grep -q '^CPU metrics ' "$p/run.log" &&
      grep -q '^CPU_DONE' cpu.log &&
      awk '/MemAvailable:/{exit ($2 < 22020096)}' /proc/meminfo &&
      gpu=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) &&
      test -z "$gpu"; do
    sleep 90
done
sha256sum --quiet -c decisions.sha256 cpu.sha256
echo "GPU start $(date -Is)"
"$py" views.py
sha256sum points/*.npz gpu/*.npz >scores.sha256
echo "metrics $(date -Is)"
"$py" metrics.py
"$py" results.py matrix
"$py" make_report.py
sha256sum P{1,2,3,4}.csv P{1,23,4}.json REPORT.md >outputs.sha256
