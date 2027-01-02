#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
exec 9>run.lock
flock -n 9
trap 'echo "exit=$? $(date -Is)" >exit.status' EXIT
"$py" test_period.py
"$py" test_visual.py
sha256sum -c periods.csv.sha256 switches.json.sha256
echo "waiting for S7 controller"
src=../S7_SRC_RERUN
tail --pid="$(cat "$src/controller.pid")" -f /dev/null
grep -q '"step": "COMPLETE"' "$src/STATUS.json"
while ! awk '/MemAvailable:/{exit ($2 < 22020096)}' /proc/meminfo ||
      test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; do
    sleep 60
done
echo "GPU start $(date -Is)"
"$py" visual.py
echo "CPU metrics $(date -Is)"
"$py" evaluate.py FIX240 PERk PER1 FIX240-PREF PERk-PREF
"$py" report.py
sha256sum results.json series.csv REPORT.md >outputs.sha256
