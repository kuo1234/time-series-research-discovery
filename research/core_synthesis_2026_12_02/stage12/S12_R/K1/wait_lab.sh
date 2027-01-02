#!/usr/bin/env bash
# Start from ~/explore_2612/S12_K1 using nohup setsid bash wait_lab.sh.
set -euo pipefail
root="$HOME/explore_2612/S12_K1"
r01="$HOME/explore_2612/S12_R01"
v2="$r01/owner_v2"
py="$HOME/explore_2612/S7_SRC_RERUN/venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$root"
exec 9>wait.lock
flock -n 9 || exit 2
echo "$$" > wait.pid
trap 'rc=$?; echo "$rc" > "$root/wait.status"; date -u' EXIT
date -u
echo WAITING > wait.status
until test -s "$v2/SHA256SUMS" && grep -qx 0 "$r01/parity.status" 2>/dev/null &&
      grep -qx 0 "$r01/base.status" 2>/dev/null; do
    sleep 30
done
echo VERIFYING > wait.status
date -u
(
    cd "$v2"
    sha256sum -c --quiet SHA256SUMS
    sha256sum SHA256SUMS
)
grep -qx 0 "$r01/parity.status"
grep -qx 0 "$r01/base.status"
sha256sum -c --quiet inputs.sha256
echo RUNNING > wait.status
mkdir "$root/combined"
cp stage12/S12_R/K1/{series,events,folds}.csv combined/
cd combined
src="$root/stage12/S12_R/K1"
"$py" -B "$src/diagnose.py" "$root/v1" --reuse-e0 --e1 "$v2"
"$py" -B "$src/tables.py"
"$py" -B "$src/tables.py" --check
sha256sum events.csv series.csv folds.csv tables.md > SHA256SUMS
head -n 28 tables.md
