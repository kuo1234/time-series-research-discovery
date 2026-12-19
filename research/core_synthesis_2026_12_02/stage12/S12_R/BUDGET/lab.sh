#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/explore_2612/S12_BUDGET"
echo "$$" > budget.pid
trap 'echo "$?" > budget.status' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
r="$HOME/explore_2612/S12_R01"
py="$HOME/explore_2612/S7_SRC_RERUN/venv/bin/python"
echo WAIT_R01 > budget.status
date -u
until test -s "$r/owner_v2/SHA256SUMS" && grep -qx 0 "$r/parity.status" &&
      grep -qx 0 "$r/base.status"; do
    sleep 30
done
echo VERIFY > budget.status
(cd "$r/owner_v2" && sha256sum --quiet -c SHA256SUMS && sha256sum SHA256SUMS)
date -u
echo RUN > budget.status
"$py" -u S12_R/BUDGET/test_budget.py
"$py" -u S12_R/BUDGET/replay.py pack --r01 "$r/owner_v2"
"$py" -u S12_R/BUDGET/tables.py
"$py" -u S12_R/BUDGET/tables.py --check
sha256sum S12_R/BUDGET/{*.py,*.csv,*.md} > output.sha256
date -u
