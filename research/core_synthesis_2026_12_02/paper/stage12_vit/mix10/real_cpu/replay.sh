#!/usr/bin/env bash
# Two private directories, one containing the uploaded pair and one fresh destination.
set -euo pipefail
umask 077
if [[ $# -ne 2 ]]; then echo 'usage: bash replay.sh INPUT_DIR NEW_PRIVATE_DIR' >&2; exit 2; fi
src=$(realpath "$1")
work=$(realpath -m "$2")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 - "$src" "$work" <<'PY'
from pathlib import Path
from sys import argv
from zipfile import ZipFile
from pack_real import NAME, check, verify
src, work = map(Path, argv[1:])
check(not work.exists() and not any((d/".git").exists() for d in (work, *work.parents)), "fresh private path")
print("verified", len(verify(src)), "panels")
out = work/"inputs"
out.mkdir(parents=True)
with ZipFile(src/NAME) as z:
    for name in z.namelist():
        if name.startswith("inputs/"):
            (work/name).write_bytes(z.read(name))
PY
python3 real_cpu/predict.py "$work/inputs" "$work/blind" --jobs 3
python3 real_cpu/evaluate.py "$src" "$work/blind" "$work/summary"
python3 real_cpu/ceiling.py "$src" "$work/blind" "$work/summary"
python3 real_cpu/funnel.py "$src" "$work/blind" "$work/summary"
python3 real_cpu/subsets.py "$src" "$work/blind" "$work/summary"
python3 real_cpu/refine.py "$work/inputs" "$work/refined"
python3 real_cpu/evaluate.py "$src" "$work/refined" "$work/grid" --refined
python3 real_cpu/refine.py "$work/inputs" "$work/extended" --extension
python3 real_cpu/evaluate.py "$src" "$work/extended" "$work/extension" --extension
python3 real_cpu/audit.py "$src" "$work/extended" "$work/summary"
cp "$work/grid/grid.csv" "$work/extension/extension.csv" "$work/summary/"
for file in real_cpu/results/*.csv; do cmp "$file" "$work/summary/$(basename "$file")"; done
echo 'All published aggregate tables reproduced.'
