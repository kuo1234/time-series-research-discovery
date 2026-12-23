#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 5 ]]; then
    echo "Usage: bash replay.sh result.zip points.zip data_directory evaluation_utils.py new_output_directory" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
result=$(realpath "$1")
points=$(realpath "$2")
data=$(realpath "$3")
eu=$(realpath "$4")
out=$(realpath -m "$5")
mkdir "$out"
mkdir "$out/tables"
cd "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset PYTHONOPTIMIZE PYTHONPATH
py=${PYTHON_BIN:-python3}
"$py" "$here/audit.py" "$result" "$data" tables
"$py" "$here/transfer.py" "$result" all_filters.csv
for op in points fusion location; do
    "$py" "$here/$op.py" "$result" "$points" "$data" "$eu" tables
done
"$py" "$here/raster.py" "$data" tables/raster.csv
"$py" "$here/plot.py"
echo "Output $out"
