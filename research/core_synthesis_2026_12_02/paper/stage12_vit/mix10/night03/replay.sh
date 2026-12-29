#!/usr/bin/env bash
# Public data only. Pass the directory containing both ZIPs and SHA256 files.
set -euo pipefail
umask 077
src=$(realpath "$1")
dest=$(realpath -m "$2")
cd "$(dirname "$0")"
mkdir "$dest"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -IB public.py "$src" "$dest"
# Only the single reviewed, SHA-pinned, standard-library oracle is loaded.
python3 -IB - "$src" "$dest" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile
with ZipFile(Path(sys.argv[1])/"night03_v1.zip") as z:
    (Path(sys.argv[2])/"oracle.py").write_bytes(z.read("oracle.py"))
PY
python3 -IB check_oracle.py "$dest/oracle.py"
python3 -B synthetic.py "$dest/batch" --jobs 2
cmp results/seal.json "$dest/batch/seal.json"
python3 -B measure.py "$dest/batch" "$dest"
python3 -B post.py "$dest/batch" "$dest"
for f in results/*.csv; do cmp "$f" "$dest/$(basename "$f")"; done
echo 'All aggregate tables reproduced.'
