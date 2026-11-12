#!/usr/bin/env bash
# TELCO P0b on kuo: label-free audit + upstream render (no labels on host).
set -euo pipefail
RUN=$HOME/vlm4ts_phase_r; T=$RUN/telco_20261106; E=$T/E; WD=$(pwd); export MPLBACKEND=Agg
source "$RUN/venv/bin/activate"
test ! -e "$T/p0b/telco_p0b.json" || { echo P0B_EXISTS; exit 3; }
ls TELCO_labels* 2>/dev/null && { echo LABELS_PRESENT_ABORT; exit 4; } || true
mkdir -p $T/inputs && cp TELCO_data_*.csv $T/inputs/
python telco_p0b.py "$RUN" "$T/p0b" "$T/inputs"
mkdir -p "$E/VLM4TS/data"; cp -r "$RUN/VLM4TS/src" "$E/VLM4TS/src"; cp -r "$T/p0b/render/data/raw" "$E/VLM4TS/data/raw"
test ! -e "$E/VLM4TS/data/raw/anomalies.csv"
(cd "$E/VLM4TS/src/preprocessing" && python preprocess.py --dataset_name TELCO) > render_TELCO.log 2>&1
find "$E/VLM4TS/results" -name "*_line_img.npy" | wc -l
python - <<PY
import numpy as np,glob
for p in sorted(glob.glob("$E/VLM4TS/results/TELCO/*/*_line_img.npy")): a=np.load(p,mmap_mode='r'); print(p.split('/')[-1],a.shape)
PY
cp $T/p0b/telco_p0b.json "$WD/"
