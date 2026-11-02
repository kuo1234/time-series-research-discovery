#!/usr/bin/env bash
# MM-1 ad-hoc run on ssh:kuo (owner-approved 2026-10-31: Step 0 + synthetic memory-matching test; no labels of real data read).
set -euo pipefail
RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); E=$WD/mm1e; OUT=$WD/out; mkdir -p "$E/VLM4TS/data" "$OUT"
source "$RUN/venv/bin/activate"
tar xzf mm1_bundle.tgz; sha256sum mm_common.py mm_gen.py mm_score.py mm1_predictions.md > "$OUT/SHA256SUMS"
python mm_gen.py "$E" > "$OUT/gen.log"
cp -r "$RUN/VLM4TS/src" "$E/VLM4TS/src"; cp -r "$E/data/raw" "$E/VLM4TS/data/raw"
DS=$(python -c "import pandas as pd;print(' '.join(pd.read_csv('$E/data/raw/datasets_multivariate.csv',header=None)[0].str.strip()))")
pids=()
for D in $DS; do (cd "$E/VLM4TS/src/preprocessing" && python preprocess.py --dataset_name "$D") > "$OUT/pre_$D.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done
python - "$E" <<'PY'
import sys, pathlib, numpy as np
n = sum(np.load(p, mmap_mode="r").shape[0] for p in pathlib.Path(sys.argv[1], "VLM4TS", "results").glob("*/*/*_line_img.npy"))
print("windows", n); sys.exit(0 if n == 8750 else 4)
PY
python mm_score.py "$RUN" "$E" "$OUT" > "$OUT/score.log" 2>&1 || { tail -20 "$OUT/score.log"; exit 7; }
cp "$E/data/raw/anomalies.csv" "$E/mm1_design.json" "$OUT/"; tar czf mm1_out.tgz -C "$WD" out; ls -lh mm1_out.tgz
rm -rf "$E/VLM4TS/results"
