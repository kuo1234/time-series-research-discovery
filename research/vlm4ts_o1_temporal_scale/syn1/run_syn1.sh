#!/usr/bin/env bash
# SYN-1 one-shot run on ssh:kuo (SYN1_PROTOCOL.md). Real run refuses to run twice (claim file). SYN1_SMOKE=1 -> smoke dir.
set -euo pipefail
RUN=${RUN:?}; SS=${SS:?}; UP=0be0fc57112debc488b646202884547465d4a0fa
if [ "${SYN1_SMOKE:-0}" = 1 ]; then E=$RUN/syn1_smoke; rm -rf "$E"; else E=$RUN/syn1
  test ! -e "$RUN/syn1.claim" || { echo SYN1_ALREADY_RUN; exit 2; }; date -u +%FT%TZ > "$RUN/syn1.claim"; fi
OUT=$E/out; CO=$E/VLM4TS; LOG=$E/logs; mkdir -p "$OUT" "$LOG"; START=$(date +%s); source "$RUN/venv/bin/activate"
python "$SS/syn1_gen.py" "$E" > "$LOG/gen.log" 2>&1
git clone -q https://github.com/ZLHe0/VLM4TS.git "$CO"; git -C "$CO" checkout -q "$UP"
python "$RUN/phase_r_scripts/patch_upstream.py" "$CO" "$E/arm" > "$LOG/patch.log"
mkdir -p "$CO/data"; cp -r "$E/data/raw" "$CO/data/raw"
DS=$(python -c "import pandas as pd;print(' '.join(pd.read_csv('$E/data/raw/datasets_multivariate.csv',header=None)[0].str.strip()))")
for D in $DS; do (cd "$CO/src/preprocessing" && python preprocess.py --dataset_name "$D") > "$LOG/preprocess_$D.log" 2>&1; done
python - "$CO" <<'PY'
import sys, pathlib, numpy as np, json
co = pathlib.Path(sys.argv[1]); n = sum(np.load(p, mmap_mode="r").shape[0] for p in (co / "results").glob("*/*/*_line_img.npy"))
print(json.dumps({"windows": int(n)})); sys.exit(0 if n <= 150000 else 4)
PY
python "$SS/syn1_score.py" "$RUN" "$E" "$OUT" > "$LOG/score.log" 2>&1 || { echo SYN1_TECH_FAIL score; tail -3 "$LOG/score.log"; exit 7; }
python "$SS/syn1_subpca.py" "$E" "$OUT" > "$LOG/subpca.log" 2>&1 || { echo SYN1_TECH_FAIL subpca; tail -3 "$LOG/subpca.log"; exit 7; }
python "$SS/syn1_metrics.py" "$RUN" "$E" "$OUT" > "$LOG/metrics.log" 2>&1 || { echo SYN1_TECH_FAIL metrics; tail -5 "$LOG/metrics.log"; exit 7; }
END=$(date +%s); echo "{\"wall_s\": $((END-START))}" > "$OUT/wall.json"; tail -3 "$LOG/metrics.log"
