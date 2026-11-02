#!/usr/bin/env bash
# E-EXPAND one-shot run on ssh:kuo (E_EXPAND_PROTOCOL.md). Refuses to run twice (claim file).
# Usage: RUN=$HOME/vlm4ts_phase_r EXS=<staged scripts dir> bash run_e_expand.sh
set -euo pipefail
RUN=${RUN:?}; EXS=${EXS:?}; E=$RUN/e_expand; OUT=$E/out; CO=$E/VLM4TS; LOG=$E/logs
UP=0be0fc57112debc488b646202884547465d4a0fa
test ! -e "$RUN/e_expand.claim" || { echo "EX_ALREADY_RUN"; exit 2; }
date -u +%FT%TZ > "$RUN/e_expand.claim"
unset EX_LIMIT EX_GROUPS
export EX_TSFM_CAP_S=21600
mkdir -p "$OUT" "$LOG"; START=$(date +%s)
source "$RUN/venv/bin/activate"
python "$EXS/ex_prepare.py" "$RUN" "$EXS/TSB-AD-U-Eva.csv" > "$LOG/prepare.log" 2>&1 || { tail -5 "$LOG/prepare.log"; exit 3; }
git clone -q https://github.com/ZLHe0/VLM4TS.git "$CO"; git -C "$CO" checkout -q "$UP"
python "$RUN/phase_r_scripts/patch_upstream.py" "$CO" "$E/arm" > "$LOG/patch.log"
mkdir -p "$CO/data"; cp -r "$E/data/raw" "$CO/data/raw"
DS=$(python -c "import pandas as pd;print(' '.join(pd.read_csv('$E/data/raw/datasets_multivariate.csv',header=None)[0].str.strip()))")
for D in $DS; do
  (cd "$CO/src/preprocessing" && python preprocess.py --dataset_name "$D") > "$LOG/preprocess_$D.log" 2>&1
done
python - "$CO" <<'PY'
import sys, pathlib, numpy as np, json
co = pathlib.Path(sys.argv[1]); n = sum(np.load(p, mmap_mode="r").shape[0] for p in (co / "results").glob("*/*/*_line_img.npy"))
print(json.dumps({"windows": int(n), "cap": 170000})); sys.exit(0 if n <= 170000 else 4)
PY
for SET in PARITY P X; do
  python "$EXS/ex_score.py" "$RUN" "$CO" "$OUT" "$SET" > "$LOG/score_$SET.log" 2>&1 || { echo "EX_TECH_FAIL score $SET"; tail -3 "$LOG/score_$SET.log"; exit 7; }
done
for G in P X; do
  python "$EXS/ex_baselines.py" "$RUN" "$OUT" "$G" > "$LOG/baselines_$G.log" 2>&1
done
source "$RUN/venv_chronos/bin/activate"
for G in P X; do python "$EXS/ex_tsfm.py" "$RUN" "$OUT" "$G" CHRONOS > "$LOG/chronos_$G.log" 2>&1 || echo "CHRONOS_FAILED $G"; done
source "$RUN/venv_timesfm/bin/activate"
for G in P X; do python "$EXS/ex_tsfm.py" "$RUN" "$OUT" "$G" TIMESFM > "$LOG/timesfm_$G.log" 2>&1 || echo "TIMESFM_FAILED $G"; done
source "$RUN/venv/bin/activate"
python "$EXS/ex_metrics.py" "$RUN" "$OUT" > "$LOG/metrics.log" 2>&1
END=$(date +%s); echo "{\"wall_s\": $((END-START))}" > "$OUT/wall.json"
tail -20 "$LOG/metrics.log"
