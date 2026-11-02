#!/usr/bin/env bash
# E-ENC one-shot run on ssh:kuo (E_ENC_PROTOCOL.md). Refuses to run twice (claim file).
# Usage: RUN=$HOME/vlm4ts_phase_r EES=<staged scripts dir> bash run_e_enc.sh
set -euo pipefail
RUN=${RUN:?}; EES=${EES:?}; E=$RUN/e_enc; OUT=$E/out; CO=$E/VLM4TS; LOG=$E/logs
UP=0be0fc57112debc488b646202884547465d4a0fa
test ! -e "$RUN/e_enc.claim" || { echo "EE_ALREADY_RUN"; exit 2; }
date -u +%FT%TZ > "$RUN/e_enc.claim"
unset EX_LIMIT EX_GROUPS; export EX_TSFM_CAP_S=21600 EX_CACHED_MEDIAN=1
mkdir -p "$OUT" "$LOG"; START=$(date +%s); source "$RUN/venv/bin/activate"
# gate 1: harness parity (CLIP tokens through the E-ENC pipeline == saved FIXED scores)
python "$EES/ee_arms.py" "$RUN" "$E/harness" DEV HARNESS > "$LOG/harness.log" 2>&1 || { echo "EE_TECH_FAIL harness"; tail -4 "$LOG/harness.log"; exit 7; }
# dev arms (P, X: renders from E-EXPAND)
for G in P X; do python "$EES/ee_arms.py" "$RUN" "$OUT" "$G" > "$LOG/arms_$G.log" 2>&1 || { echo "EE_TECH_FAIL arms $G"; exit 7; }; done
# Z: first read
python "$EES/ee_prepare.py" "$RUN" "$EES/TSB-AD-U-Eva.csv" > "$LOG/prepare.log" 2>&1 || { tail -5 "$LOG/prepare.log"; exit 3; }
git clone -q https://github.com/ZLHe0/VLM4TS.git "$CO"; git -C "$CO" checkout -q "$UP"
python "$RUN/phase_r_scripts/patch_upstream.py" "$CO" "$E/arm" > "$LOG/patch.log"
mkdir -p "$CO/data"; cp -r "$E/data/raw" "$CO/data/raw"
DS=$(python -c "import pandas as pd;print(' '.join(pd.read_csv('$E/data/raw/datasets_multivariate.csv',header=None)[0].str.strip()))")
for D in $DS; do (cd "$CO/src/preprocessing" && python preprocess.py --dataset_name "$D") > "$LOG/preprocess_$D.log" 2>&1; done
python - "$CO" <<'PY'
import sys, pathlib, numpy as np, json
co = pathlib.Path(sys.argv[1]); n = sum(np.load(p, mmap_mode="r").shape[0] for p in (co / "results").glob("*/*/*_line_img.npy"))
print(json.dumps({"windows": int(n), "cap": 150000})); sys.exit(0 if n <= 150000 else 4)
PY
for SET in PARITY Z; do
  python "$EES/ex_score.py" "$RUN" "$CO" "$OUT" "$SET" > "$LOG/score_$SET.log" 2>&1 || { echo "EE_TECH_FAIL score $SET"; tail -3 "$LOG/score_$SET.log"; exit 7; }
done
python "$EES/ee_arms.py" "$RUN" "$OUT" Z > "$LOG/arms_Z.log" 2>&1 || { echo "EE_TECH_FAIL arms Z"; exit 7; }
python "$EES/ex_baselines.py" "$RUN" "$OUT" Z > "$LOG/baselines_Z.log" 2>&1
source "$RUN/venv_chronos/bin/activate"; python "$EES/ex_tsfm.py" "$RUN" "$OUT" Z CHRONOS > "$LOG/chronos_Z.log" 2>&1 || echo "CHRONOS_FAILED"
source "$RUN/venv_timesfm/bin/activate"; python "$EES/ex_tsfm.py" "$RUN" "$OUT" Z TIMESFM > "$LOG/timesfm_Z.log" 2>&1 || echo "TIMESFM_FAILED"
source "$RUN/venv/bin/activate"
python "$EES/ee_metrics.py" "$RUN" "$OUT" > "$LOG/metrics.log" 2>&1
END=$(date +%s); echo "{\"wall_s\": $((END-START))}" > "$OUT/wall.json"; tail -12 "$LOG/metrics.log"
