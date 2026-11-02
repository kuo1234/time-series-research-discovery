#!/usr/bin/env bash
# E-CONFIRM one-shot run on ssh:kuo (E_CONFIRM_PROTOCOL.md). Refuses to run twice (claim file).
# Usage: RUN=$HOME/vlm4ts_phase_r ECS=<staged scripts dir> bash run_e_confirm.sh
set -euo pipefail
RUN=${RUN:?}; ECS=${ECS:?}; E=$RUN/e_confirm; OUT=$E/out; CO=$E/VLM4TS; LOG=$E/logs
UP=0be0fc57112debc488b646202884547465d4a0fa
test ! -e "$RUN/e_confirm.claim" || { echo "EC_ALREADY_RUN"; exit 2; }
date -u +%FT%TZ > "$RUN/e_confirm.claim"
unset EC_LIMIT EC_GROUPS
mkdir -p "$OUT" "$LOG"; START=$(date +%s)
source "$RUN/venv/bin/activate"
python "$ECS/ec_prepare.py" "$RUN" "$ECS" > "$LOG/prepare.log" 2>&1 || { tail -3 "$LOG/prepare.log"; exit 3; }
git clone -q https://github.com/ZLHe0/VLM4TS.git "$CO"; git -C "$CO" checkout -q "$UP"
python "$RUN/phase_r_scripts/patch_upstream.py" "$CO" "$E/arm" > "$LOG/patch.log"
mkdir -p "$CO/data"; cp -r "$E/data/raw" "$CO/data/raw"
for D in YAHOOA4 realAWSCloudwatch realTraffic realTweets; do
  (cd "$CO/src/preprocessing" && python preprocess.py --dataset_name "$D") > "$LOG/preprocess_$D.log" 2>&1
done
python - "$CO" <<'PY'
import sys, pathlib, numpy as np, json
co = pathlib.Path(sys.argv[1]); n = sum(np.load(p, mmap_mode="r").shape[0] for p in (co / "results").glob("*/*/*_line_img.npy"))
print(json.dumps({"confirm_windows": int(n), "cap": 12000})); sys.exit(0 if n <= 12000 else 4)
PY
for SET in PARITY A4 NABU; do
  python "$ECS/ec_score.py" "$RUN" "$CO" "$OUT" "$SET" > "$LOG/score_$SET.log" 2>&1 || { echo "EC_TECH_FAIL score $SET"; tail -3 "$LOG/score_$SET.log"; exit 7; }
done
for G in A4 NABU A3 NABDEV; do
  python "$ECS/ec_baselines.py" "$RUN" "$OUT" "$G" > "$LOG/baselines_$G.log" 2>&1
done
source "$RUN/venv_chronos/bin/activate"
for G in A4 NABU A3 NABDEV; do
  python "$ECS/ec_chronos.py" "$RUN" "$OUT" "$G" > "$LOG/chronos_$G.log" 2>&1 || echo "CHRONOS_FAILED $G"
done
source "$RUN/venv/bin/activate"
python "$ECS/ec_metrics.py" "$RUN" "$OUT" > "$LOG/metrics.log" 2>&1
END=$(date +%s); echo "{\"wall_s\": $((END-START))}" > "$OUT/wall.json"
tail -20 "$LOG/metrics.log"
