#!/usr/bin/env bash
# G1 A/B pilot on ssh:kuo (same venv/backend as Phase R). Sealed with G1_PILOT_PROTOCOL.md v2. Requires owner authorization.
# Usage: RUN=$HOME/vlm4ts_phase_r G1S=<dir with g1 scripts> bash run_g1_pilot.sh
set -euo pipefail
RUN=${RUN:?}; G1S=${G1S:?}; PR=$RUN/phase_r_scripts; G=$RUN/g1_pilot; PRCO=$RUN/VLM4TS
UP=0be0fc57112debc488b646202884547465d4a0fa
SERIES="A3Benchmark-TS2 A3Benchmark-TS4 A3Benchmark-TS5 A3Benchmark-TS13 A3Benchmark-TS23 A3Benchmark-TS29 A3Benchmark-TS31 A3Benchmark-TS39 A3Benchmark-TS42 A3Benchmark-TS47 A3Benchmark-TS50 A3Benchmark-TS53 A3Benchmark-TS59 A3Benchmark-TS61 A3Benchmark-TS63 A3Benchmark-TS66 A3Benchmark-TS71 A3Benchmark-TS73 A3Benchmark-TS88 A3Benchmark-TS89"
DET="A3Benchmark-TS2 A3Benchmark-TS4"
test ! -e "$G" || { echo "g1_pilot dir exists; refusing to reuse"; exit 2; }
mkdir -p "$G/logs" "$G/out"; source "$RUN/venv/bin/activate"
START=$(date +%s)
for ARM in B Adet; do
  CO=$G/VLM4TS_$ARM; AR=$G/arm_$ARM
  git clone -q https://github.com/ZLHe0/VLM4TS.git "$CO"; git -C "$CO" checkout -q "$UP"
  python "$PR/patch_upstream.py" "$CO" "$AR" > "$G/logs/patch_$ARM.log"
  ln -s "$RUN/orion_eval" "$AR/orion_eval"
  mkdir -p "$CO/data"; cp -r "$PRCO/data/raw" "$CO/data/raw"
  diff -rq "$PRCO/data/raw" "$CO/data/raw"                      # identical inputs to Phase R
  python "$PR/preflight.py" "$CO" "$AR" > "$G/logs/preflight_$ARM.log" 2>&1 || { echo "PREFLIGHT_FAIL $ARM"; exit 1; }
done
# --- arm B: window 28 in BOTH preprocess and evaluation (Reviewer P1); inference uses the same window_step_ratio 4 ---
CB=$G/VLM4TS_B
(cd "$CB/src/preprocessing" && python preprocess.py --dataset_name YAHOOA3 --window_size 28 --window_step_ratio 4 --file_list $SERIES) > "$G/logs/B_preprocess.log" 2>&1
python - "$CB" <<'PY'
import sys, pathlib, numpy as np, json
co = pathlib.Path(sys.argv[1]); n = sum(np.load(p, mmap_mode="r").shape[0] for p in (co/"results"/"YAHOOA3").glob("*/*_line_img.npy"))
enc = 2*n + 100; print(json.dumps({"B_windows": int(n), "encodes_incl_det": int(enc), "cap": 11000}))
sys.exit(0 if enc <= 11000 - 1000 else 4)   # keep room for the pre-registered A fallback rerun (+1000)
PY
(cd "$CB/src/models" && python vision_inference.py --dataset_name YAHOOA3 --window_step_ratio 4 --file_list $SERIES) > "$G/logs/B_inference.log" 2>&1
(cd "$CB/src/evaluation" && python evaluation.py --dataset_name YAHOOA3 --window_size 28 --window_step_ratio 4 --file_list $SERIES) > "$G/logs/B_evaluation.log" 2>&1
# --- arm A determinism check (TS2, TS4) on a fresh checkout with the Phase R (240) configuration ---
CA=$G/VLM4TS_Adet
(cd "$CA/src/preprocessing" && python preprocess.py --dataset_name YAHOOA3 --window_size 240 --window_step_ratio 4 --file_list $DET) > "$G/logs/Adet_preprocess.log" 2>&1
(cd "$CA/src/models" && python vision_inference.py --dataset_name YAHOOA3 --window_step_ratio 4 --file_list $DET) > "$G/logs/Adet_inference.log" 2>&1
ASRC=phase_r; ACO=$PRCO
if ! python "$G1S/g1_pilot_metrics.py" det "$PRCO" "$CA" "$G/out"; then
  # pre-registered fallback: re-run A on all 20 pilot series and use those scores for arm A
  (cd "$CA/src/preprocessing" && python preprocess.py --dataset_name YAHOOA3 --window_size 240 --window_step_ratio 4 --file_list $SERIES) > "$G/logs/Afull_preprocess.log" 2>&1
  (cd "$CA/src/models" && python vision_inference.py --dataset_name YAHOOA3 --window_step_ratio 4 --file_list $SERIES) > "$G/logs/Afull_inference.log" 2>&1
  ASRC=adet_rerun; ACO=$CA
fi
END=$(date +%s); echo "{\"wall_s\": $((END-START)), \"a_source\": \"$ASRC\"}" > "$G/out/wall.json"
grep -c "Processing failed" "$G"/logs/*_inference.log > "$G/out/failed_counts.txt" || true
python "$G1S/g1_pilot_metrics.py" final "$ACO" "$CB" "$PRCO" "$G/out" "$ASRC"
