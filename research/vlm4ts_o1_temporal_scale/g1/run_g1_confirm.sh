#!/usr/bin/env bash
# G1 CONFIRM on ssh:kuo (same venv/backend as Phase R and pilot). Sealed with G1_CONFIRM_PROTOCOL.md. Needs owner authorization.
# Usage: RUN=$HOME/vlm4ts_phase_r G1S=<dir with g1 scripts incl. g1_pilot_metrics.py> bash run_g1_confirm.sh
set -euo pipefail
RUN=${RUN:?}; G1S=${G1S:?}; PR=$RUN/phase_r_scripts; G=$RUN/g1_confirm; PRCO=$RUN/VLM4TS
UP=0be0fc57112debc488b646202884547465d4a0fa
CKPT_SHA=f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840
test ! -e "$G" || { echo "TECH_FAIL: g1_confirm dir exists; refusing to reuse"; exit 2; }
mkdir -p "$G/logs" "$G/out"; source "$RUN/venv/bin/activate"
SERIES=$(python "$G1S/g1_confirm_metrics.py" list x x x)       # validated complement of the sealed pilot list (80)
DET="A3Benchmark-TS1 A3Benchmark-TS3"
test "$(echo $SERIES | wc -w)" -eq 80
START=$(date +%s)
for ARM in B Adet; do
  CO=$G/VLM4TS_$ARM; AR=$G/arm_$ARM
  git clone -q https://github.com/ZLHe0/VLM4TS.git "$CO"; git -C "$CO" checkout -q "$UP"
  python "$PR/patch_upstream.py" "$CO" "$AR" > "$G/logs/patch_$ARM.log"
  ln -s "$RUN/orion_eval" "$AR/orion_eval"
  mkdir -p "$CO/data"; cp -r "$PRCO/data/raw" "$CO/data/raw"
  diff -rq "$PRCO/data/raw" "$CO/data/raw"
  python "$PR/preflight.py" "$CO" "$AR" > "$G/logs/preflight_$ARM.log" 2>&1 || { echo "TECH_FAIL: PREFLIGHT $ARM"; exit 1; }
  python - "$AR/preflight.json" "$CKPT_SHA" <<'PY'
import json, sys
p = json.load(open(sys.argv[1])); s = p["checks"]["checkpoint"]["detail"]["sha256"]
assert s == sys.argv[2], f"TECH_FAIL: checkpoint sha {s}"
PY
done
# data fingerprints of every confirm series + labels against the Phase R data manifest
python - "$RUN/data_manifest.json" "$G/VLM4TS_B/data/raw" $SERIES <<'PY'
import hashlib, json, sys, pathlib
m = json.load(open(sys.argv[1]))["outputs"]; d = pathlib.Path(sys.argv[2])
for n in [f"{s}.csv" for s in sys.argv[3:]] + ["anomalies.csv"]:
    assert hashlib.sha256((d / n).read_bytes()).hexdigest() == m[n], f"TECH_FAIL: fingerprint {n}"
print("DATA_FINGERPRINTS_OK", len(sys.argv[3:]))
PY
CB=$G/VLM4TS_B
(cd "$CB/src/preprocessing" && python preprocess.py --dataset_name YAHOOA3 --window_size 28 --window_step_ratio 4 --file_list $SERIES) > "$G/logs/B_preprocess.log" 2>&1
python - "$CB" <<'PY'
import sys, pathlib, numpy as np, json
co = pathlib.Path(sys.argv[1]); n = sum(np.load(p, mmap_mode="r").shape[0] for p in (co/"results"/"YAHOOA3").glob("*/*_line_img.npy"))
enc = 2*n + 100; print(json.dumps({"B_windows": int(n), "encodes_incl_det": int(enc), "cap": 43000}))
sys.exit(0 if enc <= 43000 - 4000 else 4)    # 4,000 reserved for the pre-registered A fallback rerun (80 x 25 x 2)
PY
(cd "$CB/src/models" && python vision_inference.py --dataset_name YAHOOA3 --window_step_ratio 4 --file_list $SERIES) > "$G/logs/B_inference.log" 2>&1
(cd "$CB/src/evaluation" && python evaluation.py --dataset_name YAHOOA3 --window_size 28 --window_step_ratio 4 --file_list $SERIES) > "$G/logs/B_evaluation.log" 2>&1
CA=$G/VLM4TS_Adet
(cd "$CA/src/preprocessing" && python preprocess.py --dataset_name YAHOOA3 --window_size 240 --window_step_ratio 4 --file_list $DET) > "$G/logs/Adet_preprocess.log" 2>&1
(cd "$CA/src/models" && python vision_inference.py --dataset_name YAHOOA3 --window_step_ratio 4 --file_list $DET) > "$G/logs/Adet_inference.log" 2>&1
ASRC=phase_r; ACO=$PRCO
if ! python "$G1S/g1_confirm_metrics.py" det "$PRCO" "$CA" "$G/out"; then
  (cd "$CA/src/preprocessing" && python preprocess.py --dataset_name YAHOOA3 --window_size 240 --window_step_ratio 4 --file_list $SERIES) > "$G/logs/Afull_preprocess.log" 2>&1
  (cd "$CA/src/models" && python vision_inference.py --dataset_name YAHOOA3 --window_step_ratio 4 --file_list $SERIES) > "$G/logs/Afull_inference.log" 2>&1
  ASRC=adet_rerun; ACO=$CA
fi
END=$(date +%s); echo "{\"wall_s\": $((END-START)), \"a_source\": \"$ASRC\"}" > "$G/out/wall.json"
grep -c "Processing failed" "$G"/logs/*_inference.log > "$G/out/failed_counts.txt" || true
python "$G1S/g1_confirm_metrics.py" final "$ACO" "$CB" "$PRCO" "$G/out" "$ASRC"
