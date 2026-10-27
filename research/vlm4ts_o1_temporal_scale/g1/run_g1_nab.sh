#!/usr/bin/env bash
# G1 NAB descriptive guardrail on ssh:kuo (same venv/backend). Sealed with G1_NAB_GUARDRAIL_PROTOCOL.md. Needs owner authorization.
set -euo pipefail
RUN=${RUN:?}; G1S=${G1S:?}; PR=$RUN/phase_r_scripts; G=$RUN/g1_nab; PRCO=$RUN/VLM4TS
UP=0be0fc57112debc488b646202884547465d4a0fa
CKPT_SHA=f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840
test ! -e "$G" || { echo "TECH_FAIL: g1_nab dir exists"; exit 2; }
mkdir -p "$G/logs" "$G/out"; source "$RUN/venv/bin/activate"
ART="art_daily_flatmiddle art_daily_jumpsdown art_daily_jumpsup art_daily_nojump art_increase_spike_density art_load_balancer_spikes"
ADEX="exchange-2_cpc_results exchange-2_cpm_results exchange-3_cpc_results exchange-3_cpm_results exchange-4_cpm_results"
START=$(date +%s)
for ARM in B Adet; do
  CO=$G/VLM4TS_$ARM; AR=$G/arm_$ARM
  git clone -q https://github.com/ZLHe0/VLM4TS.git "$CO"; git -C "$CO" checkout -q "$UP"
  python "$PR/patch_upstream.py" "$CO" "$AR" > "$G/logs/patch_$ARM.log"
  ln -s "$RUN/orion_eval" "$AR/orion_eval"
  mkdir -p "$CO/data"; cp -r "$PRCO/data/raw" "$CO/data/raw"; diff -rq "$PRCO/data/raw" "$CO/data/raw"
  python "$PR/preflight.py" "$CO" "$AR" > "$G/logs/preflight_$ARM.log" 2>&1 || { echo "TECH_FAIL: PREFLIGHT $ARM"; exit 1; }
  python -c "import json,sys;s=json.load(open('$AR/preflight.json'))['checks']['checkpoint']['detail']['sha256'];assert s=='$CKPT_SHA',s"
done
python - "$RUN/data_manifest.json" "$G/VLM4TS_B/data/raw" $ART $ADEX <<'PY'
import hashlib, json, sys, pathlib
m = json.load(open(sys.argv[1]))["outputs"]; d = pathlib.Path(sys.argv[2])
for n in [f"{s}.csv" for s in sys.argv[3:]] + ["anomalies.csv"]:
    assert hashlib.sha256((d / n).read_bytes()).hexdigest() == m[n], f"TECH_FAIL: fingerprint {n}"
print("DATA_FINGERPRINTS_OK", len(sys.argv[3:]))
PY
CB=$G/VLM4TS_B
for D in artificialWithAnomaly realAdExchange; do
  L=$([ "$D" = artificialWithAnomaly ] && echo $ART || echo $ADEX)
  (cd "$CB/src/preprocessing" && python preprocess.py --dataset_name $D --window_size 28 --window_step_ratio 4 --file_list $L) > "$G/logs/B_${D}_preprocess.log" 2>&1
done
python - "$CB" <<'PY'
import sys, pathlib, numpy as np, json
co = pathlib.Path(sys.argv[1]); n = sum(np.load(p, mmap_mode="r").shape[0] for D in ("artificialWithAnomaly", "realAdExchange") for p in (co/"results"/D).glob("*/*_line_img.npy"))
enc = 2*n + 176; print(json.dumps({"B_windows": int(n), "encodes_incl_det": int(enc), "cap": 10000}))
sys.exit(0 if enc <= 10000 else 4)
PY
for D in artificialWithAnomaly realAdExchange; do
  L=$([ "$D" = artificialWithAnomaly ] && echo $ART || echo $ADEX)
  (cd "$CB/src/models" && python vision_inference.py --dataset_name $D --window_step_ratio 4 --file_list $L) > "$G/logs/B_${D}_inference.log" 2>&1
  (cd "$CB/src/evaluation" && python evaluation.py --dataset_name $D --window_size 28 --window_step_ratio 4 --file_list $L) > "$G/logs/B_${D}_evaluation.log" 2>&1
done
CA=$G/VLM4TS_Adet
for D in artificialWithAnomaly:art_daily_flatmiddle realAdExchange:exchange-2_cpc_results; do
  DD=${D%%:*}; F=${D##*:}
  (cd "$CA/src/preprocessing" && python preprocess.py --dataset_name $DD --window_size 240 --window_step_ratio 4 --file_list $F) > "$G/logs/Adet_${DD}_preprocess.log" 2>&1
  (cd "$CA/src/models" && python vision_inference.py --dataset_name $DD --window_step_ratio 4 --file_list $F) > "$G/logs/Adet_${DD}_inference.log" 2>&1
done
END=$(date +%s); echo "{\"wall_s\": $((END-START))}" > "$G/out/wall.json"
grep -c "Processing failed" "$G"/logs/*_inference.log > "$G/out/failed_counts.txt" || true
python "$G1S/g1_nab_metrics.py" det "$PRCO" "$CA" "$G/out" || { echo "G1N_TECH_FAIL: A determinism (no fallback by protocol)"; echo '{"verdict":"G1N_TECH_FAIL","reason":"A determinism"}' > "$G/out/g1_nab_verdict.json"; exit 0; }
python "$G1S/g1_nab_metrics.py" final "$PRCO" "$CB" "$G/out"
