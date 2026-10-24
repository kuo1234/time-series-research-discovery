#!/usr/bin/env bash
# Phase R (Amendment 1) gate run on ssh:kuo. Requires PREFLIGHT_PASS. B3: every entrypoint is launched from its
# OWN module directory, so its os.chdir(os.getcwd() + '/../') lands in <checkout>/src (paper-era defaults
# --data_dir ../data/raw/ and ../results/ then resolve to <checkout>/data/raw and <checkout>/results).
# Usage: RUN=$HOME/vlm4ts_phase_r PR=<dir with these scripts> bash run_phase_r.sh
set -euo pipefail
RUN=${RUN:?}; PR=${PR:?}; CO="$RUN/VLM4TS"
source "$RUN/venv/bin/activate"
python "$PR/preflight.py" "$CO" "$RUN" > "$RUN/logs/preflight_gate_run.log" 2>&1 || { echo "PREFLIGHT_FAIL"; exit 1; }
START=$(date +%s)
DS="YAHOOA3 artificialWithAnomaly realAdExchange"
for D in $DS; do
  (cd "$CO/src/preprocessing" && python preprocess.py --dataset_name "$D") > "$RUN/logs/${D}_preprocess.log" 2>&1
done
# budget guard before any image encode: 2 passes (memory bank + scoring) x total windows <= 8000
python "$PR/evaluate_phase_r.py" budget "$CO" "$RUN" || { echo "BUDGET_STOP"; exit 4; }
for D in $DS; do
  (cd "$CO/src/models" && python vision_inference.py --dataset_name "$D") > "$RUN/logs/${D}_inference.log" 2>&1
  (cd "$CO/src/evaluation" && python evaluation.py --dataset_name "$D") > "$RUN/logs/${D}_evaluation.log" 2>&1
done
END=$(date +%s); echo "{\"wall_s\": $((END-START))}" > "$RUN/logs/wall.json"
python "$PR/evaluate_phase_r.py" gate "$CO" "$RUN"
