#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/core2612/S4_BLINDV"
LOCK="$ROOT/out/results/.finalizer_lock"
mkdir "$LOCK"

finish() {
  local status=$?
  rmdir "$LOCK" 2>/dev/null || true
  if [[ $status -eq 0 ]]; then
    echo FINALIZATION_COMPLETE
  else
    echo "FINALIZATION_FAILED status=$status"
  fi
}
trap finish EXIT

# Follow the baseline log rather than polling; the baseline runner prints its
# final completed=33/total=33 row only after saving that sequence's scores.
set +o pipefail
tail -n +1 -F "$ROOT/out/baselines/baselines.log" |
  grep -m1 "completed.*33.*total.*33" >/dev/null
set -o pipefail

vit_count=$(find "$ROOT/out/vit4ts" -type f -name vit4ts.npz | wc -l)
baseline_count=$(find "$ROOT/out/baselines" -maxdepth 1 -type f -name '*.npz' | wc -l)
if [[ $vit_count -ne 33 || $baseline_count -ne 33 ]]; then
  echo "unexpected score files: vit=$vit_count baselines=$baseline_count"
  exit 21
fi

python="$HOME/vlm4ts_phase_r/venv/bin/python3"
"$python" "$ROOT/code/run_metrics.py" > "$ROOT/out/results/metrics.log" 2>&1
"$python" "$ROOT/code/summarize_results.py" \
  --metrics "$ROOT/out/results/per_series_metrics.csv.gz" \
  --selection "$ROOT/inputs/selection_dev_a.csv" \
  --out-dir "$ROOT/out/results" > "$ROOT/out/results/summarize.log" 2>&1
cat "$ROOT/out/results/evaluation_run.json"
tail -n 8 "$ROOT/out/results/summarize.log"
