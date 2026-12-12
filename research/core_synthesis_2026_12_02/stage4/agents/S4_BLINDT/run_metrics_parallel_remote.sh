#!/bin/bash
set -euo pipefail

PY="$HOME/vlm4ts_phase_r/venv/bin/python3"
ROOT="$HOME/core2612/S4_BLINDT"
SELECTION="$ROOT/selection/selected_dev_a.csv"
MANIFEST="$HOME/core2612/S4_BENCH/data/dev_series_v1.csv"
DATA="$HOME/core2612/S4_BENCH/data/series"
WORKERS="${METRICS_WORKERS:-4}"
METRICS="$ROOT/out/metrics"

if (( WORKERS < 1 || WORKERS > 6 )); then
  echo "METRICS_WORKERS must be in [1,6]" >&2
  exit 2
fi
"$PY" -c 'import pandas as pd,sys; d=pd.read_csv(sys.argv[1]); assert d.split.eq("DEV-A").all(); assert d.group_id.is_unique' "$SELECTION"

mkdir -p "$METRICS/chunks" "$ROOT/logs/metrics_chunks"
mapfile -t IDS < <("$PY" -c 'import pandas as pd,sys; print(*pd.read_csv(sys.argv[1]).id.astype(str),sep="\n")' "$SELECTION")
PIDS=()

for ((worker=0; worker<WORKERS; worker++)); do
  CHUNK=()
  for ((i=worker; i<${#IDS[@]}; i+=WORKERS)); do
    CHUNK+=("${IDS[$i]}")
  done
  OUT="$METRICS/chunks/chunk_${worker}"
  LOG="$ROOT/logs/metrics_chunks/chunk_${worker}.log"
  mkdir -p "$OUT"
  (
    cd "$ROOT/code"
    exec nice -n 10 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      "$PY" blindt_metrics.py \
      --manifest "$MANIFEST" --data-dir "$DATA" \
      --vit-dir "$ROOT/out/vit4ts" \
      --baseline-dir "$ROOT/out/baselines" \
      --candidate-dir "$ROOT/out/candidates" \
      --out-dir "$OUT" --ids "${CHUNK[@]}"
  ) >"$LOG" 2>&1 &
  PIDS+=("$!")
done

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
if (( FAIL != 0 )); then
  echo "one or more metrics workers failed; see $ROOT/logs/metrics_chunks" >&2
  exit 1
fi

cd "$ROOT/code"
exec nice -n 10 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
  MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  "$PY" - "$ROOT" "$WORKERS" <<'PY'
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
workers = int(sys.argv[2])
metrics = root / "out/metrics"
frames = []
runs = []
for worker in range(workers):
    chunk = metrics / "chunks" / f"chunk_{worker}"
    frames.append(pd.read_csv(chunk / "per_series_metrics.csv.gz"))
    runs.append(json.loads((chunk / "evaluation_run.json").read_text()))

frame = pd.concat(frames, ignore_index=True)
frame.to_csv(metrics / "per_series_metrics.csv.gz", index=False, compression="gzip")
for group_cols, filename in (
    (["dataset"], "summary_by_dataset.csv"),
    (["dataset", "family"], "summary_by_family.csv"),
):
    summary = (
        frame.groupby(group_cols + ["method", "scope", "metric"], dropna=False)
        .value.agg(["count", "mean", "median", "std"]).reset_index()
    )
    summary.to_csv(metrics / filename, index=False)

outputs = ("per_series_metrics.csv.gz", "summary_by_dataset.csv", "summary_by_family.csv")
evaluation = {
    "n_manifest": sum(run["n_manifest"] for run in runs),
    "n_evaluated": sum(run["n_evaluated"] for run in runs),
    "n_skipped": sum(run["n_skipped"] for run in runs),
    "skipped_ids": [sid for run in runs for sid in run["skipped_ids"]],
    "metrics_rows": len(frame),
    "window": 240,
    "stride": 60,
    "metric_workers": workers,
    "official_get_metrics": runs[0]["official_get_metrics"],
    "legal_tau": runs[0]["legal_tau"],
    "false_episode_gap": runs[0]["false_episode_gap"],
    "event_tolerance": runs[0]["event_tolerance"],
    "code_sha256": runs[0]["code_sha256"],
    "manifest_sha256": runs[0]["manifest_sha256"],
    "package_versions": runs[0]["package_versions"],
    "output_sha256": {},
}
for name in outputs:
    digest = hashlib.sha256()
    with (metrics / name).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    evaluation["output_sha256"][name] = digest.hexdigest()
(metrics / "evaluation_run.json").write_text(json.dumps(evaluation, indent=2))
print(json.dumps({
    "n_manifest": evaluation["n_manifest"],
    "n_evaluated": evaluation["n_evaluated"],
    "n_skipped": evaluation["n_skipped"],
    "metrics_rows": evaluation["metrics_rows"],
    "workers": workers,
}, sort_keys=True))
PY
