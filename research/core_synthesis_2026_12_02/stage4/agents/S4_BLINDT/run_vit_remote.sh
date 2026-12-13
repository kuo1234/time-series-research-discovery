#!/bin/bash
set -euo pipefail

PY="$HOME/vlm4ts_phase_r/venv/bin/python3"
ROOT="$HOME/core2612/S4_BLINDT"
LOCK="$HOME/core2612/S4_LEDGER/gpu_slot4.lock"
SELECTION="$ROOT/selection/selected_dev_a.csv"
DATA="$HOME/core2612/S4_BENCH/data/series"
UPSTREAM="$ROOT/code/upstream/src"
WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"

mkdir "$LOCK" || {
  echo "slot4 lock is already held; refusing GPU use" >&2
  exit 1
}
release_lock() {
  rm -f "$LOCK/owner"
  rmdir "$LOCK"
}
trap release_lock EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'agent=S4_BLINDT\nstarted_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$LOCK/owner"

available_gb="$(free -g | awk '/^Mem:/ {print $7}')"
if [[ -z "$available_gb" || "$available_gb" -lt 10 ]]; then
  echo "available system memory is ${available_gb:-unknown} GiB (<10); refusing GPU use" >&2
  exit 1
fi

"$PY" -c 'import pandas as pd,sys; d=pd.read_csv(sys.argv[1]); assert d.split.eq("DEV-A").all(); assert d.group_id.is_unique' "$SELECTION"
cd "$ROOT/code"
nice -n 10 env OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMBA_NUM_THREADS=6 \
  "$PY" blindt_anchor.py \
  --selection "$SELECTION" \
  --data-dir "$DATA" \
  --upstream-src "$UPSTREAM" \
  --weights "$WEIGHTS" \
  --out-dir "$ROOT/out/vit4ts" \
  --scratch-dir "$ROOT/tmp/vit4ts" \
  --remote-ledger "$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl" \
  --pending-ledger "$ROOT/out/ledger_local_pending.jsonl" \
  --max-forwards 40000
