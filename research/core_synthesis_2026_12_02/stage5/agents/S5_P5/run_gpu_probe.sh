#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || "$1" != "pref-real" ]]; then
  echo "usage: run_gpu_probe.sh pref-real [RUN_ID]" >&2
  exit 2
fi
run_id="${2:-${S5P5_PREF_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}}"

ROOT="$HOME/core2612"
P5="$ROOT/S5_P5"
LEDGER="$ROOT/S4_LEDGER"
PYTHON="$HOME/vlm4ts_phase_r/venv/bin/python3"
WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
available_gib="$(free -g | awk '/^Mem:/ {print $7}')"
if [[ -z "$available_gib" || "$available_gib" -lt 20 ]]; then
  echo "Refusing P-REF GPU work: free -g available must be >=20 GiB (found ${available_gib:-unknown})." >&2
  exit 3
fi
if [[ ! -f "$WEIGHTS" ]]; then
  echo "Pinned Stage-4 weights are unavailable: $WEIGHTS" >&2
  exit 3
fi

lock_dir=""
for slot in 0 1 2 3 4 5; do
  candidate="$LEDGER/gpu_slot${slot}.lock"
  if mkdir "$candidate" 2>/dev/null; then
    lock_dir="$candidate"
    break
  fi
done
if [[ -z "$lock_dir" ]]; then
  echo "No shared GPU slot is available (gpu_slot0..5 are all locked)." >&2
  exit 4
fi

cleanup() {
  rm -f "$lock_dir/owner"
  rmdir "$lock_dir" 2>/dev/null || true
}
trap cleanup EXIT HUP INT TERM
cat > "$lock_dir/owner" <<EOF
agent=S5_P5
pid=$$
host=$(hostname)
started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
purpose=P-REF real-data probe
EOF

available_gib="$(free -g | awk '/^Mem:/ {print $7}')"
if [[ -z "$available_gib" || "$available_gib" -lt 20 ]]; then
  echo "Refusing P-REF after locking: host available=${available_gib:-unknown} GiB." >&2
  exit 3
fi

cd "$P5/code_s1fix"
env \
  S4LAB_SP="$ROOT/S4_MAIN/lab_remote/sp" \
  S4LAB_DEVICE=cuda \
  S4LAB_CACHE="$ROOT/S4_MAIN/lab_remote/cache" \
  S4LAB_LEDGER="$LEDGER/stage4_ledger.jsonl" \
  S4LAB_WEIGHTS="$WEIGHTS" \
  S5P5_GPU_LOCK_DIR="$lock_dir" \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  nice -n 10 timeout --signal=TERM --kill-after=45s 3500s \
  "$PYTHON" p5_probe.py pref-real --run-id "$run_id"
