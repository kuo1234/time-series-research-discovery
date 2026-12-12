#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/core2612"
LEDGER_DIR="$ROOT/S4_LEDGER"
mkdir -p "$LEDGER_DIR"

available_gib="$(free -g | awk '/^Mem:/ {print $7}')"
if [[ -z "$available_gib" || "$available_gib" -lt 20 ]]; then
  echo "Refusing GPU job: system available memory must be >=20 GiB (found ${available_gib:-unknown})." >&2
  exit 2
fi

lock_dir=""
for slot in 0 1 2 3 4 5; do
  candidate="$LEDGER_DIR/gpu_slot${slot}.lock"
  if mkdir "$candidate" 2>/dev/null; then
    lock_dir="$candidate"
    break
  fi
done
if [[ -z "$lock_dir" ]]; then
  echo "No shared GPU slot is available (gpu_slot0..5 are all locked)." >&2
  exit 3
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
purpose=D-A RR GPU cost estimate
EOF

cd "$HOME/core2612/S5_P5/code"
timeout --signal=TERM --kill-after=30s 3600s \
  env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp" \
  S4LAB_CACHE="$HOME/core2612/S4_MAIN/lab_remote/cache" \
  S4LAB_DEVICE=cuda \
  S4LAB_WEIGHTS=/nonexistent/p5_gpu_cost_estimate_encode_forbidden.pt \
  S5P5_GPU_LOCK_DIR="$lock_dir" \
  "$HOME/vlm4ts_phase_r/venv/bin/python3" p5_gpu_cost_estimate.py
