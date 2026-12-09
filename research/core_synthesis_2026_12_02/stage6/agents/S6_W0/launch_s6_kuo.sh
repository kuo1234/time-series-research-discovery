#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 w1|w1c|cross|w3 [runner arguments...]" >&2
  exit 2
fi
kind="$1"
shift

ROOT="${S6_REPO_ROOT:-$HOME/core2612}"
W0="${S6_W0_DIR:-$ROOT/S6/agents/S6_W0}"
PYTHON="${S6_PYTHON:-$HOME/vlm4ts_phase_r/venv/bin/python3}"
LEDGER="${S4LAB_LEDGER:-$ROOT/S4_LEDGER/stage4_ledger.jsonl}"
SP="${S4LAB_SP:-$ROOT/S4_MAIN/lab_remote/sp}"
WEIGHTS="${S4LAB_WEIGHTS:-$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt}"
DATA="${S6_DATA_DIR:-$SP/data/tsbadu/TSB-AD-U}"

case "$kind" in
  w1) runner="run_s6_w1.py" ;;
  w1c) runner="run_s6_w1c.py" ;;
  cross) runner="run_s6_w1_cross_backbones.py" ;;
  w3) runner="run_s6_w3.py" ;;
  *)
    echo "Unknown S6 runner: $kind (expected w1, w1c, cross, or w3)" >&2
    exit 2
    ;;
esac

if [[ "$kind" =~ ^(w1c|w3)$ && -z "${HYDRA_REPO:-}" ]]; then
  echo "$kind requires HYDRA_REPO pointing to the official HYDRA clone." >&2
  exit 3
fi
if [[ ! -f "$WEIGHTS" ]]; then
  echo "Pinned Stage-4 weights are unavailable: $WEIGHTS" >&2
  exit 3
fi

available_gib="$(free -g | awk '/^Mem:/ {print $7}')"
if [[ -z "$available_gib" || "$available_gib" -lt 20 ]]; then
  echo "Refusing S6 GPU work: free -g available must be >=20 GiB (found ${available_gib:-unknown})." >&2
  exit 3
fi

export PYTHONPATH="$W0:$ROOT/S4_MAIN/lab_remote/code${PYTHONPATH:+:$PYTHONPATH}"
export S4LAB_SP="$SP"
export S4LAB_DEVICE=cuda
export S4LAB_CACHE="${S4LAB_CACHE:-$ROOT/S4_MAIN/lab_remote/cache}"
mkdir -p "$S4LAB_CACHE"
if [[ ! -w "$S4LAB_CACHE" ]]; then
  echo "S4LAB_CACHE is not writable: $S4LAB_CACHE" >&2
  exit 3
fi
export S4LAB_LEDGER="$LEDGER"
export S4LAB_WEIGHTS="$WEIGHTS"
if [[ "$kind" == "w3" ]]; then
  export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-8}"
fi

log_dir="${S6_LOG_DIR:-$W0/logs}"
mkdir -p "$log_dir"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
log_file="${S6_LOG_FILE:-$log_dir/${kind}_${timestamp}.log}"

cd "$W0"
runner_command=("$PYTHON" "$runner" "$@")
if [[ -n "${S6_CUDA_MEMORY_FRACTION:-}" ]]; then
  if [[ "$kind" != "w1c" ]]; then
    echo "S6_CUDA_MEMORY_FRACTION override is currently allowed only for w1c." >&2
    exit 3
  fi
  runner_command=(
    "$PYTHON"
    "$W0/s6_gpu_memory_fraction_wrapper.py"
    --fraction "$S6_CUDA_MEMORY_FRACTION"
    "$W0/$runner"
    "$@"
  )
fi
setsid nohup "${runner_command[@]}" \
  >"$log_file" 2>&1 < /dev/null &
pid=$!
printf 'Started S6 %s with PID %s; log: %s\n' "$kind" "$pid" "$log_file"
