#!/usr/bin/env bash
set -Eeuo pipefail

AGENT="$HOME/core2612/S4_INTERNAL"
LEDGER="$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl"
LOCK="$HOME/core2612/S4_LEDGER/gpu_slot4.lock"
PY="$HOME/vlm4ts_phase_r/venv/bin/python3"
STATUS="$AGENT/logs/toys_gpu.exit"
cd "$AGENT"

export S4LAB_SP="$HOME/core2612/S4_MAIN/lab_remote/sp"
export S4LAB_DEVICE=cuda
export S4LAB_CACHE="$AGENT/cache"
export S4LAB_LEDGER="$LEDGER"
export S4LAB_WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
export S4_METRIC_WORKERS=2
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

if [[ ! -f "$AGENT/out/pilot_results.jsonl" ]] || [[ "$(wc -l < "$AGENT/out/pilot_results.jsonl")" -ne 40 ]]; then
    echo "Refusing to start: expected complete 40-row frozen pilot." >&2
    exit 2
fi
if [[ -f "$AGENT/out/toy_results.csv" ]]; then
    echo "Refusing to overwrite existing toy_results.csv." >&2
    exit 2
fi

free_gb=$(free -g | awk '/^Mem:/ {print $7}')
gpu_procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF {n++} END {print n+0}')
if (( free_gb < 20 )); then
    echo "Refusing GPU start: available host memory ${free_gb} GiB < 20 GiB." >&2
    exit 2
fi
if (( gpu_procs >= 6 )); then
    echo "Refusing GPU start: ${gpu_procs} GPU compute processes (limit <6)." >&2
    exit 2
fi

if ! mkdir "$LOCK"; then
    echo "Refusing GPU start: gpu_slot4 lock is already held." >&2
    exit 2
fi
printf 'agent=S4_INTERNAL\npid=%s\nstarted=%s\n' "$$" "$(date -u +%FT%TZ)" > "$LOCK/owner"
finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$STATUS"
    rm -f "$LOCK/owner"
    rmdir "$LOCK" || echo "Could not remove lock directory; inspect it manually." >&2
    exit "$rc"
}
trap finish EXIT

"$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("CUDA:", torch.cuda.get_device_name(0))'
expected_toy_forwards=$("$PY" - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "core2612/S4_MAIN/lab_remote/code"))
import lab
print(9 * len(lab.starts_of(10000, 240, 60)))
PY
)
current_forwards=$("$PY" - "$LEDGER" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
print(sum(int(row.get("n_forward", 0)) for row in rows if row.get("agent") == "S4_INTERNAL"))
PY
)
if (( current_forwards + expected_toy_forwards > 25000 )); then
    echo "Refusing run: projected $((current_forwards + expected_toy_forwards)) forwards exceeds 25000." >&2
    exit 2
fi

echo "toy forwards expected=$expected_toy_forwards; existing=$current_forwards; lock=$LOCK"
nice -n 10 "$PY" "$AGENT/run_internal.py" --toys-only
