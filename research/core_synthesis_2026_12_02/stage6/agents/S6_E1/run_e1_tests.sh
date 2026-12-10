#!/usr/bin/env bash
# Run the E1 unit tests on one host.  usage: run_e1_tests.sh kuo|lab [unittest args...]
# kuo: holds a gpu_slot lock (E1_TEST_KUO_GUARD=1), python from the Phase-R venv.
# lab: no slot system; python from ~/HDD/envs/s6-e1 and assets under ~/HDD/s6_e1_test.
set -euo pipefail
host="${1:?usage: run_e1_tests.sh kuo|lab [args]}"
shift || true
case "$host" in
  kuo)
    ROOT="$HOME/core2612"
    PY="$HOME/vlm4ts_phase_r/venv/bin/python3"
    AGENTS="$ROOT/S6/agents"
    SP="$ROOT/S4_MAIN/lab_remote/sp"
    CODE="$ROOT/S4_MAIN/lab_remote/code"
    WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
    LEDGER="$ROOT/S4_LEDGER/stage4_ledger.jsonl"
    CACHE="$ROOT/S4_MAIN/lab_remote/cache"
    export E1_TEST_KUO_GUARD=1
    avail="$(free -g | awk '/^Mem:/ {print $7}')"
    if [[ "${avail:-0}" -lt 6 ]]; then echo "available RAM ${avail} GiB < 6 (OOM floor, Owner rule 2026-12-10)" >&2; exit 3; fi
    ;;
  lab)
    BASE="$HOME/HDD/s6_e1_test"
    PY="$HOME/HDD/envs/s6-e1/bin/python"
    AGENTS="$BASE/agents"
    SP="$BASE/sp"
    CODE="$BASE/code"
    WEIGHTS="$BASE/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
    LEDGER="$BASE/ledger/e1_test_ledger.jsonl"   # private ledger: not the Stage 4 ledger
    CACHE="$BASE/cache"
    ;;
  *) echo "unknown host $host" >&2; exit 2 ;;
esac
mkdir -p "$CACHE" "$(dirname "$LEDGER")" "$AGENTS/S6_E1/logs"
export S4LAB_SP="$SP" S4LAB_DEVICE=cuda S4LAB_WEIGHTS="$WEIGHTS" S4LAB_CACHE="$CACHE" S4LAB_LEDGER="$LEDGER"
export PYTHONPATH="$AGENTS/S6_W0:$AGENTS/S6_E1:$CODE${PYTHONPATH:+:$PYTHONPATH}"
export E1_TEST_LOG="$AGENTS/S6_E1/logs/e1_test_log_${host}.json"
export E1_TEST_LOG_BACKBONES="$AGENTS/S6_E1/logs/e1_test_log_backbones_${host}.json"
export E1_TEST_LOG_A12="$AGENTS/S6_E1/logs/e1_test_log_a12_${host}.json"
cd "$AGENTS/S6_E1"
echo "host=$host python=$("$PY" -c 'import sys,torch,numpy,open_clip;print(sys.version.split()[0],torch.__version__,numpy.__version__,open_clip.__version__)')"
if [[ "${1:-}" == "--py" ]]; then  # run an arbitrary diagnostic script in the same environment
  shift
  exec "$PY" "$@"
fi
if [[ $# -eq 0 ]]; then set -- test_e1_numpy test_e1_torch test_e1_backbones test_e1_a12_numpy test_e1_a12_torch; fi
"$PY" -m unittest "$@" -v
