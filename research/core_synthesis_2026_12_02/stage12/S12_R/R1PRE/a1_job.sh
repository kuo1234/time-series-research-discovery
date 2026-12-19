#!/bin/bash
set -euo pipefail
cd "$HOME/explore_2612/S12_R1PRE/a1work"
host=$1
sid=$2
[[ $sid =~ ^[0-9a-f]{24}$ ]]
job=$PWD/jobs/$sid
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/mpl" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$job"
root=$HOME/explore_2612
if [[ $host == kuo ]]; then
    while [[ ! -s ../stress3/status ]]; do sleep 30; done
    test "$(cat ../stress3/status)" = 0
    grep -q '"encode_s7_tokens.py": "8f02eb0209c4f5edf9c73649faf0afded65b4e31b856dbaf675d59f7c2673d67"' ../stress3/output/manifest.json
    p=$PWD/../period
    py=$HOME/vlm4ts_repo/.venv_a0/bin/python
    x=$HOME/tsrd-core/research/core_synthesis_2026_12_02/stage12
    export PYTHONPATH="$PWD:$x/S12_TAXONOMY/pinned:$x/S12_X/lib:$HOME/core2612/S7/code"
    count=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    if (( count > 2 )); then
        mkdir "$job/output"
        echo "kuo GPU share: more than 2 other processes"
        exit 1
    fi
else
    if [[ $host == lab2 ]]; then root=$root/P1A_P2B; fi
    p=$root/S12_PERIOD
    s=$root/S7_SRC_RERUN
    py=$s/venv/bin/python
    export PYTHONPATH="$PWD:$p/pinned:$p/deps:$s/code/stage4/harness:$s/code/stage7/agents/S7_P1:$s/code/stage7/agents/S7_P2:$s/code/stage7/agents/S7_P3"
fi
echo "{\"$sid\":\"$sid\"}" > "$job/units.json"
exec "$py" -u score_new.py "$job/input" "$job/units.json" "$job/output" "$p" --a1
