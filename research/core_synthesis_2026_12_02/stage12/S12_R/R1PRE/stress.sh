#!/bin/bash
set -eu
cd ~/explore_2612/S12_R1PRE
host=$1
run=$2
mkdir "$run"
trap 'echo $? > "$run/status"' EXIT
root=$HOME/explore_2612
if [[ $host == kuo ]]; then
    p=$PWD/period
    mkdir -p "$p"
    ln -sfn "$HOME/core2612/S4_BENCH/code/upstream/src" "$p/src"
    ln -sfn "$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt" "$p/model.pt"
    x=$HOME/tsrd-core/research/core_synthesis_2026_12_02/stage12
    py=$HOME/vlm4ts_repo/.venv_a0/bin/python
    export PYTHONPATH="$PWD:$x/S12_TAXONOMY/pinned:$x/S12_X/lib:$HOME/core2612/S7/code"
    test "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -le 2
else
    if [[ $host == lab2 ]]; then root=$root/P1A_P2B; fi
    p=$root/S12_PERIOD
    s=$root/S7_SRC_RERUN
    py=$s/venv/bin/python
    export PYTHONPATH="$PWD:$p/pinned:$p/deps:$s/code/stage4/harness:$s/code/stage7/agents/S7_P1:$s/code/stage7/agents/S7_P2:$s/code/stage7/agents/S7_P3"
fi
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/mpl" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$PWD/cache" TMPDIR=$PWD
echo '{"2":"2"}' > long.json
echo '36e7fee1aeac949d0dd0656a7a73c28355148324fad4940820237dd015972393  long/2.npz' | sha256sum -c -
nvidia-smi --query-gpu=name,memory.total --format=csv > "$run/hardware"
free -b >> "$run/hardware"
df -B1 . >> "$run/hardware"
/usr/bin/time -v -o "$run/time" "$py" -u stress.py long long.json "$run/output" "$p" &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
    read -r ram swap < <(awk '/MemAvailable:/ {a=$2} /SwapFree:/ {print a,$2}' /proc/meminfo)
    echo "$(date +%s) $ram $swap $(df -k . | awk 'END {print $4}') $(du -sk "$run" | cut -f1)" >> "$run/resources"
    sleep 5
done
wait "$pid"
