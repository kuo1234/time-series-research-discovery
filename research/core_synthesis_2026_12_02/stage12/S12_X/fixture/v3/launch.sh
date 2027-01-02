#!/bin/bash
# Existing kuo v1/v2 helpers are read-only. A lost connection resumes the wait.
set -eu
dir=tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v3
opts=(-o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
ssh "${opts[@]}" kuo "mkdir -p $dir/scratch"
scp "${opts[@]}" run.py kuo:$dir/
ssh "${opts[@]}" kuo "cd $dir && bash -s" <<'REMOTE'
set -eu
export PYTHONPATH="$PWD/../../../S12_TAXONOMY/pinned:$HOME/core2612/S7/code"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.mpl" TMPDIR="$PWD/scratch" XDG_CACHE_HOME="$PWD/.cache" PYTHONDONTWRITEBYTECODE=1
if flock -n job.lock true; then
  rm -f job.exit
  setsid nohup flock -n job.lock bash -c '"$HOME/vlm4ts_repo/.venv_a0/bin/python" -u run.py; echo $? > job.exit' >>job.log 2>&1 </dev/null &
fi
REMOTE
mkdir -p scores
while :; do
  state=$(ssh "${opts[@]}" kuo "cd $dir && if test -s job.exit; then cat job.exit; else echo wait; fi") || state=wait
  case "$state" in
    wait) sleep 20;;
    0) scp "${opts[@]}" "kuo:$dir/scores/*" scores/ && break || sleep 15;;
    *) ssh kuo "tail -30 $dir/job.log"; exit 1;;
  esac
done
