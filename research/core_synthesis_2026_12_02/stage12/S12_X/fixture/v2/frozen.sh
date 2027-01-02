#!/bin/bash
# Resume only after checking the run lock and the output fingerprints.
set -eu
dir=tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v2
opts=(-o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
ssh "${opts[@]}" kuo "mkdir -p $dir/scratch"
scp frozen.py design.py gpu.py ../fixture.py ../../../../stage7/agents/S7_P1/{s7_p1,encode_s7_tokens,token_cache_format}.py ../../../../stage4/harness/{s4_vit4ts,s4_nuisance}.py kuo:$dir/
ssh "${opts[@]}" kuo "cd $dir && bash -s" <<'REMOTE'
set -eu
export PYTHONPATH="$PWD/../../../S12_TAXONOMY/pinned:$HOME/core2612/S7/code"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.mpl" TMPDIR="$PWD/scratch" XDG_CACHE_HOME="$PWD/.cache" PYTHONDONTWRITEBYTECODE=1
if flock -n frozen.lock true; then
  rm -f frozen.exit
  setsid nohup flock -n frozen.lock bash -c '"$HOME/vlm4ts_repo/.venv_a0/bin/python" -u frozen.py; echo $? > frozen.exit' >>frozen.log 2>&1 </dev/null &
fi
REMOTE
mkdir -p fixed
while :; do
  state=$(ssh "${opts[@]}" kuo "cd $dir && if test -s frozen.exit; then cat frozen.exit; else echo wait; fi") || state=wait
  case "$state" in
    wait) sleep 30;;
    0) scp "${opts[@]}" "kuo:$dir/fixed/*" fixed/ && break || sleep 15;;
    *) ssh kuo "tail -30 $dir/frozen.log"; exit 1;;
  esac
done
