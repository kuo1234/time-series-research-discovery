#!/bin/bash
set -eu
dir=tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_X/fixture
scp fixture.py design.py gpu.py ../../../stage7/agents/S7_P1/{encode_s7_tokens,s7_p1,token_cache_format}.py ../../../stage4/harness/{s4_vit4ts,s4_nuisance}.py kuo:$dir/
while true; do
  rc=0
  ssh -o ServerAliveInterval=15 -o ConnectTimeout=15 kuo "cd $dir && bash -s" <<'REMOTE' || rc=$?
set -eu
export PYTHONPATH="$PWD/../../S12_TAXONOMY/pinned:$HOME/core2612/S7/code"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.mpl" TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/cache"
export PYTHONDONTWRITEBYTECODE=1
flock run.lock "$HOME/vlm4ts_repo/.venv_a0/bin/python" -u gpu.py
REMOTE
  if [[ $rc == 255 ]]; then sleep 10; continue; fi
  if [[ $rc != 0 ]]; then exit "$rc"; fi
  break
done
mkdir -p cache
scp "kuo:$dir/*.npz" cache/
scp "kuo:$dir/manifest.json" .
