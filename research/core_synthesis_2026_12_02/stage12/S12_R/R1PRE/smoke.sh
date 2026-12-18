#!/bin/bash
set -eu
cd ~/explore_2612/S12_R1PRE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/mpl" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
c="$PWD/../S7_SRC_RERUN/code"
p="$PWD/../S12_PERIOD"
export PYTHONPATH="$PWD/../S12_R01/src:$p/pinned:$p/deps:$c/stage4/harness:$c/stage7/agents/S7_P1:$c/stage7/agents/S7_P2:$c/stage7/agents/S7_P3"
py="$PWD/../S7_SRC_RERUN/venv/bin/python"
"$py" - <<'PY'
import json, numpy as np
from pathlib import Path
Path("toy").mkdir(exist_ok=True)
rng = np.random.default_rng(192)
for i, (n,c) in enumerate([(2400,600),(8401,1021),(14523,1357)]):
    x = np.sin(np.arange(n)/17) + rng.normal(0,.2,n)
    np.savez(f"toy/{i}.npz", x=x, train_end=c)
Path("long").mkdir(exist_ok=True)
t = np.arange(n, 900000)
np.savez("long/2.npz", x=np.r_[x, np.sin(t/17)+rng.normal(0,.2,len(t))], train_end=90000)
Path("long.json").write_text('{"2":"2"}')
Path("units.json").write_text(json.dumps({str(i):str(i) for i in range(3)}))
PY
"$py" score_new.py toy units.json "$1" "$p"
"$py" score_new.py long long.json "$1-profile" "$p" --profile
