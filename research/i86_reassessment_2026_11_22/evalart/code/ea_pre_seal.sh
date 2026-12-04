#!/bin/bash
# PRE-SEAL: synthetic self-test + SMOKE (original-label parity only; no core-label metric, no MA240 arm).
set -uo pipefail
C=$(cd "$(dirname "$0")" && pwd); R=$HOME/i86_evalart
PY=$HOME/vlm4ts_phase_r/venv/bin/python; RUN=$HOME/vlm4ts_phase_r; E=$HOME/eread_20261114; QO=$HOME/qbf_20261122/run1
export CUDA_VISIBLE_DEVICES=""; cd "$C"
$PY ea_selftest.py && echo selftest=ok || echo selftest_exit=$?
$PY ea_eval.py $RUN $QO $E/run1/scores p11_series_manifest.csv eread_split.csv qbf_per_series_arm_DEV.csv qbf_per_event_arm_DEV.csv $R/smoke SMOKE > $R/smoke.log 2>&1 && echo smoke=ok || echo smoke_exit=$?
tail -2 $R/smoke.log; python3 -c "import json;d=json.load(open('$R/smoke/ea_parity_SMOKE.json'));print(d['pass'],d['series'],max(v for a in d['parity'].values() for k,v in a.items() if k!='n' and v is not None))"
python3 -c "import pandas as pd;d=pd.read_csv('$R/smoke/ea_per_series_SMOKE.csv');print('core cols present:',[c for c in d.columns if 'core' in c]);print(sorted(d.arm.unique()))"
mkdir -p $C/../out && cp $R/smoke.log $R/smoke/ea_parity_SMOKE.json $C/../out/
