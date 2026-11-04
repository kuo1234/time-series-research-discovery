#!/usr/bin/env bash
set -uo pipefail
REAL=$HOME/vlm4ts_phase_r; WD=$(pwd); source $REAL/venv/bin/activate; export CUDA_VISIBLE_DEVICES=""
python smoke_kuo_build.py "$WD" "$REAL" > smoke_build.log 2>&1; echo BUILD $? 
mkdir -p sm; cp audit1_core.py audit1_l1.py sm/; sed 's/assert len(keys) == 145, len(keys)/pass/' audit1_l0.py > sm/audit1_l0.py
python sm/audit1_l0.py "$WD/smoke/RUN" "$WD/smoke/token_manifest.json" "$WD/smoke/rr" "$WD/smoke/out_l0" > smoke_l0.log 2>&1; echo L0 $?
H=$(sha256sum smoke/out_l0/l0_manifest.json | cut -d' ' -f1)
python sm/audit1_l1.py "$WD/smoke/RUN" "$WD/smoke/out_l0" "$H" "$WD/smoke/out_l1" > smoke_l1.log 2>&1; echo L1 $?
python sm/audit1_l1.py "$WD/smoke/RUN" "$WD/smoke/out_l0" deadbeef "$WD/smoke/out_l1b" > smoke_l1_badsha.log 2>&1; echo L1BAD $?
tail -5 smoke_build.log; tail -12 smoke_l0.log; tail -30 smoke_l1.log; cat smoke_l1_badsha.log
cat smoke/out_l0/l0_summary.json | head -60
