#!/usr/bin/env bash
# AUDIT-2 synthetic end-to-end smoke (fake RUN only; never touches real data).
set -uo pipefail
REAL=$HOME/vlm4ts_phase_r; WD=$(pwd); source $REAL/venv/bin/activate; export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg
python smoke2_build.py "$WD" "$REAL" > smoke2_build.log 2>&1; echo BUILD $?
python audit2_f.py l0 "$WD/smoke2/RUN" "$WD/smoke2/token_manifest.json" "$WD/smoke2/rr" "$WD/smoke2/l0" > smoke2_l0.log 2>&1; echo L0 $?
H=$(sha256sum smoke2/l0/l0_manifest.json | cut -d' ' -f1)
T0=$(date +%s); python audit2_f.py l1 "$WD/smoke2/RUN" "$WD/smoke2/token_manifest.json" "$WD/smoke2/l0" "$H" "$WD/smoke2/l1" 9 > smoke2_l1.log 2>&1; echo L1 $? WALL $(( $(date +%s) - T0 ))
python audit2_f.py l1 "$WD/smoke2/RUN" "$WD/smoke2/token_manifest.json" "$WD/smoke2/l0" deadbeef "$WD/smoke2/l1b" > smoke2_l1_bad.log 2>&1; echo L1BAD $?
tail -3 smoke2_build.log; tail -4 smoke2_l0.log; tail -45 smoke2_l1.log
