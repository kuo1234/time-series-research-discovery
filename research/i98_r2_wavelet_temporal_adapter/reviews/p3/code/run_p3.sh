#!/bin/bash
# P3 R4 training, 3 seeds sequential (P3_PROTOCOL §3)
cd ~/i98_adapter/p3/code
source ~/vlm4ts_phase_r/venv/bin/activate
export I98_CORE_DIR=$HOME/i96_r1/code_v5 PYTHONPATH=$HOME/i98_adapter/pilot/code:$HOME/i98_adapter/p2/code:$HOME/i98_adapter/p3/code
mkdir -p ../runs
for seed in 0 1 2; do
  [ -f ../runs/R4_s${seed}.json ] || python p3_train.py R4 $seed ../runs > ../runs/R4_s${seed}.log 2>&1
done
echo ALLDONE > ../runs/ALLDONE
