#!/bin/bash
# sequential paired training of the 6 P2 arms x 3 seeds (P2_PROTOCOL §4.2); GPU busy time = sum of the per-run ledgers
cd ~/i98_adapter/p2/code
source ~/vlm4ts_phase_r/venv/bin/activate
export I98_CORE_DIR=$HOME/i96_r1/code_v5 PYTHONPATH=$HOME/i98_adapter/pilot/code:$HOME/i98_adapter/p2/code
mkdir -p ../runs
for seed in 0 1 2; do
  for arm in A1 A2 A3 A4 A5 A6; do
    if [ ! -f ../runs/${arm}_s${seed}.json ]; then
      python p2_train.py $arm $seed ../runs > ../runs/${arm}_s${seed}.log 2>&1
    fi
  done
done
echo ALLDONE > ../runs/ALLDONE
