#!/bin/bash
# sequential, paired training of the 5 arms x 3 seeds (PILOT_PROTOCOL §4-§5); GPU busy time is the sum of the per-run ledgers
cd ~/i98_adapter/pilot/code
source ~/vlm4ts_phase_r/venv/bin/activate
export I98_CORE_DIR=$HOME/i96_r1/code_v5
mkdir -p ../runs
for seed in 0 1 2; do
  for arm in MOR NONE STFT RAWD NUMONLY; do
    if [ ! -f ../runs/${arm}_s${seed}.json ]; then
      python train.py $arm $seed ../runs > ../runs/${arm}_s${seed}.log 2>&1
    fi
  done
done
echo ALLDONE > ../runs/ALLDONE
