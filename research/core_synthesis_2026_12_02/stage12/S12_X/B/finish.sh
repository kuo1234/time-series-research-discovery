#!/bin/bash
# B v2 chain (fresh out_v2; refuses to resume from npz with another version/config/token SHA).
set -eu
source env.sh
cd B
rm -f exit.status
trap 'echo $? >exit.status' EXIT
CUDA_VISIBLE_DEVICES= "$py" test_sinkhorn.py
"$py" b_run.py
"$py" b_eval.py 5
"$py" fusion.py
"$py" legacy_rand.py
"$py" ../A/export.py B
"$py" b_report.py
