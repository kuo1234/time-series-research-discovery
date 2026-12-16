#!/bin/bash
set -eu
source env.sh
cd B
trap 'echo $? >exit.status' EXIT
tail --pid="$1" -f /dev/null
grep -qx DONE ../A/resume.log
CUDA_VISIBLE_DEVICES= "$py" test_sinkhorn.py
"$py" b_run.py
"$py" b_eval.py 5
"$py" b_report.py
"$py" ../A/export.py B
