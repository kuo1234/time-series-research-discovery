#!/bin/bash
set -eu
source env.sh
cd A
trap 'echo $? >exit.status' EXIT
tail --pid="$1" -f /dev/null
grep -qx DONE resume.log
"$py" audit.py
"$py" a_eval.py 5
"$py" a_report.py
"$py" export.py A
