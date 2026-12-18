#!/bin/bash
# Part V label opening (main model, 2026-12-18). One-shot.
set -euo pipefail
V=$HOME/tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V
cd "$V"
test ! -e evaluation_metadata.csv
test -e evaluation_metadata.csv.HOLD_REVIEW4
test ! -e out/full/eval_review4
test "$(sha256sum eval_part_v.py | cut -c1-64)" = 0cab3bf7c7486e1fe226c14551fef6ede07d02cd94ffe3c9b05a76ad4a5aedb0
test "$(sha256sum run_part_v.py | cut -c1-64)" = 086bf42dbc2ba5fc5bdbe9a9aa36515bd7262c2245d91413c06aaf8534412e3c
if pgrep -u "$USER" -f 'python.*(run_part_v|eval_part_v)\.py' >/dev/null; then echo BUSY; exit 9; fi
mv evaluation_metadata.csv.HOLD_REVIEW4 evaluation_metadata.csv
s=$(sha256sum evaluation_metadata.csv | cut -c1-64)
echo "metadata sha=$s"
test "$s" = 63d6aaca1fb4752844c8297a2befbfec74ca5e3cc383259f0da58b38e2a2fa77
cd ../../S12_X
source env.sh
export CUDA_VISIBLE_DEVICES=""
date "+start %F %T"
nohup setsid "$py" -B -u ../S12_FUSE/V/eval_part_v.py > "$V/eval_open_20261218.log" 2>&1 < /dev/null &
echo $! > "$V/eval_open_20261218.pid"
echo "launched pid $(cat "$V/eval_open_20261218.pid")"
