#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
root=tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_X
line=${1:?A or B}
case "$line" in A|B) ;; *) exit 2;; esac
until ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ConnectTimeout=15 kuo "cd $root/$line && while ! test -s exit.status; do sleep 30; done; cat exit.status; tail -8 finish.log"; do sleep 10; done
until rsync -a --include='*.md' --include='*.csv' --include='*.json*' --include='*.npz' --include='*.png' --include='*.log' --exclude='*' "kuo:$root/$line/" "$line/"; do sleep 10; done
