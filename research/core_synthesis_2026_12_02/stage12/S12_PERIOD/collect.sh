#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
remote=explore_2612/S12_PERIOD
ssh -q -o ServerAliveInterval=45 lab 'cd ~/explore_2612/S12_PERIOD
tail --pid="$(cat controller.pid)" -f /dev/null
tail -8 run.log
grep -q "^exit=0 " exit.status && sha256sum -c outputs.sha256'
mkdir -p incoming
scp -q "lab:$remote/REPORT.md" "lab:$remote/results.json" "lab:$remote/series.csv" \
    "lab:$remote/outputs.sha256" incoming/
(cd incoming && shasum -a 256 -c outputs.sha256)
mv incoming/{REPORT.md,results.json,series.csv,outputs.sha256} .
rmdir incoming
