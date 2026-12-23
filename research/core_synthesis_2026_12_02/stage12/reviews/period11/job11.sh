#!/usr/bin/env bash
# Foreground runner on lab. One GPU, no network or raw clinical data.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>job.lock
flock -n 9 || { echo "Job already running" >&2; exit 1; }
test ! -e period11.npz
sha256sum -c SOURCES.sha256
test -f ../S12_PERIOD/model.pt
test -x ../S7_SRC_RERUN/venv/bin/python
case "${1:-start}" in
    start)
        test ! -e smoke.json
        bash run.sh test11.py
        P11_MODE=smoke bash run.sh gpu11.py
        ;;
    resume)
        test -s smoke.json
        ;;
    *) echo "Expected start or resume" >&2; exit 2 ;;
esac
P11_MODE=run bash run.sh gpu11.py
sha256sum period11.npz | tee period11.sha256
