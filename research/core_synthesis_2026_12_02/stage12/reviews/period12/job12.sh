#!/usr/bin/env bash
# Lab entry point. No data download, network call or scoring against truth.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>job.lock
flock -n 9 || { echo "Job already running" >&2; exit 1; }
test ! -e period12.npz
sha256sum -c SOURCES.sha256
test -f ../S12_PERIOD/model.pt
test -x ../S7_SRC_RERUN/venv/bin/python
case "${1:-}" in
    prepare)
        test ! -e draw.json
        bash run.sh test12.py
        P12_MODE=prepare bash run.sh lab12.py
        exit 0
        ;;
    run|resume)
        test -s draw.json
        test -s period12.lock
        [[ ${2:-} =~ ^[0-9a-f]{64}$ ]]
        export P12_LOCK="$2"
        if [[ $1 == run ]]; then
            test ! -e smoke.json
            test ! -d cache12
        fi
        ;;
    *) echo "Use prepare, run LOCK_SHA or resume LOCK_SHA" >&2; exit 2 ;;
esac
P12_MODE=smoke bash run.sh lab12.py
P12_MODE=run bash run.sh lab12.py
sha256sum period12.npz | tee period12.sha256
