#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$HERE/.." && pwd)"
CACHE="$HOME/layer_cache_s12_layer"
LOCK="$CACHE/run_layers.lock"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"
LOG="$HERE/run-$RUN_ID.log"
STATUS="$HERE/run-$RUN_ID.exit"
PIDFILE="$HERE/run-$RUN_ID.pid"

mkdir -p "$CACHE"
if pgrep -af '[p]ython.* LAYER/run_layers\.py' >/dev/null; then
    echo "refusing to start: a run_layers.py process already exists" >&2
    exit 75
fi

nohup setsid bash -c '
set +e
root=$1
lock=$2
status=$3
rc=0
exec 9>"$lock"
if ! flock -n 9; then
    rc=75
else
    cd "$root" || rc=$?
    if [ "$rc" -eq 0 ]; then
        source env.sh
        rc=$?
    fi
    if [ "$rc" -eq 0 ]; then
        "$py" LAYER/run_layers.py
        rc=$?
    fi
fi
tmp="$status.tmp.$$"
printf "%s\n" "$rc" > "$tmp" && mv "$tmp" "$status"
exit "$rc"
' _ "$ROOT" "$LOCK" "$STATUS" >"$LOG" 2>&1 </dev/null &

pid=$!
printf "%s\n" "$pid" > "$PIDFILE"
printf 'run_id=%s\npid=%s\nlog=%s\nstatus=%s\n' "$RUN_ID" "$pid" "$LOG" "$STATUS"
