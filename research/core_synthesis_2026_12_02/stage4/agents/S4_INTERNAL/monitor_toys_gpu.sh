#!/usr/bin/env bash
set -u

AGENT="$HOME/core2612/S4_INTERNAL"
PIDFILE="$AGENT/logs/toys_gpu.pid"
LOG="$AGENT/logs/toys_gpu.monitor.log"
pid=$(cat "$PIDFILE")
while :; do
    state=$(ps -p "$pid" -o stat= 2>/dev/null | tr -d ' ')
    if [[ -z "$state" || "$state" == Z* ]]; then
        break
    fi
    printf '%s pid=%s state=%s ' "$(date -u +%FT%TZ)" "$pid" "$state" >> "$LOG"
    ps -p "$pid" -o etime=,comm= >> "$LOG" 2>/dev/null || true
    sleep 60
done
printf '%s pid=%s finished; exit_marker=' "$(date -u +%FT%TZ)" "$pid" >> "$LOG"
if [[ -f "$AGENT/logs/toys_gpu.exit" ]]; then
    cat "$AGENT/logs/toys_gpu.exit" >> "$LOG"
else
    printf 'missing\n' >> "$LOG"
fi
