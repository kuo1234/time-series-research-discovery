#!/usr/bin/env bash
set -euo pipefail

if (($# < 3)); then
    printf 'usage: %s LOG_PATH COMMAND [ARG ...]\n' "$0" >&2
    exit 2
fi

log_path=$1
shift
log_dir=$(dirname "$log_path")
mkdir -p "$log_dir"

if ! command -v nohup >/dev/null 2>&1; then
    printf 'nohup is required\n' >&2
    exit 1
fi
if ! command -v setsid >/dev/null 2>&1; then
    printf 'setsid is required\n' >&2
    exit 1
fi

nohup setsid "$@" >>"$log_path" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" >"${log_path}.pid"
printf 'started pid=%s log=%s\n' "$pid" "$log_path"
