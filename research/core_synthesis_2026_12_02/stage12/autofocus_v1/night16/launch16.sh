#!/usr/bin/env bash
set -euo pipefail
umask 077
export NUMPY_MADVISE_HUGEPAGE=0
pin=$1
workers=$2
[[ "$pin" =~ ^[0-9a-f]{64}$ && "$workers" =~ ^([1-9]|1[0-2])$ && "$3" =~ ^logs[0-9]+$ ]]
dest=../night16/$3
mkdir "$dest"
pids=()
for ((i=0;i<workers;i++)); do
    bash ../night10/run.sh ../night16/native16.py worker "$pin" >"$dest/$i" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
grep -h '^DONE ' "$dest"/* || true
exit "$failed"
