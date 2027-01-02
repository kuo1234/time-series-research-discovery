#!/usr/bin/env bash
# Run on the scoring host from night14, after the commitment is public.
set -euo pipefail
umask 077
pin=$1
workers=$2
log=$3
[[ "$pin" =~ ^[0-9a-f]{64}$ && "$workers" =~ ^([1-9]|1[0-2])$ ]]
mkdir "$log"
pids=()
for ((i=0;i<workers;i++)); do
    bash run.sh rank14.py "$pin" >"$log/$i" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
grep -h '^DONE ' "$log"/* || true
exit "$failed"
