#!/usr/bin/env bash
# Run on the isolated scoring host. Each scorer reserves one slot independently.
set -euo pipefail
umask 077
pin=${1:?pinned roster digest}
phase=${2:?quick, primary, full or vus}
jobs=${3:?worker count}
[[ "$pin" =~ ^[0-9a-f]{64}$ && "$jobs" =~ ^[1-6]$ ]]
case "$phase" in
    quick) modes=() ;;
    primary) modes=(primary) ;;
    full) modes=(primary full) ;;
    vus) modes=(primary full vus) ;;
    *) exit 2 ;;
esac
log=$(mktemp -d "${phase}_logs.XXXXXXXX")
echo "logs $log"
pids=()
for ((i=0;i<jobs;i++)); do
    bash run.sh rankwork.py "$phase" "$pin" > "$log/$i" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
((failed==0)) || exit 1
bash run.sh ranktables.py tables "$pin" "report_$phase" "${modes[@]}"
