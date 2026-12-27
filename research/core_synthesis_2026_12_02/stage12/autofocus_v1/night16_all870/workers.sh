#!/usr/bin/env bash
# Run from night14 under detach.py. Each child reserves its own shared slot.
set -eu
umask 077
export NUMPY_MADVISE_HUGEPAGE=0
[[ "$1" =~ ^(native|alarm)$ && "$2" =~ ^[a-f0-9]{64}$ ]]
[[ "$3" =~ ^([1-9]|1[0-2])$ && "$4" =~ ^logs[0-9]+$ ]]
root=../night16_all870
out=$root/$4
mkdir "$out"
pids=()
for ((i=0;i<$3;i++)); do
    bash ../night10/run.sh "$root/score870.py" "$1" "$2" >"$out/$i" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
grep -h '^DONE ' "$out"/* || status=1
exit "$status"
