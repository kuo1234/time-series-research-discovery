#!/usr/bin/env bash
set -eu

online="$(cd "$(dirname "$0")" && pwd)"
prefix="$(cd "$online/.." && pwd)"
source "$prefix/env.sh"
cd "$online"

exec 9>resource.lock
if ! flock -n 9; then
    echo "ONLINE_WAITING_FOR_RESOURCE_LOCK"
    while ! flock -n 9; do sleep 30; done
fi
echo "ONLINE_RESOURCE_LOCK_ACQUIRED"
echo "ONLINE_WAITING_FOR_IDLE_GPU_AND_20_GIB_HOST_MEMORY"
while ! awk '/MemAvailable:/{exit ($2 < 20971520)}' /proc/meminfo ||
      test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; do
    sleep 30
done
echo "ONLINE_RESOURCE_GATE_READY"

exec "$py" -B -u run_online.py --lock-held "$@"
