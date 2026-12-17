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
printf '%s\n' "$$" >run_online.pid
write_status() {
    rc=$?
    printf '%s\n' "$rc" >run_online.status.tmp
    mv run_online.status.tmp run_online.status
    exit "$rc"
}
trap 'exit 143' HUP INT TERM
trap write_status EXIT
echo "ONLINE_STARTING_WITH_RESOURCE_LOCK_ONLY"

"$py" -B -u run_online.py --lock-held "$@"
