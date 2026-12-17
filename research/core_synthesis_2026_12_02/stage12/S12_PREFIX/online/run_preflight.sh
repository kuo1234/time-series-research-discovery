#!/usr/bin/env bash
set -eu

online="$(cd "$(dirname "$0")" && pwd)"
prefix="$(cd "$online/.." && pwd)"
source "$prefix/env.sh"
cd "$online"
exec 9>resource.lock
flock -n 9 || { echo "RESOURCE_LOCK_BUSY"; exit 75; }
test ! -e out/preflight/preflight.json
printf '%s\n' "$$" >run.pid
trap 'rc=$?; printf "%s\n" "$rc" >run.status.tmp; mv run.status.tmp run.status; exit "$rc"' EXIT

CUDA_VISIBLE_DEVICES= "$py" -B -m unittest -v test_online.py
CUDA_VISIBLE_DEVICES= "$py" -B test_runtime_parity.py
CUDA_VISIBLE_DEVICES= "$py" -B "$prefix/test_prefix.py"
while ! awk '/MemAvailable:/{exit ($2 < 20971520)}' /proc/meminfo ||
      test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; do
    sleep 30
done
"$py" -B -u run_preflight.py --out-dir out/preflight
sha256sum out/preflight/preflight.json >out/preflight/SHA256SUMS
echo "PREFLIGHT_DONE; inspect cost gate before starting E1 scoring"
