#!/usr/bin/env bash
set -eu

online="$(cd "$(dirname "$0")" && pwd)"
prefix="$(cd "$online/.." && pwd)"
out_dir="${PREFLIGHT_OUT_DIR:-out/preflight}"
k="${PREFLIGHT_K:-16}"
self_only="${PREFLIGHT_SELF_ONLY:-0}"
source "$prefix/env.sh"
cd "$online"
exec 9>resource.lock
flock -n 9 || { echo "RESOURCE_LOCK_BUSY"; exit 75; }
test ! -e "$out_dir/preflight.json"
printf '%s\n' "$$" >run.pid
trap 'rc=$?; printf "%s\n" "$rc" >run.status.tmp; mv run.status.tmp run.status; exit "$rc"' EXIT

CUDA_VISIBLE_DEVICES= "$py" -B -m unittest -v test_online.py
CUDA_VISIBLE_DEVICES= "$py" -B test_runtime_parity.py
CUDA_VISIBLE_DEVICES= "$py" -B "$prefix/test_prefix.py"
while ! awk '/MemAvailable:/{exit ($2 < 20971520)}' /proc/meminfo ||
      test -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; do
    sleep 30
done
args=(--out-dir "$out_dir" --k "$k")
if [ "$self_only" = 1 ]; then args+=(--self-only); fi
"$py" -B -u run_preflight.py "${args[@]}"
sha256sum "$out_dir/preflight.json" >"$out_dir/SHA256SUMS"
echo "PREFLIGHT_DONE; inspect cost gate before starting E1 scoring"
