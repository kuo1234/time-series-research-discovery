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
status_base="${out_dir%/}"
mkdir -p "$(dirname "$status_base")"
printf '%s\n' "$$" >"${status_base}.run.pid"
write_status() {
    rc=$?
    printf '%s\n' "$rc" >"${status_base}.run.status.tmp"
    mv "${status_base}.run.status.tmp" "${status_base}.run.status"
    exit "$rc"
}
trap 'exit 143' HUP INT TERM
trap write_status EXIT
test ! -e "$out_dir/preflight.json"

CUDA_VISIBLE_DEVICES= "$py" -B -m unittest -v test_online.py
CUDA_VISIBLE_DEVICES= "$py" -B test_runtime_parity.py
CUDA_VISIBLE_DEVICES= "$py" -B "$prefix/test_prefix.py"
args=(--out-dir "$out_dir" --k "$k")
if [ "$self_only" = 1 ]; then args+=(--self-only); fi
"$py" -B -u run_preflight.py "${args[@]}"
sha256sum "$out_dir/preflight.json" >"$out_dir/SHA256SUMS"
echo "PREFLIGHT_DONE; inspect cost gate before starting E1 scoring"
