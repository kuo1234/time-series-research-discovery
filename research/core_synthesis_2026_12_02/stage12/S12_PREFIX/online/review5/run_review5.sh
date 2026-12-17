#!/usr/bin/env bash
# Opus ONLINE review-5 sequence on lab (one resource.lock for the whole chain):
#   CPU tests -> label-free cost gates -> GPU future replacement -> full v3.
set -eu
online="$(cd "$(dirname "$0")/.." && pwd)"
prefix="$(cd "$online/.." && pwd)"
source "$prefix/env.sh"
cd "$online"
if pgrep -f "[r]un_online.py --lock-held --out-dir out/full_e1_synthetic_v2" >/dev/null; then
    echo "REVIEW5_REFUSED_V2_STILL_RUNNING"; exit 75
fi
exec 9>resource.lock
flock -n 9 || { echo "ONLINE_RESOURCE_LOCK_BUSY"; exit 75; }
status=out/review5.status
printf '%s\n' "$$" >out/review5.pid
trap 'rc=$?; printf "%s %s\n" "$rc" "$(date -u +%FT%TZ)" >"$status"; exit "$rc"' EXIT
trap 'exit 143' HUP INT TERM

CUDA_VISIBLE_DEVICES= "$py" -B -m unittest test_review5 test_online test_online_runner
CUDA_VISIBLE_DEVICES= "$py" -B test_runtime_parity.py
CUDA_VISIBLE_DEVICES= "$py" -B "$prefix/test_prefix.py"

for gate in "review5_k1500_self 1500 --self-only" "review5_k256_cross 256"; do
    set -- $gate
    if [ ! -s "out/$1/preflight.json" ]; then
        "$py" -B -u run_preflight.py --out-dir "out/$1" --k "$2" ${3:-}
        sha256sum "out/$1/preflight.json" >"out/$1/SHA256SUMS"
    fi
done

if [ ! -s out/review5_future_replacement.json ]; then
    "$py" -B -u future_replacement_gpu.py --out out/review5_future_replacement.json
fi

"$py" -B -u run_online.py --lock-held --out-dir out/full_e1_synthetic_v3 \
    --self-gate out/review5_k1500_self --cross-gate out/review5_k256_cross
sha256sum out/full_e1_synthetic_v3/{manifest.json,results.csv,events.csv,windows.csv.gz} \
    >out/full_e1_synthetic_v3/SHA256SUMS
echo REVIEW5_DONE
