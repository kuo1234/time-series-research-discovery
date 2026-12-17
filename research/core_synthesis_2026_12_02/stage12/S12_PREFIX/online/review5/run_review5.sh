#!/usr/bin/env bash
# Opus ONLINE review-5/6 sequence on lab (one resource.lock for the whole chain):
#   CPU tests -> label-free cost gates (content-validated) -> GPU future
#   replacement (strictly validated, atomic approval) -> full run.
# Review 6 §4.2: a non-empty file is never evidence. Existing evidence that fails
# validation stops the chain (exit 3); it is never overwritten or skipped.
# REVIEW6_EVIDENCE_ONLY=1 stops after the approval is written.
set -eu
online="$(cd "$(dirname "$0")/.." && pwd)"
prefix="$(cd "$online/.." && pwd)"
source "$prefix/env.sh"
cd "$online"
tag="${REVIEW_TAG:-review6}"
out_dir="${REVIEW_OUT_DIR:-out/full_e1_synthetic_v4}"
fr="out/${tag}_future_replacement.json"
approval="out/${tag}_approval.json"
if pgrep -f "[r]un_online.py --lock-held --out-dir out/full_e1_synthetic_v" >/dev/null; then
    echo "REVIEW_REFUSED_FULL_RUN_ACTIVE"; exit 75
fi
exec 9>resource.lock
flock -n 9 || { echo "ONLINE_RESOURCE_LOCK_BUSY"; exit 75; }
status="out/${tag}.status"
printf '%s\n' "$$" >"out/${tag}.pid"
trap 'rc=$?; printf "%s %s\n" "$rc" "$(date -u +%FT%TZ)" >"$status"; exit "$rc"' EXIT
trap 'exit 143' HUP INT TERM

CUDA_VISIBLE_DEVICES= "$py" -B -m unittest test_review6 test_review5 test_online test_online_runner
CUDA_VISIBLE_DEVICES= "$py" -B test_runtime_parity.py
CUDA_VISIBLE_DEVICES= "$py" -B "$prefix/test_prefix.py"

for gate in "review5_k1500_self 1500 --self-only" "review5_k256_cross 256"; do
    set -- $gate
    if [ ! -e "out/$1/preflight.json" ]; then
        "$py" -B -u run_preflight.py --out-dir "out/$1" --k "$2" ${3:-}
        sha256sum "out/$1/preflight.json" >"out/$1/SHA256SUMS"
    fi
    sha256sum -c "out/$1/SHA256SUMS"   # paths inside are relative to online/
done
CUDA_VISIBLE_DEVICES= "$py" -B -c "
import json; from pathlib import Path
from online_contracts import validate_cost_gates; from run_preflight import file_sha, read_cohort
rows = read_cohort(json.loads(Path('config.json').read_text()))
longest = max(rows, key=lambda r: (int(r['T']), r['id']))
validate_cost_gates('out/review5_k1500_self/preflight.json', 'out/review5_k256_cross/preflight.json',
    expected_preflight_sha=file_sha('run_preflight.py'), expected_config_sha=file_sha('config.json'),
    expected_cohort_sha=file_sha('cohort.csv'), expected_target_id=longest['id'])
print('COST_GATES_VALID')"

if [ -e "$fr" ]; then
    "$py" -B approval.py check --fr "$fr"          # invalid/stale/truncated -> exit 3
else
    "$py" -B -u future_replacement_gpu.py --out "$fr"   # FAIL -> nonzero exit
fi
"$py" -B approval.py approve --fr "$fr" --approval "$approval"
"$py" -B approval.py verify --fr "$fr" --approval "$approval"
if [ "${REVIEW6_EVIDENCE_ONLY:-0}" = 1 ]; then echo REVIEW6_EVIDENCE_DONE; exit 0; fi

"$py" -B -u run_online.py --lock-held --out-dir "$out_dir" \
    --self-gate out/review5_k1500_self --cross-gate out/review5_k256_cross \
    --future-replacement "$fr" --approval "$approval"
sha256sum "$out_dir"/{manifest.json,results.csv,events.csv,windows.csv.gz} \
    >"$out_dir/SHA256SUMS"
echo REVIEW_DONE
