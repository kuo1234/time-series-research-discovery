#!/usr/bin/env bash
# Post-seal orchestration. The evaluator bundles contain labels; run only on the original machine.
# Run from the experiment's code directory, after seal, ksel and counts.
set -euo pipefail
umask 077
set -a
. ../env.sh
set +a
test "$PWD" = "$WORK/code"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$TSB_SRC:$PWD"
eval_dir="$WORK/private/eval/U"
bundles="$eval_dir/bundles/U350"
scores="$eval_dir/scores/U350"
log="$WORK/logs/scoring.log"
test ! -e "$bundles"
test ! -e "$scores"
(cd "$TSB_SRC" && sha256sum --quiet -c "$TSB_SPEC/upstream.sha256")
"$PY" -B - <<'PY'
import hashlib, json
from pathlib import Path

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

gate = json.loads(Path("../public/u/release_gate.json").read_bytes())
assert gate["released"] and gate["M_passed"] and gate["D_status"] == "PASS"
assert gate["freeze_sha256"] == digest("../public/freeze.json") == "a9bbd07aa4b07f8ed5bedf6256f4332b94f5058adfa658a7d24587becd1f7009"
assert gate["confirm_agg_sha256"] == digest("../private/eval/confirm/agg.json")
assert gate["seal_confirm_sha256"] == digest("../private/pred/confirm/SEAL.json")
for name, expected in json.loads(Path("../public/freeze.json").read_bytes())["code_sha256"].items():
    assert digest(name) == expected, name
seal = json.loads(Path("../private/pred/U/SEAL.json").read_bytes())
assert seal["n0_replay"] == {"keys": 350, "identical": 350, "max_abs": 0}
assert not seal["counts"]["missing"]
PY
"$PY" -B evaluate.py references --stage U --procs 6
"$PY" -B evaluate_u.py counts
"$PY" -B evaluate_u.py bundles
test -s "$bundles/READY"
printf '%s bundles READY (orig only)\n' "$(date -u +%FT%TZ)" >> "$log"
nice -n 10 "$PY" -B tsb_worker_ctx.py --host orig --procs "${PROCS_ORIG:-12}" \
    --bundles "$bundles" --out "$scores" --claim "python3 $PWD/claim_u_ctx.py"
"$PY" -B merge_u_ctx.py "$WORK"
test -s "$scores/DONE"
printf '%s SCORING_END\n' "$(date -u +%FT%TZ)" >> "$log"
"$PY" -B evaluate_u.py events --procs 8
"$PY" -B aggregate.py u
"$PY" -B - <<'PY'
import csv
with open("../public/u/n0_replay.csv", newline="") as f:
    rows = list(csv.DictReader(f))
assert {r["scope"] for r in rows if r["check"] == "history"} >= {"U350", "U279"}
assert all(r["match"] == "1" for r in rows), "review baseline discrepancies before deciding"
print("N0 replay checks:", len(rows))
PY
"$PY" -B aggregate.py decide
