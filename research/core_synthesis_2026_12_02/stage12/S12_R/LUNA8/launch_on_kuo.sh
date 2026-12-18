#!/usr/bin/env bash
set -euo pipefail

W="${LUNA8_WORK:-$HOME/explore_2612/S12_LUNA8}"
X="$HOME/tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_X"
WEIGHTS="$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
EXPECTED_WEIGHTS_SHA=8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba
EXPECTED_PLAN_SHA=18ce8eb9ac102a7251e36f477382cf8852c35e9e687a3d19864de24fbed7ce5b

cd "$X"
source env.sh
export TSRD_REPO="$HOME/tsrd-core"
export MPLCONFIGDIR="$W/mpl" TMPDIR="$W/tmp" XDG_CACHE_HOME="$W/cache_xdg"
export PYTHONPATH="$PWD/A:$PWD/B:$PWD/lib:$HOME/core2612/S7/code:$PYTHONPATH"
mkdir -p "$W/smoke" "$W/full"

refuse() {
    printf '%s\n' "$*" | tee "$W/launch_refusal.txt"
    exit 3
}
on_error() {
    code=$?
    trap - ERR
    "$py" - "$W" "$code" "${BASH_LINENO[0]:-0}" <<'PY'
import json, sys, time
from pathlib import Path
Path(sys.argv[1], "launcher_status.json").write_text(json.dumps({
    "phase": "error",
    "exit_code": int(sys.argv[2]),
    "line": int(sys.argv[3]),
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}, indent=2) + "\n")
PY
    exit "$code"
}
trap on_error ERR
test ! -e "$W/launch_refusal.txt" || refuse "REFUSE: prior launch refusal exists"
test -z "$(find "$W/smoke" -mindepth 1 -maxdepth 1 -print -quit)" \
    || refuse "REFUSE: smoke directory is not empty"
test -z "$(find "$W/full" -mindepth 1 -maxdepth 1 -print -quit)" \
    || refuse "REFUSE: full directory is not empty"
test "$(sha256sum "$W/PLAN.md" | awk '{print $1}')" = "$EXPECTED_PLAN_SHA" \
    || refuse "REFUSE: PLAN SHA mismatch"
"$py" - "$W" "smoke_running" <<'PY'
import json, sys, time
from pathlib import Path
Path(sys.argv[1], "launcher_status.json").write_text(json.dumps({
    "phase": sys.argv[2], "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")
}, indent=2) + "\n")
PY

nohup setsid "$py" "$W/runner.py" --mode smoke --work "$W" \
    >"$W/smoke/run.log" 2>&1 </dev/null &
smoke_pid=$!
printf '%s\n' "$smoke_pid" >"$W/smoke/run.pid"
wait "$smoke_pid"

"$py" - "$W" "$WEIGHTS" "$EXPECTED_WEIGHTS_SHA" "$EXPECTED_PLAN_SHA" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path

work, weights, expected_weights = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()

status = json.loads((work / "smoke/status.json").read_text())
proof = json.loads((work / "smoke/smoke_status.json").read_text())
assert status["mode"] == "smoke" and status["phase"] == "complete"
assert status["labels_loaded"] is False and status["cohort_count"] == 450
assert proof["all_checks_passed"] is True and proof["phase"] == "complete"
assert proof["runner_sha256"] == sha(work / "runner.py")
assert proof["plan_sha256"] == sha(work / "PLAN.md")
assert proof["plan_sha256"] == sys.argv[4]
assert proof["weights_sha256"] == expected_weights == sha(weights)
assert len(proof["selected_ids"]) == len(proof["b0"]) == 3
b0_by_id = {row["id"]: row for row in proof["b0"]}
assert set(b0_by_id) == set(proof["selected_ids"])
for row in proof["b0"]:
    assert row["b0_exact_match"] and row["b0_same_shape"] and row["b0_same_finite_mask"]
    assert row["b0_max_abs_diff"] == 0
    assert row["b0_finite_points"] == row["b0_length"] == row["b0_timing"]["T"]
assert len(proof["new_arms"]) == 6
assert {(a["id"], a["arm"]) for a in proof["new_arms"]} == {
    (sid, arm) for sid in proof["selected_ids"] for arm in ("S240_S120", "W480_S120")
}
for arm in proof["new_arms"]:
    length = arm["T"]
    assert arm["id"] in proof["selected_ids"]
    assert arm["length"] == arm["covered_points"] == arm["finite_points"] == length
    assert arm["x_sha256"] == b0_by_id[arm["id"]]["x_sha256"]
    assert arm["coverage_mask_sha256"] == hashlib.sha256(bytes([1]) * length).hexdigest()
    assert len(arm["coverage_mask_sha256"]) == len(arm["points_sha256"]) == 64
    assert len(arm["starts_sha256"]) == len(arm["legal_reference_counts_sha256"]) == 64
    assert arm["scored_query_views"] > 0 and arm["legal_reference_min_scored_queries"] > 0
    assert arm["scored_query_views"] + arm["zero_legal_query_views"] == arm["n_views"]
    right = length // 60 * 60
    n_candidates = len(range(arm["train_end"], right - 240 + 1, 60))
    assert arm["candidate_windows"] == n_candidates > 0
    assert arm["K"] == arm["selected_windows"] == (n_candidates + 99) // 100
    assert arm["all_candidate_windows_finite"]
(work / "launcher_status.json").write_text(json.dumps({
    "phase": "smoke_passed_preflight",
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "runner_sha256": proof["runner_sha256"],
    "plan_sha256": proof["plan_sha256"],
    "weights_sha256": proof["weights_sha256"],
}, indent=2, sort_keys=True) + "\n")
print("SMOKE_PROOF_VALID")
PY

apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null)" \
    || refuse "REFUSE: cannot query active GPU processes"
test -z "${apps//[[:space:]]/}" || refuse "REFUSE: GPU compute processes are active: $apps"
free_bytes="$("$py" -c 'import torch; print(torch.cuda.mem_get_info()[0])')" \
    || refuse "REFUSE: cannot query CUDA memory"
test "$free_bytes" -ge $((6 * 1024 * 1024 * 1024)) || refuse "REFUSE: less than 6 GiB free CUDA memory: $free_bytes"
apps="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null)" \
    || refuse "REFUSE: cannot re-query active GPU processes"
test -z "${apps//[[:space:]]/}" || refuse "REFUSE: GPU compute processes appeared before launch: $apps"

{
    date -Is
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
} >"$W/GPU_PREFLIGHT.txt" 2>&1

nohup setsid "$py" "$W/runner.py" --mode full --work "$W" \
    >>"$W/full/run.log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" >"$W/full/run.pid"
"$py" - "$W" "$pid" "$free_bytes" "$EXPECTED_WEIGHTS_SHA" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path

work, pid, free, weights = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
record = {
    "phase": "full_launched",
    "pid": pid,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "gpu_free_bytes_before_launch": free,
    "other_compute_processes_before_launch": 0,
    "runner_sha256": sha(work / "runner.py"),
    "plan_sha256": sha(work / "PLAN.md"),
    "weights_sha256": weights,
    "per_process_memory_fraction": 0.25,
    "fraction_sum_with_this_process": 0.25,
}
(work / "full/launch.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
(work / "launcher_status.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
print(json.dumps(record, sort_keys=True))
PY
