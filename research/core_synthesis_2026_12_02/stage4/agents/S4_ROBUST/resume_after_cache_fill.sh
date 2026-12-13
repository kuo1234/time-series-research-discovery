#!/usr/bin/env bash
# Wait for the currently running shards, fill only the authorized cache whitelist,
# then resume scoring sequentially (never more than one S4_ROBUST GPU runner).
set -euo pipefail

root="$HOME/core2612/S4_ROBUST"
ledger="$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl"
locks="$HOME/core2612/S4_LEDGER"
cache_log="$root/local_only_cache_fill.log"
max_full_runs=8
cd "$root"
exec >> "$root/cache_fill_resume.log" 2>&1

gpu_count() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'NF { n++ } END { print n+0 }'
}

available_ram_gb() {
  free -g | awk 'NR==2 { print $7 }'
}

wait_until_current_slots_release() {
  while [[ -d "$locks/gpu_slot4.lock" || -d "$locks/gpu_slot5.lock" ]]; do
    echo "$(date -u +%FT%TZ) waiting for current slot4/5 jobs to release"
    sleep 30
  done
}

choose_ready_slot() {
  local s
  for s in 4 5; do
    if [[ ! -d "$locks/gpu_slot${s}.lock" ]] \
      && [[ "$(gpu_count)" -lt 6 ]] \
      && [[ "$(available_ram_gb)" -ge 20 ]]; then
      echo "$s"
      return 0
    fi
  done
  return 1
}

wait_for_ready_slot() {
  local slot=""
  while [[ -z "$slot" ]]; do
    slot="$(choose_ready_slot || true)"
    if [[ -z "$slot" ]]; then
      echo "$(date -u +%FT%TZ) waiting for a free authorized GPU slot/resource capacity" >&2
      sleep 30
    fi
  done
  echo "$slot"
}

scored_count() {
  "$HOME/vlm4ts_phase_r/venv/bin/python3" - <<'PY'
import csv
from pathlib import Path
root = Path.home() / "core2612/S4_ROBUST"
names = set()
merged = root / "robust_full.csv"
if merged.exists():
    with merged.open(newline="") as f:
        names.update(r["series"] for r in csv.DictReader(f))
else:
    for tag in ("full0", "full1"):
        p = root / f"robust_{tag}.csv"
        if p.exists():
            with p.open(newline="") as f:
                names.update(r["series"] for r in csv.DictReader(f))
print(len(names))
PY
}

expected_count() {
  "$HOME/vlm4ts_phase_r/venv/bin/python3" - <<'PY'
import csv
from pathlib import Path
path = Path.home() / "core2612/S4_ROBUST/e20_list.csv"
with path.open(newline="") as f:
    names = {r["name"] for r in csv.DictReader(f)}
print(len(names))
PY
}

wait_for_e20_sc0() {
  local result
  while true; do
    set +e
    result="$("$HOME/vlm4ts_phase_r/venv/bin/python3" - <<'PY'
import csv
from pathlib import Path
root = Path.home() / "core2612/S4_ROBUST"
codes = ("164_Stock_id_16", "166_Stock_id_18", "259_TAO_id_3",
         "287_TODS_id_1", "293_TODS_id_7", "294_TODS_id_8", "295_TODS_id_9")
with (root / "e20_list.csv").open(newline="") as f:
    names = {r["name"] for r in csv.DictReader(f)}
expected = {n for n in names if n.startswith(codes)}
if len(expected) != 7:
    raise SystemExit(f"expected seven corrected E20 names, found {len(expected)}")
p = Path.home() / "core2612/S4_MAIN/lab_remote/code/e20_sc0.csv"
if not p.exists():
    raise SystemExit("e20_sc0.csv not present yet")
try:
    with p.open(newline="") as f:
        found = {r["series"] for r in csv.DictReader(f)}
except (OSError, csv.Error, KeyError):
    raise SystemExit("e20_sc0.csv is currently being written")
missing = expected - found
if missing:
    raise SystemExit("e20_sc0.csv still missing: " + ",".join(sorted(missing)))
print("complete")
PY
)"
    local rc=$?
    set -e
    if ! pgrep -af '[e]20_equal_count.py' >/dev/null; then
      if [[ "$rc" -eq 0 ]]; then
        echo "$(date -u +%FT%TZ) e20_sc0.csv has all seven corrected rows and its CPU job exited"
        return 0
      fi
      echo "$(date -u +%FT%TZ) ERROR E20 CPU job exited before all seven rows appeared: $result"
      return 1
    fi
    if [[ "$rc" -eq 0 ]]; then
      echo "$(date -u +%FT%TZ) e20_sc0 rows are present; waiting for CPU job to exit"
    else
      echo "$(date -u +%FT%TZ) waiting for complete e20_sc0.csv: $result"
    fi
    sleep 30
  done
}

verify_fill() {
  "$HOME/vlm4ts_phase_r/venv/bin/python3" - "$ledger" <<'PY'
import csv, json, sys
from pathlib import Path
root = Path.home() / "core2612/S4_ROBUST"
ledger = Path(sys.argv[1])
manifest = json.loads((root / "local_only_cache_fill_manifest.json").read_text())
with (root / "e20_local_only_series.csv").open(newline="") as f:
    allowed = {r["series"] for r in csv.DictReader(f)}
assert manifest["purpose"] == "E20 local-only series remote cache fill"
assert manifest["forward_cap"] == 18000
assert manifest["cumulative_authorized_forwards"] <= 18000
assert manifest["cumulative_authorized_forwards"] == (
    manifest["prior_authorized_forwards"] + manifest["n_forward"]
)
assert manifest["authorized_series"] == 41
assert len(manifest["verified_cache_files"]) == 41
assert {r["series"] for r in manifest["cache_records"]} <= allowed
assert {r["series"] for r in manifest["verified_cache_files"]} == allowed
assert manifest["ledger_records_verified"] == len(manifest["cache_records"])
print("cache fill verified", manifest["n_forward"], "forwards;",
      len(manifest["cache_records"]), "ledger records")
PY
}

archive_attempt_files() {
  local tag="$1" suffix="$2"
  for ext in skipped.csv manifest.json; do
    local f="$root/robust_${tag}_${ext}"
    if [[ -f "$f" ]]; then
      mv "$f" "$root/robust_${tag}_${ext%.*}_${suffix}.${ext##*.}"
    fi
  done
}

echo "$(date -u +%FT%TZ) orchestrator started; no GPU work until current locks release"
wait_until_current_slots_release

fill_slot="$(wait_for_ready_slot)"
echo "$(date -u +%FT%TZ) starting authorized cache fill on slot${fill_slot}"
if ! bash "$root/run_cache_fill_gpu.sh" "$fill_slot" >> "$cache_log" 2>&1; then
  echo "$(date -u +%FT%TZ) ERROR cache-fill runner failed; stopping without resuming scoring"
  exit 1
fi
if ! verify_fill; then
  echo "$(date -u +%FT%TZ) ERROR cache-fill audit failed; stopping without resuming scoring"
  exit 1
fi

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
archive_attempt_files full0 "pre_cache_fill_${stamp}"
archive_attempt_files full1 "pre_cache_fill_${stamp}"

if [[ -f "$root/robust_full.csv" ]]; then
  mv "$root/robust_full.csv" "$root/robust_full_pre_cache_fill_${stamp}.csv"
fi
"$HOME/vlm4ts_phase_r/venv/bin/python3" "$root/merge_results.py" \
  --out "$root/robust_full.csv" "$root/robust_full0.csv" "$root/robust_full1.csv"
target="$(expected_count)"
if [[ "$target" -ne 289 ]]; then
  echo "$(date -u +%FT%TZ) ERROR expected 289 DEV-A series, observed $target"
  exit 1
fi
echo "$(date -u +%FT%TZ) merged scored rows; target=$target actual=$(scored_count)"

for cycle in $(seq 1 "$max_full_runs"); do
  current="$(scored_count)"
  if [[ "$current" -ge "$target" ]]; then
    echo "$(date -u +%FT%TZ) full DEV-A target reached: $current/$target"
    break
  fi
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  archive_attempt_files full "before_cycle${cycle}_${stamp}"
  slot="$(wait_for_ready_slot)"
  echo "$(date -u +%FT%TZ) full scoring cycle $cycle/$max_full_runs on slot${slot}; scored=$current/$target"
  set +e
  bash "$root/run_robust_gpu.sh" "$slot" full e20_list.csv >> "$root/robust_full.log" 2>&1
  rc=$?
  set -e
  current="$(scored_count)"
  echo "$(date -u +%FT%TZ) full scoring cycle $cycle exit=$rc; scored=$current/$target"
done

current="$(scored_count)"
status="partial"
if [[ "$current" -ge "$target" ]]; then status="complete"; fi
if ! wait_for_e20_sc0; then
  echo "$(date -u +%FT%TZ) ERROR E20 contrasts remain pending"
  exit 1
fi
base="$HOME/core2612/S4_MAIN/lab_remote/code"
if [[ -f "$root/e20_equal_count_contrasts.csv" ]]; then
  mv "$root/e20_equal_count_contrasts.csv" \
    "$root/e20_equal_count_contrasts_before_final_recompute_$(date -u +%Y%m%dT%H%M%SZ).csv"
fi
venv="$HOME/vlm4ts_phase_r/venv/bin/python3"
"$venv" "$root/analyze_e20.py" --out "$root/e20_equal_count_contrasts.csv" \
  "$base/e20_s0.csv" "$base/e20_s1.csv" "$base/e20_sr0.csv" "$base/e20_sr1.csv" "$base/e20_sc0.csv"
if [[ "$status" == "complete" ]]; then
  "$venv" "$root/analyze_results.py" "$root/robust_full.csv" \
    --out "$root/robust_full_contrasts.csv"
  "$venv" "$root/check_e20_parity.py" --robust "$root/robust_full.csv" \
    --e20 "$base/e20_s0.csv" "$base/e20_s1.csv" "$base/e20_sr0.csv" "$base/e20_sr1.csv" "$base/e20_sc0.csv" \
    --out "$root/robust_full_e20_parity.csv"
fi
"$HOME/vlm4ts_phase_r/venv/bin/python3" - "$current" "$target" "$status" "$max_full_runs" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path
root = Path.home() / "core2612/S4_ROBUST"
current, target, status, cycles = sys.argv[1:]
record = {
    "agent": "S4_ROBUST",
    "finished_utc": datetime.now(timezone.utc).isoformat(),
    "cache_fill_manifest": "local_only_cache_fill_manifest.json",
    "scored_unique": int(current),
    "expected_positive_series": int(target),
    "status": status,
    "max_full_runs": int(cycles),
    "final_output": "robust_full.csv",
    "e20_contrasts": "e20_equal_count_contrasts.csv",
    "robust_contrasts": "robust_full_contrasts.csv" if status == "complete" else None,
    "e20_parity": "robust_full_e20_parity.csv" if status == "complete" else None,
}
(root / "robust_resume_summary.json").write_text(json.dumps(record, indent=2) + "\n")
print(record)
PY
echo "$(date -u +%FT%TZ) orchestrator finished status=$status scored=$current/$target"
