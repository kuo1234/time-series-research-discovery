#!/usr/bin/env bash
set -Eeuo pipefail

RUN="${1:?run directory required}"
CODE="${2:?staged W2-R code directory required}"
PY=/home/p76141495/vlm4ts_phase_r/venv/bin/python
WATCH="$RUN/w2r_watchdog_status.json"
POLL_SECONDS="${W2R_WATCH_POLL_SECONDS:-30}"

write_watch_status() {
  "$PY" - "$RUN" "$WATCH" "$1" "$2" <<'PY'
import json
import os
import sys
import time
from pathlib import Path

run = Path(sys.argv[1])
path = Path(sys.argv[2])
status, detail = sys.argv[3:5]
free = os.popen("free -g").read()
try:
    state = json.loads((run / "pipeline_state.json").read_text())
except (OSError, json.JSONDecodeError):
    state = {}
payload = {
    "status": status,
    "detail": detail,
    "observed_unix": time.time(),
    "free_g_output": free,
    "pipeline_state": state,
}
temporary = path.with_suffix(".json.tmp")
temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
os.replace(temporary, path)
PY
}

fail_watch() {
  detail="$1"
  write_watch_status FAIL "$detail"
  printf 'FAIL %s\n' "$detail" > "$RUN/w2r_watchdog_failure.txt.tmp"
  mv "$RUN/w2r_watchdog_failure.txt.tmp" "$RUN/w2r_watchdog_failure.txt"
  printf '%s\n' "$detail" >&2
  exit 1
}

while true; do
  if [[ -s "$RUN/post_train_status.txt" ]]; then
    result=$(cat "$RUN/post_train_status.txt")
    if [[ "$result" == PASS_* ]]; then
      [[ -s "$RUN/feature_store/index.json" ]] \
        || fail_watch "pipeline marked PASS but store index is missing"
      [[ -s "$RUN/feature_store_receipt.json" ]] \
        || fail_watch "pipeline marked PASS but store receipt is missing"
      [[ -s "$RUN/training/pref_scores.json" ]] \
        || fail_watch "pipeline marked PASS but P-REF receipt is missing"
      [[ -s "$RUN/training/n1_scores.json" ]] \
        || fail_watch "pipeline marked PASS but N1 receipt is missing"
      [[ -s "$RUN/training/analysis.json" ]] \
        || fail_watch "pipeline marked PASS but analysis receipt is missing"
      write_watch_status PASS "$result"
      exit 0
    fi
    if [[ "$result" == FAIL* ]]; then
      fail_watch "pipeline reported $result"
    fi
  fi

  coord_pid=$(cat "$RUN/post_train_pipeline.pid" 2>/dev/null || true)
  if [[ -z "$coord_pid" || ! -r "/proc/$coord_pid/cmdline" ]]; then
    fail_watch "coordinator PID missing/exited without terminal status"
  fi
  coord_cmd=$(tr '\0' ' ' < "/proc/$coord_pid/cmdline")
  if [[ "$coord_cmd" != *"run_w2r_pipeline.sh"* ]]; then
    fail_watch "coordinator PID $coord_pid no longer runs run_w2r_pipeline.sh: $coord_cmd"
  fi

  stage="unknown"
  if [[ -s "$RUN/pipeline_state.json" ]]; then
    stage=$("$PY" - "$RUN/pipeline_state.json" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("current_stage", "unknown"))
except Exception:
    print("unknown")
PY
  )
  fi
  write_watch_status MONITORING "stage=$stage coordinator_pid=$coord_pid"
  sleep "$POLL_SECONDS"
done
