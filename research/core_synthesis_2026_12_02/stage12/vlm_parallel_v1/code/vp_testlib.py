"""Tiny test recorder for agent VP tests (appends to $VWORK/logs/tests_VP.jsonl)."""

import json
from datetime import datetime, timezone
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LOG = HERE.parent / "logs" / "tests_VP.jsonl"
FAILS = []


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def record(file, test, ok, detail=None):
    ok = bool(ok)
    row = dict(utc=datetime.now(timezone.utc).isoformat(), file=file, test=test,
               status="PASS" if ok else "FAIL", detail=detail)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(_clean(row), default=str) + "\n")
    print(row["status"], test, "" if ok else json.dumps(_clean(detail), default=str), flush=True)
    if not ok:
        FAILS.append(test)


def finish():
    print("FAILED:" if FAILS else "ALL PASS", FAILS, flush=True)
    sys.exit(1 if FAILS else 0)
