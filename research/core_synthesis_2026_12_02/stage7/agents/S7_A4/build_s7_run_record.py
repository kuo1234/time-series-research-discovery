#!/usr/bin/env python3
"""Build the formal-run execution record (S7-A6 item 4).  CPU, reads ledgers only.

Lists every controller/supervisor/wrapper/watcher (outside the frozen S7_P1 tree) with
its SHA-256 and its declared execution windows, derives resource pauses from the
ledgers' slot summaries, and refuses if anything is unexplained:

  --controller PATH[:ROLE]       (repeatable)
  --executions-json FILE         list of {controller, kind, started_utc, ended_utc,
                                 exit_status, pause_reason?, resumes_run_ids?, note?}
  --ledger STAGE=PATH            (repeatable; stages: encode, h_cpu, parity)
  --require-ids-stage STAGE      (repeatable) every cohort ID must end 'ok' in STAGE
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import s7_a4_eval as ev  # noqa: E402
import s7_a4_lock as lk  # noqa: E402
import s7_a4_run as run  # noqa: E402
from s7_a4_eval import s7  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", action="append", default=[])
    parser.add_argument("--executions-json", type=Path, required=True)
    parser.add_argument("--ledger", action="append", default=[])
    parser.add_argument("--require-ids-stage", action="append", default=[])
    for name in ("manifest", "groups", "lineage"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    controllers = []
    for item in args.controller:
        path, _, role = item.partition(":")
        controllers.append({"path": path, "role": role})
    ledgers: dict[str, list[Path]] = {}
    for item in args.ledger:
        stage, _, path = item.partition("=")
        ledgers.setdefault(stage, []).append(Path(path))
    required = None
    if not args.require_ids_stage:
        parser.error("--require-ids-stage is required: the formal record must prove that every "
                     "cohort ID ended 'ok' (e.g. encode and parity)")
    if True:
        if not (args.manifest and args.groups and args.lineage):
            parser.error("--require-ids-stage needs --manifest --groups --lineage")
        records, _ = s7.build_cohort_metadata(args.manifest, args.groups, args.lineage)
        ids = [str(r["id"]) for r in records]
        required = {stage: ids for stage in args.require_ids_stage}
    record = run.build_run_record(
        controllers=controllers,
        executions=json.loads(args.executions_json.read_text()),
        ledgers=ledgers, required_ids=required,
        p1_tree_sha256=lk.tree_sha256(HERE.parent / "S7_P1"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"run_record_sha256": run.sha256_file(args.output),
                      "n_controllers": len(record["controllers"]),
                      "n_pauses": len(record["resource_pauses_and_resumptions"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
