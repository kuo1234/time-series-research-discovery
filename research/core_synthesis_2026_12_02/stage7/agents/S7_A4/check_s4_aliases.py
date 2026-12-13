#!/usr/bin/env python3
"""Pre-run S4 method-alias verification (PREREG S7-A5 item 6).

Reads ONLY names and definitions, never a metric value:
  * the S4 per-series table: the header and the ``id`` / ``method`` columns;
  * ``analyze_dev_core.py``: the ``METHOD_KEYS`` literal (method name -> score key);
  * ``s4_vit4ts.py`` (optional): the score-key vocabulary;
  * ``S4_BENCH_REPORT.md``: whether each method name is documented.
It writes a record (JSON) that ``run_s7_a4_eval.py --mode phase1`` requires, bound to
the SHA-256 of the S4 table that will actually be used.

Exit status 0 = every check passed, 1 = at least one failed.
On kuo: run it against the real tables; locally it can be run if stage4 is present.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import s7_a4_eval as ev  # noqa: E402

SCHEMA = "s7-a5-s4-alias-check-v1"
HERE = Path(__file__).resolve().parent
STAGE4 = HERE.parents[2] / "stage4"
DEFAULTS = {
    "s4_table": STAGE4 / "agents" / "S4_BENCH" / "S4_BENCH_DEV_per_series_metrics.csv",
    "analyze": STAGE4 / "agents" / "S4_BENCH" / "analyze_dev_core.py",
    "report": STAGE4 / "agents" / "S4_BENCH" / "S4_BENCH_REPORT.md",
    "harness": STAGE4 / "harness" / "s4_vit4ts.py",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def id_set_sha256(ids) -> str:
    """Order-independent fingerprint of an ID set."""
    unique = sorted({str(i) for i in ids})
    return hashlib.sha256("\n".join(unique).encode("utf-8")).hexdigest()


def dev_core_ids(manifest: Path) -> set[str]:
    """The 600 DEV-core IDs (UCR-250 + official Eva-350) of a DEV manifest."""
    dev = pd.read_csv(manifest, dtype={"id": str})
    keep = dev["dataset"].eq("UCR-Archive-2021") | (
        dev["dataset"].eq("TSB-AD-U") & dev["eva_member"].astype(bool)
    )
    return set(dev.loc[keep, "id"].astype(str))


def parse_method_keys(path: Path) -> dict[str, tuple[str, str]]:
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "METHOD_KEYS" for t in node.targets
        ):
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict):
                break
            return {str(k): tuple(v) for k, v in value.items()}
    raise ValueError(f"METHOD_KEYS literal not found in {path}")


def run_checks(
    s4_table: Path, analyze: Path, report: Path,
    harness: Path | None = None, manifest_ids: set[str] | None = None,
) -> dict:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    header = pd.read_csv(s4_table, nrows=0).columns.tolist()
    add("table_has_id_method_VUS-PR_columns", {"id", "method", "VUS-PR"} <= set(header),
        f"header={header}")
    frame = pd.read_csv(s4_table, usecols=["id", "method"], dtype=str)
    table_methods = sorted(frame["method"].unique())
    per_pair = frame.groupby(["id", "method"]).size()
    add("one_row_per_id_method", bool((per_pair == 1).all()),
        f"max rows per (id, method)={int(per_pair.max())}")
    counts = frame.groupby("method")["id"].nunique()
    add("every_method_covers_every_id", bool((counts == frame["id"].nunique()).all()),
        f"ids={frame['id'].nunique()}, per-method={counts.to_dict()}")
    if manifest_ids is not None:
        add("table_ids_equal_dev_core_manifest_ids",
            set(frame["id"]) == set(manifest_ids),
            f"table={frame['id'].nunique()} manifest={len(manifest_ids)}")

    method_keys = parse_method_keys(analyze)
    report_text = Path(report).read_text(encoding="utf-8")
    harness_text = Path(harness).read_text(encoding="utf-8") if harness else None

    for row_name, method in ev.LEGACY_EVA_METHODS.items():
        add(f"table_method_exists[{row_name}->{method}]", method in table_methods,
            f"table methods={table_methods}")
        add(f"analysis_defines_method[{method}]", method in method_keys,
            f"METHOD_KEYS entry={method_keys.get(method)}")
        add(f"report_documents_method[{method}]", method in report_text)
    for method, claimed_key in ev.LEGACY_SCORE_KEY_CLAIMS.items():
        actual = method_keys.get(method, (None, None))[1]
        add(f"score_key[{method}]=={claimed_key}", actual == claimed_key,
            f"METHOD_KEYS says {actual!r}")
        bare = claimed_key.removeprefix("score_")
        if harness_text is not None:
            add(f"harness_defines_score_key[{bare}]", bare in harness_text)
        add(f"score_key_is_not_a_table_method[{bare}]", bare not in table_methods,
            "score keys are internal; the table is keyed by method name")
    # RAW vs PCW distinction: PONLY (no PCW) vs PCW arms
    if "RAW_x30" in method_keys and "PCW_x30" in method_keys:
        add("RAW_x30_is_not_PCW_scored",
            "PCW" not in method_keys["RAW_x30"][1] and "PCW" in method_keys["PCW_x30"][1],
            f"RAW={method_keys['RAW_x30'][1]} PCW={method_keys['PCW_x30'][1]}")
    return {
        "table_methods": table_methods,
        "method_keys": {k: list(v) for k, v in method_keys.items()},
        "checks": checks,
        "status": "passed" if all(c["passed"] for c in checks) else "failed",
    }


def build_record(
    s4_table: Path, analyze: Path, report: Path, harness: Path | None = None,
    manifest_ids: set[str] | None = None,
) -> dict:
    body = run_checks(s4_table, analyze, report, harness, manifest_ids)
    inputs = {
        "s4_table_sha256": sha256_file(s4_table),
        "analyze_dev_core_sha256": sha256_file(analyze),
        "s4_report_sha256": sha256_file(report),
        "s4_vit4ts_sha256": sha256_file(harness) if harness else None,
    }
    return {
        "schema": SCHEMA,
        "manifest_id_set": (
            None if manifest_ids is None else
            {"n": len(set(manifest_ids)), "sha256": id_set_sha256(manifest_ids)}
        ),
        "created_unix": time.time(),
        "read_metric_values": False,
        "columns_read_from_s4_table": ["id", "method", "(header)"],
        "alias_map": dict(ev.LEGACY_EVA_METHODS),
        "score_key_claims": dict(ev.LEGACY_SCORE_KEY_CLAIMS),
        "inputs": inputs,
        **body,
    }


def verify_record(
    record_path: Path, s4_table: Path, *, analyze: Path, report: Path,
    harness: Path | None = None, manifest_ids, cohort_ids=None,
) -> dict:
    """Used by the Phase 1 entry.

    The record must have passed, and *every* input it was derived from must still
    hash the same: the S4 table, ``analyze_dev_core.py``, the S4 report and the
    harness.  It must also have been made against the *same DEV manifest ID set* as
    the one in use now (``manifest_ids``, required), and the S4 table must still
    cover exactly that set.  The checks are then re-run on the current files
    (names only).  ``cohort_ids`` (the 589 eligible IDs) must be a subset of it.
    """
    record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA or record.get("status") != "passed":
        raise PermissionError("S4 alias check record is missing or did not pass")
    inputs = record.get("inputs", {})
    current = {
        "s4_table_sha256": sha256_file(s4_table),
        "analyze_dev_core_sha256": sha256_file(analyze),
        "s4_report_sha256": sha256_file(report),
        "s4_vit4ts_sha256": sha256_file(harness) if harness else None,
    }
    for key, value in current.items():
        if inputs.get(key) != value:
            raise PermissionError(
                f"S4 alias check record is stale: {key} differs from the file used now"
            )
    if record.get("alias_map") != dict(ev.LEGACY_EVA_METHODS):
        raise PermissionError("S4 alias check record does not cover the current alias map")
    if record.get("score_key_claims") != dict(ev.LEGACY_SCORE_KEY_CLAIMS):
        raise PermissionError("S4 alias check record does not cover the current score keys")
    current_ids = {str(i) for i in manifest_ids}
    if not current_ids:
        raise PermissionError("no current DEV manifest IDs were supplied")
    recorded = record.get("manifest_id_set")
    if not isinstance(recorded, dict) or not recorded.get("sha256"):
        raise PermissionError(
            "S4 alias check record was not made against a DEV manifest ID set"
        )
    if recorded.get("sha256") != id_set_sha256(current_ids) or recorded.get("n") != len(current_ids):
        raise PermissionError(
            "S4 alias check record is stale: its DEV manifest ID set differs from the "
            "current manifest/cohort"
        )
    if cohort_ids is not None and not {str(i) for i in cohort_ids} <= current_ids:
        raise PermissionError("the current cohort has IDs outside the DEV manifest ID set")
    rerun = run_checks(s4_table, analyze, report, harness, current_ids)
    if rerun["status"] != "passed":
        failed = [c["check"] for c in rerun["checks"] if not c["passed"]]
        raise PermissionError(f"S4 alias checks fail on the current files: {failed}")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in DEFAULTS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, default=default)
    parser.add_argument("--manifest", type=Path,
                        help="dev_core manifest (optional): also compares the id set")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    for name in DEFAULTS:
        path = getattr(args, name)
        if not path.is_file():
            print(f"missing input {name}: {path} (run this on kuo where S4 lives)",
                  file=sys.stderr)
            return 2
    manifest_ids = dev_core_ids(args.manifest) if args.manifest is not None else None
    record = build_record(
        args.s4_table, args.analyze, args.report, args.harness, manifest_ids
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for item in record["checks"]:
        print(("PASS " if item["passed"] else "FAIL ") + item["check"])
    print(f"status={record['status']}")
    return 0 if record["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
