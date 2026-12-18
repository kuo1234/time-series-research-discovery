#!/usr/bin/env python3
"""Review 6 §4.2: strict validation of the GPU future-replacement evidence.

Every launch and every resume re-validates the evidence; a non-empty file is not
evidence. The approval record is written atomically, is deterministic (no
timestamps) and its SHA-256 enters the runner manifest signature.

CLI:
  approval.py check   --fr FR.json [--legacy-v3 RECORDS_DIR]
  approval.py approve --fr FR.json --approval APPROVAL.json
  approval.py verify  --fr FR.json --approval APPROVAL.json
Exit status 0 only when every check passes.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FR_VERSION = "review6-future-replacement-v1"
APPROVAL_VERSION = "review6-approval-v1"
EMITTED_FIELDS = ("test", "test_alert_class", "test_reason", "test_refs")
NEGATIVE_CONTROL = "fff_OFFLINE"
SHORT = "TSBADU::780_YAHOO_id_230_Synthetic_tr_500_1st_893"
LONG = "UCR2021::001_UCR_Anomaly_DISTORTED1sddb40_35000_52000_52620"


def _times(input_sha256, length, cut, windows):
    return {t: dict(x_sha256=input_sha256, T=length, train_end=cut,
                    emitted_windows=emitted, later_windows=later)
            for t, emitted, later in windows}


# input_sha256 by full ID in reviews/pr123_review6_aliases.csv.
TARGET_TIMES = {
    SHORT: _times("721dd25415604d8a933a32a3f560b03fcdf32d5163084a0bad467ecc08248536",
                  1421, 500, [(959, 4, 7), (1199, 8, 3)]),
    LONG: _times("128492ea748959eabc097980faa803005bedf584061874e612a9fc8a3a3fda25",
                 79795, 35000, [(50099, 248, 494), (64919, 495, 247)]),
}


def _design(target):
    """Frozen FR fixture: #780 has only five complete prefix windows."""
    base = "unavailable" if target == SHORT else "scored"
    result = {"F1_ALL": base, "ppp_ALL": base, NEGATIVE_CONTROL: "scored"}
    for c in ("self", "cross"):
        for r in ("self", "cross"):
            for k in (3, 16, 64, 256, 1500):
                if k == 1500 and "cross" in (c, r):
                    status = "not_run_by_design"
                elif r == "cross" and (c == "cross" or k == 3):
                    status = "scored"
                else:
                    status = base
                result[f"F1_C{c}_R{r}_K{k}"] = status
    return result


DESIGN = {target: _design(target) for target in TARGET_TIMES}
LOCAL_SOURCES = (
    "approval.py", "cohort.csv", "config.json", "future_replacement_gpu.py",
    "logic.py", "online_contracts.py", "online_report.py", "run_online.py",
    "run_preflight.py", "synthetic_fixture.py",
)
MODULE_SOURCES = ("prefix", "cells", "visual", "encode_s7_tokens", "period")


class EvidenceError(RuntimeError):
    pass


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def current_sources(include_modules=True):
    """SHA-256 of every file the causal scoring path depends on."""
    out = {name: file_sha(HERE / name) for name in LOCAL_SOURCES}
    if include_modules:
        import importlib
        for name in MODULE_SOURCES:
            out[f"module:{name}"] = file_sha(importlib.import_module(name).__file__)
        out["module:B0"] = file_sha(importlib.import_module("visual").b0.__file__)
    return out


def _require(ok, message):
    if not ok:
        raise EvidenceError(message)


def load_json(path):
    def invalid_constant(value):
        raise EvidenceError(f"invalid JSON constant: {value}")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f"duplicate key: {key}")
            result[key] = value
        return result

    try:
        return json.loads(Path(path).read_text(), object_pairs_hook=unique,
                          parse_constant=invalid_constant)
    except (OSError, ValueError, RecursionError) as exc:
        raise EvidenceError(f"evidence missing or unreadable: {path}: {exc}") from exc


def validate_future_replacement(report, *, weights_sha, sources=None,
                                expected_scored=None, legacy=False):
    """Raise EvidenceError unless ``report`` proves causality; return a summary.

    ``sources``: expected source SHA map (ignored when ``legacy``; legacy files
    carry no code SHA and must be bound externally).
    ``expected_scored``: optional ``{target_id: set(scored arm names)}`` from an
    independent source (e.g. the full-run records), compared for equality.
    """
    _require(isinstance(report, dict), "report is not a JSON object")
    _require(report.get("pass") is True, "report does not declare pass=true")
    _require(report.get("labels_read") is False, "report is not label-free")
    _require(report.get("weights_sha256") == weights_sha, "weights SHA differs")
    if not legacy:
        _require(report.get("version") == FR_VERSION, "unexpected evidence version")
        _require(isinstance(sources, dict) and sources, "no expected source SHA given")
        _require(report.get("source_sha256") == sources,
                 "evidence was produced by different code (stale after a change)")
    targets = report.get("targets")
    _require(isinstance(targets, list) and targets, "no targets")
    by_target = {}
    for item in targets:
        _require(isinstance(item, dict), "target entry is not an object")
        _require(isinstance(item.get("id"), str), "invalid target id")
        by_target.setdefault(item["id"], []).append(item)
    _require(by_target.keys() == TARGET_TIMES.keys(), "unexpected target set")
    summary = {}
    for target_id, items in by_target.items():
        times = [item.get("as_of") for item in items]
        _require(all(type(t) is int for t in times)
                 and sorted(times) == sorted(TARGET_TIMES[target_id]),
                 f"{target_id}: need two distinct prescribed as-of times")
        design = DESIGN[target_id]
        expected = {k for k, v in design.items() if v == "scored"}
        arm_sets = []
        for item in items:
            tag = f"{target_id}@{item.get('as_of')}"
            frozen = TARGET_TIMES[target_id][item["as_of"]]
            _require(item.get("x_sha256") == frozen["x_sha256"], f"{tag}: x_sha256 differs")
            for field in ("T", "train_end", "emitted_windows", "later_windows"):
                value = item.get(field)
                _require(type(value) is int and value == frozen[field], f"{tag}: {field} differs")
            changed = item.get("changed_x_sha256")
            _require(isinstance(changed, str) and re.fullmatch("[0-9a-f]{64}", changed)
                     and item["x_sha256"] != changed,
                     f"{tag}: future replacement did not change the input")
            arms = item.get("arms")
            _require(isinstance(arms, dict), f"{tag}: arms missing")
            causal = {k: a for k, a in arms.items() if k != NEGATIVE_CONTROL}
            _require(causal, f"{tag}: no scored causal arm (empty set cannot pass)")
            if not legacy:
                status = item.get("arm_status")
                _require(isinstance(status, dict) and status, f"{tag}: arm_status missing")
                _require(all(isinstance(v, dict) for v in status.values()), f"{tag}: invalid status")
                scored = {k for k, v in status.items() if v.get("status") == "scored"}
                _require(set(arms) == scored, f"{tag}: checked arms differ from scored arms")
                _require({k: v.get("status") for k, v in status.items()} == design,
                         f"{tag}: status differs from frozen design")
                for name, value in status.items():
                    if value.get("status") != "scored":
                        _require(bool(value.get("reason")),
                                 f"{tag}: unavailable arm {name} has no reason")
            _require(set(arms) == expected, f"{tag}: scored arms differ from design")
            for name, arm in arms.items():
                _require(isinstance(arm, dict) and arm.get("causal") is (name != NEGATIVE_CONTROL),
                         f"{tag}: {name} has wrong causal role")
                emitted = arm.get("emitted_identical")
                _require(isinstance(emitted, dict) and set(emitted) == set(EMITTED_FIELDS)
                         and all(type(v) is bool for v in emitted.values())
                         and type(arm.get("calibration_identical")) is bool,
                         f"{tag}: {name} lacks the emitted-field comparison")
                if name == NEGATIVE_CONTROL:
                    continue
                _require(all(v is True for v in emitted.values()),
                         f"{tag}: {name} changed an already emitted value")
                _require(arm.get("calibration_identical") is True,
                         f"{tag}: {name} changed its prefix calibration")
            _require(any(a.get("later_windows_changed") is True for a in causal.values()),
                     f"{tag}: replacement had no effect on any later window")
            control = arms[NEGATIVE_CONTROL]
            control_changed = not (
                control.get("calibration_identical") is True
                and all(v is True for v in (control.get("emitted_identical") or {}).values())
            )
            _require(control_changed and item.get("noncausal_control_changed_emitted") is True,
                     f"{tag}: negative control did not react (check is blind)")
            arm_sets.append(set(arms))
        _require(arm_sets[0] == arm_sets[1], f"{target_id}: arm sets differ between times")
        if expected_scored is not None:
            _require(isinstance(expected_scored, dict) and expected == expected_scored.get(target_id),
                     f"{target_id}: checked arms differ from independently scored arms")
        summary[target_id] = {
            "as_of": sorted(times),
            "causal_arms": sorted(k for k in arm_sets[0] if k != NEGATIVE_CONTROL),
        }
    return summary


def approval_record(fr_path, summary, sources, weights_sha):
    return {
        "version": APPROVAL_VERSION,
        "future_replacement_path": Path(fr_path).name,
        "future_replacement_sha256": file_sha(fr_path),
        "weights_sha256": weights_sha,
        "source_sha256": sources,
        "validated": summary,
    }


def write_approval(path, record):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as stream:
        stream.write(json.dumps(record, sort_keys=True, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    return file_sha(path)


def verify_approval(approval_path, fr_path, *, weights_sha, sources):
    """Re-validate evidence and approval from scratch; return the approval SHA."""
    approval = load_json(approval_path)
    _require(isinstance(approval, dict), "approval is not a JSON object")
    _require(approval.get("version") == APPROVAL_VERSION, "unexpected approval version")
    _require(approval.get("future_replacement_sha256") == file_sha(fr_path)
             if Path(fr_path).is_file() else False,
             "approval does not match the current evidence file")
    _require(approval.get("source_sha256") == sources, "approval is for different code")
    _require(approval.get("weights_sha256") == weights_sha, "approval is for other weights")
    summary = validate_future_replacement(
        load_json(fr_path), weights_sha=weights_sha, sources=sources
    )
    _require(approval.get("validated") == summary, "approval summary differs from evidence")
    return file_sha(approval_path)


def legacy_expected_scored(records_dir, target_ids):
    """Scored arms per target from full-run records (independent cross-check)."""
    out = {}
    for path in Path(records_dir).glob("*.json"):
        record = load_json(path)
        _require(isinstance(record, dict) and isinstance(record.get("id"), str),
                 f"invalid legacy record: {path}")
        if record["id"] in target_ids and record.get("source") == "E1":
            _require(isinstance(record.get("arms"), dict)
                     and all(isinstance(a, dict) for a in record["arms"].values()),
                     f"invalid legacy arms: {path}")
            out[record["id"]] = {
                k for k, a in record["arms"].items() if a.get("status") == "scored"
            }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "approve", "verify"))
    parser.add_argument("--fr", type=Path, required=True)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--legacy-v3", type=Path, help="records dir; legacy (no code SHA)")
    args = parser.parse_args()
    try:
        config = load_json(HERE / "config.json")
        _require(isinstance(config, dict), "invalid config")
        weights = args.weights or config.get("weights_sha256",
            "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba")
        _require(args.command == "check" or args.approval is not None, "missing --approval")
        if args.command == "check":
            report = load_json(args.fr)
            expected = None
            if args.legacy_v3:
                expected = legacy_expected_scored(args.legacy_v3, TARGET_TIMES)
            summary = validate_future_replacement(
                report, weights_sha=weights,
                sources=None if args.legacy_v3 else current_sources(),
                expected_scored=expected, legacy=bool(args.legacy_v3),
            )
            print(json.dumps({"EVIDENCE": "VALID", "summary": summary}, sort_keys=True))
        elif args.command == "approve":
            sources = current_sources()
            summary = validate_future_replacement(
                load_json(args.fr), weights_sha=weights, sources=sources
            )
            sha = write_approval(args.approval, approval_record(args.fr, summary, sources, weights))
            print(f"APPROVAL_WRITTEN {sha}")
        else:
            sha = verify_approval(args.approval, args.fr, weights_sha=weights,
                                  sources=current_sources())
            print(f"APPROVAL_VALID {sha}")
    except EvidenceError as exc:
        print(f"EVIDENCE_INVALID: {exc}", file=sys.stderr)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
