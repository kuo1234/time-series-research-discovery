#!/usr/bin/env python3
"""Read-only, committed-artifact consistency audit for Issue #88 (P1).

The production reader obtains blobs only from ``HEAD`` and only from the fixed
allowlist below.  It never follows provenance links, reads raw labels, imports
the study's scripts, or runs a scorer/model.  All derived values are checks of
existing table rows (counts, join parity residuals, and reported means).
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Protocol, Sequence


ARTIFACT_ROOT = "research/i86_reassessment_2026_11_22"
REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_README = f"{ARTIFACT_ROOT}/README.md"
EVIDENCE_MAP = f"{ARTIFACT_ROOT}/report/A_EVIDENCE_MAP.md"
FORENSICS_EARLY = f"{ARTIFACT_ROOT}/report/appendix/forensics_early.md"
FORENSICS_LATE = f"{ARTIFACT_ROOT}/report/appendix/forensics_late.md"

EVIDENCE_SCHEMA = f"{ARTIFACT_ROOT}/report/appendix/evidence_schema.md"
EVIDENCE_ALL = f"{ARTIFACT_ROOT}/report/appendix/evidence_all.csv"
EVIDENCE_EARLY = f"{ARTIFACT_ROOT}/report/appendix/evidence_early.csv"
EVIDENCE_LATE = f"{ARTIFACT_ROOT}/report/appendix/evidence_late.csv"

EA_PROTOCOL = f"{ARTIFACT_ROOT}/evalart/EA_PROTOCOL.md"
EA_RESULT = f"{ARTIFACT_ROOT}/evalart/EA_RESULT.md"
EA_ERRATUM = f"{ARTIFACT_ROOT}/evalart/EA_RESULT_ERRATUM_1.md"
EA_STATS = f"{ARTIFACT_ROOT}/evalart/run/ea_stats.json"
EA_PER_SERIES = f"{ARTIFACT_ROOT}/evalart/run/ea_per_series_FULL.csv"
EA_PER_EVENT = f"{ARTIFACT_ROOT}/evalart/run/ea_per_event_FULL.csv"

EXT_RESULT = f"{ARTIFACT_ROOT}/extjoin/EXTJOIN_RESULT.md"
EXT_SUMMARY = f"{ARTIFACT_ROOT}/extjoin/extjoin_summary.json"
EXT_PER_SERIES = f"{ARTIFACT_ROOT}/extjoin/extjoin_per_series.csv"
EXT_EEXPAND = f"{ARTIFACT_ROOT}/extjoin/inputs/ex_per_series.csv"
EXT_EENC = f"{ARTIFACT_ROOT}/extjoin/inputs/ee_per_series.csv"
EXT_TSBAD = f"{ARTIFACT_ROOT}/extjoin/inputs/tsbad_uni_VUS-PR_303dffb.csv"
EXT_MMPAD = f"{ARTIFACT_ROOT}/extjoin/inputs/Uni_MMPAD.csv"
EXT_SYNTROPIC = f"{ARTIFACT_ROOT}/extjoin/inputs/Uni_Syntropic.csv"
EXT_TIMERCD = f"{ARTIFACT_ROOT}/extjoin/inputs/Uni_Time_RCD.csv"
EXT_TSPULSE = f"{ARTIFACT_ROOT}/extjoin/inputs/Uni_TSPulse.csv"
EXT_CHARM = f"{ARTIFACT_ROOT}/extjoin/inputs/CHARM_uni_mergedTable_VUS-PR.csv"

# A deliberately narrow input boundary.  In particular, no source scripts,
# model outputs, raw labels, log files, local-home paths, or arbitrary ledger
# source_file paths can be opened by the production reader.
INPUT_PATHS = frozenset(
    {
        EVIDENCE_SCHEMA,
        EVIDENCE_ALL,
        EVIDENCE_EARLY,
        EVIDENCE_LATE,
        PROJECT_README,
        EVIDENCE_MAP,
        FORENSICS_EARLY,
        FORENSICS_LATE,
        EA_PROTOCOL,
        EA_RESULT,
        EA_ERRATUM,
        EA_STATS,
        EA_PER_SERIES,
        EA_PER_EVENT,
        EXT_RESULT,
        EXT_SUMMARY,
        EXT_PER_SERIES,
        EXT_EEXPAND,
        EXT_EENC,
        EXT_TSBAD,
        EXT_MMPAD,
        EXT_SYNTROPIC,
        EXT_TIMERCD,
        EXT_TSPULSE,
        EXT_CHARM,
    }
)

LEDGER_FIELDS = (
    "row_id",
    "chain",
    "claim",
    "direction",
    "estimate",
    "metric",
    "data_scope",
    "n_units",
    "evidence_tier",
    "layer",
    "failure_scope",
    "mechanism_status",
    "preregistered",
    "source_pr",
    "source_commit",
    "source_file",
    "later_status",
    "notes",
)

LEDGER_ENUMS = {
    "direction": {
        "positive",
        "negative",
        "null_inconclusive",
        "technical_flaw",
        "correction_erratum",
    },
    "evidence_tier": {
        "synthetic",
        "exposed_read_data",
        "same_source_holdout",
        "external_owner_source",
    },
    "failure_scope": {
        "method_failed",
        "hypothesis_refuted",
        "inconclusive",
        "supported_scoped",
        "not_applicable",
    },
    "mechanism_status": {
        "confirmed_controlled",
        "consistent_not_isolated",
        "post_hoc_interpretation",
        "confounded_unidentified",
        "not_a_mechanism_claim",
    },
    "preregistered": {"yes", "no", "partial"},
}

EXPECTED_TIER_COUNTS = {
    "all": {
        "exposed_read_data": 94,
        "synthetic": 31,
        "same_source_holdout": 17,
        "external_owner_source": 11,
    },
    "early": {
        "exposed_read_data": 48,
        "synthetic": 10,
        "same_source_holdout": 10,
        "external_owner_source": 4,
    },
    "late": {
        "exposed_read_data": 46,
        "synthetic": 21,
        "same_source_holdout": 7,
        "external_owner_source": 7,
    },
}

E_READ_ARMS = {"INC", "FP", "FIXED"}
Q_B_ARMS = {
    "A16_RAW",
    "A60_RAW",
    "A240_RAW",
    "B16_RAW",
    "B60_RAW",
    "B240_RAW",
    "RAW_APk3_ovl",
    "DIFF",
    "CHRONOS",
    "MP",
    "SubPCA",
    "POLY",
}
Q_BF_ARMS = {"MIX"}
MA240_ARMS = {"MA240_DIFF", "MA240_CHRONOS", "MA240_A16_RAW"}
EVAL_ARMS = E_READ_ARMS | Q_B_ARMS | Q_BF_ARMS | MA240_ARMS
PART_A_PRIMARY = {"DIFF", "CHRONOS", "A16_RAW"}

EXT_COMPARATORS = {
    "MMPAD": "MMPAD",
    "Sub-PCA": "Sub-PCA",
    "TimeRCD_ZS": "TimeRCD_ZS",
    "TSPulse (ZS)": "TSPulse (ZS)",
    "CHARM_ZS": "CHARM_ZS",
    "Syntropic": "Syntropic",
    "CHARM_kNN": "CHARM_kNN",
}
EXT_REPORT_MEAN_NAMES = {
    "VUS|FIXED": "FIXED",
    "MMPAD": "MMPAD",
    "Sub-PCA": "Sub-PCA",
    "TimeRCD_ZS": "Time-RCD",
    "TSPulse (ZS)": "TSPulse",
    "CHARM_ZS": "CHARM_ZS",
    "Syntropic": "Syntropic",
    "CHARM_kNN": "CHARM_kNN",
}


class ArtifactAccessError(Exception):
    """A committed artifact was missing or an unsafe path was requested."""


class TextReader(Protocol):
    def read_text(self, relative_path: str) -> str: ...


class CommittedArtifactReader:
    """Read only allowlisted blobs from a commit, never the working tree."""

    def __init__(self, repo_root: Path = REPO_ROOT, commit: str = "HEAD") -> None:
        self.repo_root = repo_root
        self.commit = commit

    @staticmethod
    def _validate_path(relative_path: str) -> str:
        if not isinstance(relative_path, str):
            raise ArtifactAccessError("artifact path must be a repository-relative string")
        path = PurePosixPath(relative_path)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.as_posix() not in INPUT_PATHS
        ):
            raise ArtifactAccessError(
                f"refused non-allowlisted artifact path: {relative_path!r}"
            )
        return path.as_posix()

    def read_text(self, relative_path: str) -> str:
        path = self._validate_path(relative_path)
        try:
            completed = subprocess.run(
                ["git", "show", f"{self.commit}:{path}"],
                cwd=self.repo_root,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
        except (OSError, UnicodeError) as exc:
            raise ArtifactAccessError(f"cannot read committed blob {path}: {exc}") from exc
        if completed.returncode != 0:
            detail = completed.stderr.strip() or f"git show exited {completed.returncode}"
            raise ArtifactAccessError(f"committed blob unavailable: {path}: {detail}")
        return completed.stdout


@dataclass(frozen=True)
class Finding:
    status: str
    title: str
    reason: str
    evidence: tuple[str, ...] = ()


@dataclass
class AuditReport:
    findings: list[Finding]

    def __init__(self) -> None:
        self.findings = []

    def add(
        self,
        status: str,
        title: str,
        reason: str,
        evidence: Iterable[str] = (),
    ) -> None:
        if status not in {"PASS", "WARN", "FAIL"}:
            raise ValueError(f"invalid audit status: {status}")
        self.findings.append(Finding(status, title, reason, tuple(evidence)))

    @property
    def exit_code(self) -> int:
        return int(any(f.status == "FAIL" for f in self.findings))

    def render(self) -> str:
        counts = Counter(f.status for f in self.findings)
        overall = "FAIL" if self.exit_code else ("WARN" if counts["WARN"] else "PASS")
        lines = [
            "# Issue #88 P1 Evidence Validation",
            "",
            f"**Overall: {overall}** — {counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL.",
            "",
            "Inputs are read as committed `HEAD` blobs from the fixed allowlist under `research/i86_reassessment_2026_11_22/`. The audit reads existing aggregate result tables and executes this verifier only; it does not read raw labels, study/source scripts, underlying score vectors, logs, or paths named by provenance fields, and does not run models, encoders, or scorers.",
            "",
        ]
        for finding in self.findings:
            lines.append(f"- **{finding.status} — {finding.title}:** {finding.reason}")
            if finding.evidence:
                paths = ", ".join(f"`{path}`" for path in finding.evidence)
                lines.append(f"  Evidence: {paths}.")
        return "\n".join(lines)


def _parse_csv(text: str, evidence_path: str) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValueError(f"{evidence_path}: CSV header is missing")
    fields = reader.fieldnames
    if len(fields) != len(set(fields)):
        raise ValueError(f"{evidence_path}: duplicate CSV header field")
    rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError(f"{evidence_path}: row has more fields than the header")
    return fields, rows


def _parse_json(text: str, evidence_path: str) -> dict[str, Any]:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError(f"{evidence_path}: expected a JSON object")
    return value


def _float(row: Mapping[str, str], field: str, evidence_path: str) -> float:
    raw = row.get(field, "")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{evidence_path}: nonnumeric {field}={raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{evidence_path}: non-finite {field}={raw!r}")
    return value


def _id_list(rows: Sequence[Mapping[str, str]]) -> list[str]:
    return [str(row.get("row_id", "")).strip() for row in rows]


def _format_counts(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{key}={counts[key]}" for key in sorted(counts))


def _compare_ledger(
    report: AuditReport,
    contents: Mapping[str, str],
) -> None:
    try:
        schema_text = contents[EVIDENCE_SCHEMA]
        schema_fields = tuple(
            match.group(1)
            for line in schema_text.splitlines()
            if (match := re.match(r"^([a-z][a-z0-9_]*)\s{2,}", line))
        )
        parsed: dict[str, tuple[list[str], list[dict[str, str]]]] = {
            "all": _parse_csv(contents[EVIDENCE_ALL], EVIDENCE_ALL),
            "early": _parse_csv(contents[EVIDENCE_EARLY], EVIDENCE_EARLY),
            "late": _parse_csv(contents[EVIDENCE_LATE], EVIDENCE_LATE),
        }
    except (KeyError, ValueError) as exc:
        report.add("FAIL", "Evidence ledger inputs", str(exc), (EVIDENCE_SCHEMA, EVIDENCE_ALL, EVIDENCE_EARLY, EVIDENCE_LATE))
        return

    header_ok = schema_fields == LEDGER_FIELDS and all(
        tuple(fields) == LEDGER_FIELDS for fields, _ in parsed.values()
    )
    if header_ok:
        report.add(
            "PASS",
            "Evidence ledger schema",
            f"Schema document and all three CSV headers contain the same {len(LEDGER_FIELDS)} ordered fields.",
            (EVIDENCE_SCHEMA, EVIDENCE_ALL, EVIDENCE_EARLY, EVIDENCE_LATE),
        )
    else:
        report.add(
            "FAIL",
            "Evidence ledger schema",
            f"Expected schema fields {LEDGER_FIELDS}; schema document fields={schema_fields}, CSV headers={[fields for fields, _ in parsed.values()]}.",
            (EVIDENCE_SCHEMA, EVIDENCE_ALL, EVIDENCE_EARLY, EVIDENCE_LATE),
        )

    all_rows = parsed["all"][1]
    early_rows = parsed["early"][1]
    late_rows = parsed["late"][1]
    counts_ok = len(all_rows) == 153 and len(early_rows) == 72 and len(late_rows) == 81
    ids_all = _id_list(all_rows)
    ids_early = _id_list(early_rows)
    ids_late = _id_list(late_rows)
    unique_ok = (
        len(ids_all) == len(set(ids_all))
        and len(ids_early) == len(set(ids_early))
        and len(ids_late) == len(set(ids_late))
        and all(value.startswith("EA-") for value in ids_early)
        and all(value.startswith("EB-") for value in ids_late)
    )
    partition_ids_match = ids_all == ids_early + ids_late
    if counts_ok and unique_ok and partition_ids_match:
        report.add(
            "PASS",
            "Evidence ledger row counts and IDs",
            "153 combined row IDs reconcile exactly to early 72 plus late 81; all row_id values are unique and prefixes match their partition.",
            (EVIDENCE_ALL, EVIDENCE_EARLY, EVIDENCE_LATE),
        )
    else:
        report.add(
            "FAIL",
            "Evidence ledger row counts and IDs",
            f"Observed rows all/early/late={len(all_rows)}/{len(early_rows)}/{len(late_rows)}; unique_ids={unique_ok}; row_id_partition_matches={partition_ids_match}.",
            (EVIDENCE_ALL, EVIDENCE_EARLY, EVIDENCE_LATE),
        )

    rows_by_id = {row["row_id"]: row for row in all_rows}
    split_cell_differences = []
    substantive_split_differences = []
    for split_row in early_rows + late_rows:
        combined_row = rows_by_id.get(split_row.get("row_id", ""), {})
        for field in LEDGER_FIELDS:
            left = combined_row.get(field, "")
            right = split_row.get(field, "")
            if left != right:
                split_cell_differences.append((split_row.get("row_id", ""), field, left, right))
                if {left, right} != {"", "n/a"}:
                    substantive_split_differences.append((split_row.get("row_id", ""), field, left, right))
    if not substantive_split_differences and split_cell_differences:
        report.add(
            "WARN",
            "Evidence ledger split-export placeholders",
            f"Early/late files use `n/a` where evidence_all.csv has an empty cell in {len(split_cell_differences)} cells; row IDs and substantive values reconcile.",
            (EVIDENCE_ALL, EVIDENCE_EARLY, EVIDENCE_LATE),
        )
    elif substantive_split_differences:
        report.add(
            "FAIL",
            "Evidence ledger split-export values",
            f"Substantive cells differ between combined and early/late exports: {substantive_split_differences[:8]}.",
            (EVIDENCE_ALL, EVIDENCE_EARLY, EVIDENCE_LATE),
        )

    invalid_enums = {
        field: sorted({row.get(field, "") for row in all_rows} - allowed)
        for field, allowed in LEDGER_ENUMS.items()
        if {row.get(field, "") for row in all_rows} - allowed
    }
    tier_ok = True
    observed_tiers: dict[str, dict[str, int]] = {}
    for name, (_, rows) in parsed.items():
        counts = Counter(row.get("evidence_tier", "") for row in rows)
        observed_tiers[name] = dict(counts)
        if counts != Counter(EXPECTED_TIER_COUNTS[name]):
            tier_ok = False
    if tier_ok and not invalid_enums:
        tier_details = "; ".join(
            f"{name}: {_format_counts(counts)}" for name, counts in observed_tiers.items()
        )
        report.add(
            "PASS",
            "Evidence tiers and schema enums",
            f"Tier counts match the expected all/early/late counts; schema enum values are valid; source_independent_confirm=0 in all three ledgers. {tier_details}.",
            (EVIDENCE_ALL, EVIDENCE_EARLY, EVIDENCE_LATE, EVIDENCE_SCHEMA),
        )
    else:
        report.add(
            "FAIL",
            "Evidence tiers and schema enums",
            f"Observed tier counts={observed_tiers}; expected={EXPECTED_TIER_COUNTS}; invalid enum values={invalid_enums}.",
            (EVIDENCE_ALL, EVIDENCE_EARLY, EVIDENCE_LATE, EVIDENCE_SCHEMA),
        )

    provenance_fields = ("source_pr", "source_commit", "source_file")
    blank_counts = {
        field: sum(not (row.get(field) or "").strip() for row in all_rows)
        for field in provenance_fields
    }
    if not any(blank_counts.values()):
        report.add(
            "PASS",
            "Evidence ledger provenance-field blanks",
            "source_pr, source_commit, and source_file are populated in all 153 rows (0 blanks in each field).",
            (EVIDENCE_ALL, EVIDENCE_SCHEMA),
        )
    else:
        report.add(
            "WARN",
            "Evidence ledger provenance-field blanks",
            f"Blank provenance-cell counts: {blank_counts}; affected provenance is NOT_VERIFIED.",
            (EVIDENCE_ALL, EVIDENCE_SCHEMA),
        )
    nonempty_counts = {
        field: len(all_rows) - blank_counts[field] for field in provenance_fields
    }
    report.add(
        "WARN",
        "Ledger provenance target verification NOT_VERIFIED",
            f"Although provenance values are populated in all 153 rows (source_pr=153, source_commit=153, source_file=153), referenced PRs, commits, and source_file targets were not dereferenced because they are outside the allowed committed-artifact input set; their existence and content are not verified.",
        (EVIDENCE_ALL,),
    )
    ledger_mentions_followups = any(
        "EVAL-ART-0" in value or "EXT-JOIN-0" in value
        for row in all_rows
        for value in row.values()
    )
    if not ledger_mentions_followups:
        report.add(
            "WARN",
            "153-row ledger is historical, not comprehensive",
            "No evidence_all.csv row names EVAL-ART-0 or EXT-JOIN-0; the 153-row historical ledger does not inventory these follow-up audits.",
            (EVIDENCE_ALL, EA_RESULT, EXT_RESULT),
        )
    else:
        report.add(
            "PASS",
            "Follow-up audit coverage in ledger",
            "The historical ledger contains at least one EVAL-ART-0 or EXT-JOIN-0 reference.",
            (EVIDENCE_ALL,),
        )


def _validate_evalart(
    report: AuditReport,
    contents: Mapping[str, str],
) -> None:
    try:
        protocol = contents[EA_PROTOCOL]
        result = contents[EA_RESULT]
        erratum = contents[EA_ERRATUM]
        stats = _parse_json(contents[EA_STATS], EA_STATS)
        series_fields, series_rows = _parse_csv(contents[EA_PER_SERIES], EA_PER_SERIES)
        event_fields, event_rows = _parse_csv(contents[EA_PER_EVENT], EA_PER_EVENT)
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        report.add(
            "FAIL",
            "EVAL-ART-0 input parse",
            str(exc),
            (EA_PROTOCOL, EA_RESULT, EA_ERRATUM, EA_STATS, EA_PER_SERIES, EA_PER_EVENT),
        )
        return

    required_series_fields = {"benchmark", "series", "arm", "labeled", "n_events", "n_clean", "all_clean"}
    required_event_fields = {"benchmark", "series", "arm", "ev", "clean", "L", "rule", "center"}
    if required_series_fields.issubset(series_fields) and required_event_fields.issubset(event_fields):
        report.add(
            "PASS",
            "EVAL-ART-0 table schema",
            f"Existing per-series ({len(series_rows)} rows) and per-event ({len(event_rows)} rows) tables expose the population and arm fields used in this audit.",
            (EA_PER_SERIES, EA_PER_EVENT),
        )
    else:
        report.add(
            "FAIL",
            "EVAL-ART-0 table schema",
            f"Missing per-series fields={sorted(required_series_fields - set(series_fields))}; per-event fields={sorted(required_event_fields - set(event_fields))}.",
            (EA_PER_SERIES, EA_PER_EVENT),
        )
        return

    protocol_base_arms = E_READ_ARMS | Q_B_ARMS | Q_BF_ARMS
    protocol_arm_line = next(
        (line for line in protocol.splitlines() if "E-READ" in line and "Q-BF" in line and "MIX" in line),
        "",
    )
    ma_line = next((line for line in protocol.splitlines() if "MA240_X" in line), "")
    arm_declarations_ok = (
        len(protocol_base_arms) == 16
        and all(arm in protocol_arm_line for arm in protocol_base_arms)
        and all(name in ma_line for name in ("MA240_X", "DIFF", "CHRONOS", "A16_RAW"))
        and "uniform_filter1d" in ma_line
        and set(row.get("arm", "") for row in series_rows) == EVAL_ARMS
        and set(row.get("arm", "") for row in event_rows) == EVAL_ARMS
    )
    if arm_declarations_ok:
        report.add(
            "PASS",
            "EVAL-ART-0 arm groups",
            "Protocol names 16 existing arms (E-READ=3, Q-B=12, Q-BF=1) plus MA240_DIFF/MA240_CHRONOS/MA240_A16_RAW; both output tables contain exactly those 19 arms.",
            (EA_PROTOCOL, EA_PER_SERIES, EA_PER_EVENT, EA_ERRATUM),
        )
    else:
        report.add(
            "FAIL",
            "EVAL-ART-0 arm groups",
            f"Protocol declarations or output arms disagree. Expected 16 preexisting + 3 MA240 arms; series arms={sorted(set(r.get('arm', '') for r in series_rows))}; event arms={sorted(set(r.get('arm', '') for r in event_rows))}.",
            (EA_PROTOCOL, EA_PER_SERIES, EA_PER_EVENT, EA_ERRATUM),
        )

    series_keys = [(row["benchmark"], row["series"], row["arm"]) for row in series_rows]
    event_keys = [(row["benchmark"], row["series"], row["arm"], row["ev"]) for row in event_rows]
    per_arm_series = Counter(row["arm"] for row in series_rows)
    per_arm_events = Counter(row["arm"] for row in event_rows)
    series_populations = {
        arm: {(row["benchmark"], row["series"]) for row in series_rows if row["arm"] == arm}
        for arm in EVAL_ARMS
    }
    event_populations = {
        arm: {(row["benchmark"], row["series"], row["ev"]) for row in event_rows if row["arm"] == arm}
        for arm in EVAL_ARMS
    }
    tables_ok = (
        len(series_keys) == len(set(series_keys))
        and len(event_keys) == len(set(event_keys))
        and per_arm_series == Counter({arm: 65 for arm in EVAL_ARMS})
        and per_arm_events == Counter({arm: 109 for arm in EVAL_ARMS})
        and all(population == series_populations["INC"] for population in series_populations.values())
        and all(population == event_populations["INC"] for population in event_populations.values())
    )
    if tables_ok:
        report.add(
            "PASS",
            "EVAL-ART-0 row uniqueness and arm parity",
            "Per-series keys are unique at 65 rows per arm; per-event keys are unique at 109 rows per arm; every arm uses the same series/event population.",
            (EA_PER_SERIES, EA_PER_EVENT),
        )
    else:
        report.add(
            "FAIL",
            "EVAL-ART-0 row uniqueness and arm parity",
            f"Duplicate series/event keys or inconsistent populations: per-arm series={dict(per_arm_series)}, per-arm events={dict(per_arm_events)}.",
            (EA_PER_SERIES, EA_PER_EVENT),
        )

    inc_series = [row for row in series_rows if row["arm"] == "INC"]
    label_counts = Counter(row["labeled"].strip().lower() for row in inc_series)
    if label_counts == Counter({"true": 64, "false": 1}) and "64 條有標籤" in protocol and "65 條" in protocol:
        report.add(
            "PASS",
            "EVAL-ART-0 65/64 input denominator",
            "The per-series output contains 65 records per arm, with 64 labeled and one unlabeled series, matching the protocol's input description and Part B n=64 summaries.",
            (EA_PROTOCOL, EA_PER_SERIES, EA_STATS),
        )
    else:
        report.add(
            "FAIL",
            "EVAL-ART-0 65/64 input denominator",
            f"INC labeled flags={dict(label_counts)}; protocol contains 65/64 declarations={('65 條' in protocol, '64 條有標籤' in protocol)}.",
            (EA_PROTOCOL, EA_PER_SERIES, EA_STATS),
        )
    nab_series = [row for row in inc_series if row["benchmark"].startswith("NAB_") and row["labeled"].strip().lower() == "true"]
    all_clean_series = [row for row in nab_series if row["all_clean"].strip().lower() == "true"]
    all_clean_by_family = Counter(row["benchmark"] for row in all_clean_series)
    inc_events = [row for row in event_rows if row["arm"] == "INC"]
    nab_events = [row for row in inc_events if row["benchmark"].startswith("NAB_")]
    clean_events = [row for row in nab_events if row["clean"].strip().lower() == "true"]
    total_series_events = sum(int(float(row["n_events"])) for row in nab_series)
    total_clean_series_events = sum(int(float(row["n_clean"])) for row in nab_series)
    observed_population = {
        "nab_labeled_series": len(nab_series),
        "all_clean_series": len(all_clean_series),
        "nab_events": len(nab_events),
        "clean_events": len(clean_events),
        "sum_n_events": total_series_events,
        "sum_n_clean": total_clean_series_events,
        "all_clean_by_family": dict(all_clean_by_family),
    }
    expected_population = {
        "nab_labeled_series": 23,
        "all_clean_series": 20,
        "nab_events": 55,
        "clean_events": 48,
        "sum_n_events": 55,
        "sum_n_clean": 48,
        "all_clean_by_family": {
            "NAB_AWS": 8,
            "NAB_Art": 3,
            "NAB_AdEx": 3,
            "NAB_Traffic": 3,
            "NAB_Tweets": 3,
        },
    }
    stats_population = stats.get("partA_population", {})
    stats_population_observed = {
        "nab_labeled_series": stats_population.get("nab_labeled_series"),
        "all_clean_series": stats_population.get("all_clean_series"),
        "nab_events": stats_population.get("nab_events"),
        "clean_events": stats_population.get("clean_events"),
        "all_clean_by_family": stats_population.get("all_clean_by_family"),
    }
    expected_stats = {key: expected_population[key] for key in stats_population_observed}
    doc_definitions_ok = (
        "55 個 NAB 事件有 48 個" in protocol
        and "55 個 NAB 窗中 **48 個 clean**" in result
        and "20 條 NAB clean" in erratum
        and "23 條有標籤序列中 **20 條" in result
    )
    if (
        observed_population == expected_population
        and stats_population_observed == expected_stats
        and doc_definitions_ok
    ):
        report.add(
            "PASS",
            "EVAL-ART-0 20/48/55 denominators",
            "Existing rows define 20/23 as all-clean/labeled NAB series and 48/55 as clean/total NAB events; per-series n_events/n_clean, per-event clean flags, ea_stats.json, protocol, result, and erratum agree.",
            (EA_PROTOCOL, EA_RESULT, EA_ERRATUM, EA_STATS, EA_PER_SERIES, EA_PER_EVENT),
        )
    else:
        report.add(
            "FAIL",
            "EVAL-ART-0 20/48/55 denominators",
            f"Observed rows={observed_population}; stats={stats_population_observed}; expected={expected_population}; required report definitions present={doc_definitions_ok}.",
            (EA_PROTOCOL, EA_RESULT, EA_ERRATUM, EA_STATS, EA_PER_SERIES, EA_PER_EVENT),
        )

    contrast_errors: list[str] = []
    contrasts = stats.get("partA_contrasts", {})
    if not PART_A_PRIMARY.issubset(contrasts):
        contrast_errors.append(f"missing primary contrasts {sorted(PART_A_PRIMARY - set(contrasts))}")
    for arm, metrics in contrasts.items():
        if not isinstance(metrics, dict):
            contrast_errors.append(f"{arm} contrast block is not an object")
            continue
        for metric, values in metrics.items():
            if not isinstance(values, dict):
                contrast_errors.append(f"{arm}/{metric} is not an object")
                continue
            if metric.startswith("EVT_") or metric == "HIT16":
                if values.get("n_events") != 48 or values.get("n_series") != 20:
                    contrast_errors.append(f"{arm}/{metric} n={values.get('n_events')}/{values.get('n_series')}")
            elif values.get("n_series") != 20:
                contrast_errors.append(f"{arm}/{metric} n_series={values.get('n_series')}")

    part_b = stats.get("partB", {})
    if set(part_b) != PART_A_PRIMARY:
        contrast_errors.append(f"partB arms={sorted(part_b)}")
    for arm, metrics in part_b.items():
        if not isinstance(metrics, dict):
            contrast_errors.append(f"partB/{arm} is not an object")
            continue
        if metrics.get("label") != "NOT_MATCHED":
            contrast_errors.append(f"partB/{arm} label={metrics.get('label')!r}")
        for metric in ("VUS", "AP", "EVT"):
            for comparison, values in metrics.get(metric, {}).items():
                if values.get("n_series") != 64:
                    contrast_errors.append(f"partB/{arm}/{metric}/{comparison} n_series={values.get('n_series')}")
    status_text_ok = (
        stats.get("partA_label") == "INCONCLUSIVE"
        and "Part A = `INCONCLUSIVE`" in result
        and "三個 MA240 臂都 `NOT_MATCHED`" in result
    )
    if contrast_errors or not status_text_ok:
        report.add(
            "FAIL",
            "EVAL-ART-0 summary population and labels",
            f"Summary mismatches={contrast_errors}; result/status labels agree={status_text_ok}.",
            (EA_STATS, EA_RESULT, EA_PROTOCOL, EA_ERRATUM),
        )
    else:
        report.add(
            "PASS",
            "EVAL-ART-0 summary population and labels",
            "All Part A series contrasts use n=20, event contrasts use 48 events/20 series, Part B existing comparisons use 64 labeled series, and the result labels match INCONCLUSIVE plus three NOT_MATCHED arms. No metric values or intervals were recomputed.",
            (EA_STATS, EA_RESULT, EA_PROTOCOL, EA_ERRATUM),
        )

    limitations_ok = all(
        token in erratum
        for token in (
            "存在證明，不是對真實時間戳表現的估計",
            "running-max",
            "多寬度",
            "13 條 `win//2 > 8`",
        )
    ) and "±8" in protocol and ("已曝光" in protocol or "已曝光" in result)
    if limitations_ok:
        report.add(
            "PASS",
            "EVAL-ART-0 limitation disclosure",
            "Protocol and erratum retain the single ±8-core scope, exposed-DEV qualification, wide-buffer limitation, and untested smoothing alternatives.",
            (EA_PROTOCOL, EA_RESULT, EA_ERRATUM),
        )
    else:
        report.add(
            "FAIL",
            "EVAL-ART-0 limitation disclosure",
            "The protocol/erratum no longer contains one or more expected scope and limitation statements.",
            (EA_PROTOCOL, EA_RESULT, EA_ERRATUM),
        )

    # The committed per-event table supports a precise distinction between
    # exact rule-length equality and the protocol's ±2 plus interior rule.
    series_by_key = {
        (row["benchmark"], row["series"]): row
        for row in inc_series
    }
    nab_event_rows = [row for row in inc_events if row["benchmark"].startswith("NAB_")]
    exact_count = 0
    within_two_count = 0
    interior_count = 0
    derived_clean_count = 0
    clean_mismatches: list[str] = []
    nonclean_reasons: Counter[str] = Counter()
    try:
        for row in nab_event_rows:
            series = series_by_key[(row["benchmark"], row["series"])]
            length = int(float(row["L"]))
            rule = int(float(row["rule"]))
            center = int(float(row["center"]))
            total = int(float(series["T"]))
            start = center - (length - 1) // 2
            end = start + length - 1
            exact = length == rule
            within_two = abs(length - rule) <= 2
            interior = start > 0 and end < total - 1
            derived_clean = within_two and interior
            exact_count += exact
            within_two_count += within_two
            interior_count += interior
            derived_clean_count += derived_clean
            recorded_clean = row["clean"].strip().lower() == "true"
            if derived_clean != recorded_clean:
                clean_mismatches.append(f"{row['benchmark']}/{row['series']}/{row['ev']}")
            if not recorded_clean:
                reasons = []
                if not within_two:
                    reasons.append("length_outside_±2")
                if not interior:
                    reasons.append("boundary")
                nonclean_reasons["+".join(reasons) or "unspecified"] += 1
    except (KeyError, ValueError, TypeError) as exc:
        report.add(
            "FAIL",
            "EVAL-ART-0 clean-window rule arithmetic",
            f"Could not reconcile committed L/rule/center/T values: {exc}.",
            (EA_PER_SERIES, EA_PER_EVENT, EA_PROTOCOL),
        )
    else:
        if len(nab_event_rows) == 55 and exact_count == 34 and within_two_count == 48 and derived_clean_count == 48 and not clean_mismatches:
            report.add(
                "PASS",
                "EVAL-ART-0 exact versus tolerance window counts",
                "From existing per-event L/rule/center plus per-series T: 34/55 lengths equal the rule exactly; 48/55 are within ±2 and interior, matching the 48 recorded clean flags.",
                (EA_PROTOCOL, EA_PER_SERIES, EA_PER_EVENT),
            )
        else:
            report.add(
                "FAIL",
                "EVAL-ART-0 exact versus tolerance window counts",
                f"Observed NAB events={len(nab_event_rows)}, exact={exact_count}, within_2={within_two_count}, interior={interior_count}, derived_clean={derived_clean_count}, clean_mismatches={clean_mismatches[:5]}.",
                (EA_PROTOCOL, EA_PER_SERIES, EA_PER_EVENT),
            )
        if "長度等於 `int(0.1·T/n)`" in contents.get(PROJECT_README, "") and exact_count != within_two_count:
            report.add(
                "WARN",
                "README wording overstates the 48/55 window relation",
                f"README says 48 windows have length equal to int(0.1·T/n), but committed rows show exact equality for {exact_count}/55; the documented 48/55 count is the protocol's ±2-and-interior rule. The original cause of the seven excluded windows (for example, merge versus another annotation-boundary cause) is NOT_VERIFIED from these tables.",
                (PROJECT_README, EA_PROTOCOL, EA_PER_SERIES, EA_PER_EVENT),
            )
        if len(nab_event_rows) - derived_clean_count == 7:
            reason_text = _format_counts(nonclean_reasons)
            report.add(
                "WARN",
                "Seven excluded NAB windows: cause NOT_VERIFIED",
                f"The committed tables classify the seven non-clean rows by observable geometry ({reason_text}), but do not preserve original annotation timestamps or pre-merge windows needed to attribute why those geometries occurred.",
                (EA_PER_SERIES, EA_PER_EVENT, EA_PROTOCOL),
            )

_TABLE_NUMBER_RE = re.compile(r"[+\-−]?\d+(?:\.\d+)?")


def _markdown_table_rows(section: str) -> dict[str, list[str]]:
    """Return markdown table rows keyed by their first cell."""
    rows: dict[str, list[str]] = {}
    for line in section.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip().replace("**", "").replace("†", "") for cell in line.strip().strip("|").split("|")]
        if not cells or not cells[0] or set(cells[0]) <= {"-", ":"}:
            continue
        if cells[0] in rows:
            raise ValueError(f"duplicate markdown table row key {cells[0]!r}")
        rows[cells[0]] = cells
    return rows


def _section_between(document: str, start: str, end: str | None = None) -> str:
    start_index = document.find(start)
    if start_index < 0:
        raise ValueError(f"missing report section {start!r}")
    start_index += len(start)
    if end is None:
        return document[start_index:]
    end_index = document.find(end, start_index)
    if end_index < 0:
        raise ValueError(f"missing report section boundary {end!r} after {start!r}")
    return document[start_index:end_index]


def _cell_numbers(cell: str) -> list[float]:
    return [float(token.replace("−", "-")) for token in _TABLE_NUMBER_RE.findall(cell)]


def _cell_matches(cell: str, expected: Sequence[float], tolerance: float = 0.00051) -> bool:
    observed = _cell_numbers(cell)
    return len(observed) == len(expected) and all(
        abs(actual - float(wanted)) <= tolerance for actual, wanted in zip(observed, expected)
    )


def _protocol_status_thresholds(protocol: str) -> dict[str, float]:
    """Read and parse the predeclared confidence-bound cutoffs from protocol."""
    number = r"([+\-−]?\d+(?:\.\d+)?)"
    declarations = {
        "window_adv": rf"window_adv[:：].*?98\.33% 下界\s*>\s*{number}",
        "core_lower": rf"VUS_core` 的 98\.33% CI 下界\s*>\s*{number}",
        "core_upper": rf"上界\s*<\s*{number}.*?VANISHES",
        "evt_noninferior": rf"evt_core` 非劣：98\.33% 下界\s*>\s*{number}",
        "part_b_lower": rf"Part B 標籤.*?VUS 與 AP 下界都\s*>\s*{number}",
    }
    thresholds: dict[str, float] = {}
    for label, expression in declarations.items():
        match = re.search(expression, protocol)
        if match is None:
            raise ValueError(f"EA_PROTOCOL.md missing declared threshold for {label}")
        thresholds[label] = float(match.group(1).replace("−", "-"))
    if not (
        "→ SURVIVES" in protocol
        and "→ REVERSES" in protocol
        and "→ VANISHES" in protocol
        and "MATCHES_INC_COVERAGE" in protocol
        and "NOT_MATCHED" in protocol
    ):
        raise ValueError("EA_PROTOCOL.md missing predeclared status labels")
    return thresholds


def derive_part_a_statuses(
    contrasts: Mapping[str, Mapping[str, Mapping[str, Any]]],
    thresholds: Mapping[str, float],
) -> tuple[dict[str, dict[str, Any]], str]:
    """Derive predeclared Part A per-arm and aggregate labels from stored CIs."""
    derived: dict[str, dict[str, Any]] = {}
    for arm in sorted(PART_A_PRIMARY):
        arm_values = contrasts.get(arm)
        if not isinstance(arm_values, Mapping):
            raise ValueError(f"missing Part A contrast block for {arm}")
        window_ci = arm_values.get("VUS_window", {}).get("ci98")
        core_ci = arm_values.get("VUS_core", {}).get("ci98")
        evt_ci = arm_values.get("EVT_core_evt", {}).get("ci98")
        if not all(isinstance(ci, (list, tuple)) and len(ci) == 2 for ci in (window_ci, core_ci, evt_ci)):
            raise ValueError(f"missing 98.33% interval for Part A arm {arm}")
        window_adv = float(window_ci[0]) > thresholds["window_adv"]
        core_lower, core_upper = float(core_ci[0]), float(core_ci[1])
        if core_lower > thresholds["core_lower"]:
            core_state = "SURVIVES"
        elif core_upper < thresholds["core_upper"]:
            core_state = "REVERSES"
        else:
            core_state = "VANISHES"
        evt_noninferior = float(evt_ci[0]) > thresholds["evt_noninferior"]
        derived[arm] = {
            "window_adv": window_adv,
            "core": core_state,
            "evt_core_noninferior": evt_noninferior,
        }

    if all(
        values["window_adv"]
        and values["core"] == "SURVIVES"
        and values["evt_core_noninferior"]
        for values in derived.values()
    ):
        label = "NAB_ADVANTAGE_SURVIVES_CORE"
    elif sum(
        values["window_adv"] and values["core"] in {"VANISHES", "REVERSES"}
        for values in derived.values()
    ) >= 2:
        label = "NAB_ADVANTAGE_LABEL_WIDTH_DEPENDENT"
    else:
        label = "INCONCLUSIVE"
    return derived, label


def derive_part_b_label(
    vus_ci95: Sequence[float],
    ap_ci95: Sequence[float],
    threshold: float,
) -> str:
    """Derive the Part B label from the stored VUS/AP lower confidence bounds."""
    if len(vus_ci95) != 2 or len(ap_ci95) != 2:
        raise ValueError("Part B requires two-sided VUS and AP 95% intervals")
    return (
        "MATCHES_INC_COVERAGE"
        if float(vus_ci95[0]) > threshold and float(ap_ci95[0]) > threshold
        else "NOT_MATCHED"
    )


def _e1_numeric_claim_errors(erratum: str, stats: Mapping[str, Any]) -> list[str]:
    """Compare E1's A16_RAW/A240_RAW claims and displayed CIs to stored values."""
    try:
        e1 = _section_between(erratum, "## E1", "## E2")
    except ValueError as exc:
        return [str(exc)]
    number = r"([+\-−]?\d+\.\d+)"
    patterns = {
        "A16 window VUS": rf"窗口標籤優勢（VUS\s*{number}）",
        "A16 core VUS and 98.33% CI": rf"VUS_core\s*{number}，98\.33% CI\s*\[{number},\s*{number}\]",
        "A16 strict AP and 95%/98.33% CIs": rf"嚴格核心 AP 為 INC 較差\s*{number}，\*\*95%\*\* CI\s*\[{number},\s*{number}\]，98\.33% CI\s*\[{number},\s*{number}\]；遮罩核心 AP\s*{number}",
        "A240 core VUS and strict AP": rf"A240_RAW.*?VUS_core\s*{number}，嚴格 AP\s*{number}",
        "A240 masked AP and 98.33% CI": rf"A240_RAW.*?遮罩 AP\s*{number}\s*\[{number},\s*{number}\]",
    }
    observed: dict[str, list[float]] = {}
    errors: list[str] = []
    for label, pattern in patterns.items():
        match = re.search(pattern, e1, flags=re.DOTALL)
        if match is None:
            errors.append(f"E1 claim not found: {label}")
            continue
        observed[label] = [float(group.replace("−", "-")) for group in match.groups()]

    contrasts = stats.get("partA_contrasts", {})

    def values(arm: str, metric: str, interval: str | None = None) -> list[float]:
        record = contrasts[arm][metric]
        result = [float(record["est"])]
        if interval is not None:
            result.extend(float(value) for value in record[interval])
        return result

    expected: dict[str, list[float]] = {}
    try:
        expected["A16 window VUS"] = values("A16_RAW", "VUS_window")
        expected["A16 core VUS and 98.33% CI"] = values("A16_RAW", "VUS_core", "ci98")
        expected["A16 strict AP and 95%/98.33% CIs"] = (
            values("A16_RAW", "AP_core", "ci95")
            + [float(value) for value in contrasts["A16_RAW"]["AP_core"]["ci98"]]
            + values("A16_RAW", "AP_core_masked")
        )
        expected["A240 core VUS and strict AP"] = (
            values("A240_RAW", "VUS_core") + values("A240_RAW", "AP_core")
        )
        expected["A240 masked AP and 98.33% CI"] = values(
            "A240_RAW", "AP_core_masked", "ci98"
        )
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"ea_stats.json lacks E1 contrast values: {exc}")
        return errors

    for label, expected_values in expected.items():
        if label in observed and (
            len(observed[label]) != len(expected_values)
            or any(abs(actual - wanted) > 0.00051 for actual, wanted in zip(observed[label], expected_values))
        ):
            errors.append(f"E1 {label} values={observed[label]}, ea_stats.json={expected_values}")
    return errors


def _validate_evalart_report_values(
    report: AuditReport,
    contents: Mapping[str, str],
) -> None:
    """Reconcile displayed result-table numbers to existing ea_stats values."""
    try:
        result = contents[EA_RESULT]
        erratum = contents[EA_ERRATUM]
        stats = _parse_json(contents[EA_STATS], EA_STATS)
        primary_rows = _markdown_table_rows(
            _section_between(result, "### 1.1", "### 1.2")
        )
        arm_mean_rows = _markdown_table_rows(
            _section_between(result, "### 1.2", "### 1.3")
        )
        part_b_rows = _markdown_table_rows(
            _section_between(result, "## 2. Part B", "## 3.")
        )
        erratum_e2_rows = _markdown_table_rows(
            _section_between(erratum, "## E2", "## E3")
        )
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        report.add(
            "FAIL",
            "EVAL-ART-0 report-value reconciliation inputs",
            str(exc),
            (EA_RESULT, EA_ERRATUM, EA_STATS),
        )
        return

    errors: list[str] = []
    contrasts = stats.get("partA_contrasts", {})
    statuses = stats.get("partA_status", {})
    for arm in sorted(PART_A_PRIMARY):
        cells = primary_rows.get(arm)
        values = contrasts.get(arm, {})
        status = statuses.get(arm, {})
        if cells is None or len(cells) < 6:
            errors.append(f"EA_RESULT primary row {arm} missing or malformed")
            continue
        for cell_index, metric_name in ((1, "VUS_window"), (2, "VUS_core"), (4, "EVT_core_evt")):
            metric = values.get(metric_name, {})
            expected = [metric.get("est"), *metric.get("ci98", [])]
            if len(expected) != 3 or not _cell_matches(cells[cell_index], expected):
                errors.append(
                    f"EA_RESULT {arm}/{metric_name} cell={cells[cell_index]!r} stats={expected}"
                )
        expected_core_status = status.get("core")
        observed_core_status = cells[3].strip()
        if expected_core_status != observed_core_status:
            errors.append(
                f"EA_RESULT {arm}/core status={observed_core_status!r} stats={expected_core_status!r}"
            )
        expected_noninferior = "是" if status.get("evt_core_noninferior") else "否"
        if cells[5].strip() != expected_noninferior:
            errors.append(
                f"EA_RESULT {arm}/evt_core_noninferior={cells[5]!r} stats={expected_noninferior!r}"
            )

    arm_mean_names = (
        "A240_RAW",
        "INC",
        "FP",
        "RAW_APk3_ovl",
        "A16_RAW",
        "B16_RAW",
        "B240_RAW",
        "FIXED",
        "CHRONOS",
        "DIFF",
    )
    arm_mean_keys = ("VUS", "VUS_core", "AP", "AP_core", "AP_core_masked")
    arm_means = stats.get("partA_arm_means", {})
    event_means = stats.get("partA_event_means", {}).get("evt_core", {})
    peak = stats.get("partA_peak", {})
    for arm in arm_mean_names:
        cells = arm_mean_rows.get(arm)
        if cells is None or len(cells) < 8:
            errors.append(f"EA_RESULT arm-mean row {arm} missing or malformed")
            continue
        expected_values = [
            arm_means.get(key, {}).get(arm)
            for key in arm_mean_keys
        ] + [event_means.get(arm), peak.get(arm, {}).get("hit16")]
        for cell_index, expected in enumerate(expected_values, start=1):
            if expected is None or not _cell_matches(cells[cell_index], [expected]):
                errors.append(
                    f"EA_RESULT arm means {arm}/{cell_index} cell={cells[cell_index]!r} stats={expected!r}"
                )

    fixed = contrasts.get("FIXED", {})
    erratum_rows = (
        ("VUS", "VUS_window", "VUS_core"),
        ("AP（窗口／嚴格核心）", "AP_window", "AP_core"),
    )
    for row_name, window_metric, core_metric in erratum_rows:
        cells = erratum_e2_rows.get(row_name)
        if cells is None or len(cells) < 3:
            errors.append(f"Erratum E2 row {row_name!r} missing or malformed")
            continue
        for cell_index, metric_name in ((1, window_metric), (2, core_metric)):
            metric = fixed.get(metric_name, {})
            expected = [metric.get("est"), *metric.get("ci98", [])]
            if len(expected) != 3 or not _cell_matches(cells[cell_index], expected):
                errors.append(
                    f"Erratum E2 {row_name}/{metric_name} cell={cells[cell_index]!r} stats={expected}"
                )
    for row_name, metric_name in (("遮罩核心 AP", "AP_core_masked"), ("evt_core", "EVT_core_evt")):
        cells = erratum_e2_rows.get(row_name)
        if cells is None or len(cells) < 3:
            errors.append(f"Erratum E2 row {row_name!r} missing or malformed")
            continue
        metric = fixed.get(metric_name, {})
        expected = [metric.get("est"), *metric.get("ci98", [])]
        if len(expected) != 3 or not _cell_matches(cells[2], expected):
            errors.append(
                f"Erratum E2 {row_name}/{metric_name} cell={cells[2]!r} stats={expected}"
            )

    part_b = stats.get("partB", {})
    for arm in sorted(PART_A_PRIMARY):
        cells = part_b_rows.get(arm)
        metrics = part_b.get(arm, {})
        if cells is None or len(cells) < 6:
            errors.append(f"EA_RESULT Part B row {arm} missing or malformed")
            continue
        vus_inc = metrics.get("VUS", {}).get("vs_INC", {})
        expected_vus = [vus_inc.get("est"), *vus_inc.get("ci95", [])]
        if len(expected_vus) != 3 or not _cell_matches(cells[1], expected_vus):
            errors.append(f"EA_RESULT Part B {arm}/VUS vs INC cell={cells[1]!r} stats={expected_vus}")
        simple_cells = (
            (2, metrics.get("AP", {}).get("vs_INC", {}).get("est"), "AP vs INC"),
            (3, metrics.get("EVT", {}).get("vs_INC", {}).get("est"), "EVT vs INC"),
            (4, metrics.get("VUS", {}).get("vs_raw", {}).get("est"), "VUS vs raw"),
            (5, metrics.get("EVT", {}).get("vs_raw", {}).get("est"), "EVT vs raw"),
        )
        for cell_index, expected, label in simple_cells:
            if expected is None or not _cell_matches(cells[cell_index], [expected]):
                errors.append(
                    f"EA_RESULT Part B {arm}/{label} cell={cells[cell_index]!r} stats={expected!r}"
                )

    if errors:
        report.add(
            "FAIL",
            "EVAL-ART-0 reported numeric table values",
            f"Existing result/erratum table cells do not reconcile to ea_stats.json at displayed 3-decimal precision: {errors[:12]}.",
            (EA_RESULT, EA_ERRATUM, EA_STATS),
        )
    else:
        report.add(
            "PASS",
            "EVAL-ART-0 reported numeric table values",
            "Primary Part A contrast rows, all 10 displayed Part A arm-mean rows, the INC−FIXED VUS/AP erratum rows, and all three Part B summary rows match ea_stats.json at displayed 3-decimal precision. This compares existing values only; it does not recompute metrics or intervals.",
            (EA_RESULT, EA_ERRATUM, EA_STATS),
        )

    e1_errors = _e1_numeric_claim_errors(contents.get(EA_ERRATUM, ""), stats)
    if e1_errors:
        report.add(
            "FAIL",
            "EVAL-ART-0 Erratum E1 numeric claims",
            f"E1 values/CIs do not reconcile to existing A16_RAW/A240_RAW contrasts at displayed precision: {e1_errors}.",
            (EA_ERRATUM, EA_STATS),
        )
    else:
        report.add(
            "PASS",
            "EVAL-ART-0 Erratum E1 numeric claims",
            "The E1 INC−A16_RAW window/core VUS and strict/masked AP claims, their displayed 95%/98.33% CIs, and the A240_RAW core/masked AP claims/CIs match existing ea_stats.json values at 3-decimal precision.",
            (EA_ERRATUM, EA_STATS),
        )

    _validate_ea_status_rules(report, contents)


def _validate_ea_status_rules(report: AuditReport, contents: Mapping[str, str]) -> None:
    try:
        protocol = contents[EA_PROTOCOL]
        result = contents[EA_RESULT]
        stats = _parse_json(contents[EA_STATS], EA_STATS)
        thresholds = _protocol_status_thresholds(protocol)
        derived_a, derived_label = derive_part_a_statuses(
            stats.get("partA_contrasts", {}), thresholds
        )
        stored_a = stats.get("partA_status", {})
        part_b = stats.get("partB", {})
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        report.add(
            "FAIL",
            "EVAL-ART-0 predeclared status rules",
            str(exc),
            (EA_PROTOCOL, EA_RESULT, EA_STATS),
        )
        return

    errors: list[str] = []
    if derived_a != stored_a:
        errors.append(f"Part A derived statuses={derived_a}, stored statuses={stored_a}")
    if stats.get("partA_label") != derived_label:
        errors.append(f"Part A derived label={derived_label}, stored label={stats.get('partA_label')!r}")
    if f"Part A = `{derived_label}`" not in result:
        errors.append(f"EA_RESULT does not report Part A label {derived_label}")

    derived_b: dict[str, str] = {}
    for arm in sorted(PART_A_PRIMARY):
        values = part_b.get(arm, {})
        try:
            vus_ci = values["VUS"]["vs_INC"]["ci95"]
            ap_ci = values["AP"]["vs_INC"]["ci95"]
            label = derive_part_b_label(vus_ci, ap_ci, thresholds["part_b_lower"])
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"Part B {arm} cannot derive label: {exc}")
            continue
        derived_b[arm] = label
        if values.get("label") != label:
            errors.append(f"Part B {arm} derived label={label}, stored label={values.get('label')!r}")
    if set(derived_b) != PART_A_PRIMARY:
        errors.append(f"Part B arms derived={sorted(derived_b)}, expected={sorted(PART_A_PRIMARY)}")
    if derived_b and all(label == "NOT_MATCHED" for label in derived_b.values()):
        if "三個 MA240 臂都 `NOT_MATCHED`" not in result:
            errors.append("EA_RESULT does not report the derived three-arm NOT_MATCHED outcome")

    if errors:
        report.add(
            "FAIL",
            "EVAL-ART-0 predeclared status rules",
            f"Status calculation/reconciliation errors: {errors}.",
            (EA_PROTOCOL, EA_RESULT, EA_STATS),
        )
    else:
        derived_summary = ", ".join(
            f"{arm}={status['core']}/window_adv={status['window_adv']}/evt_noninferior={status['evt_core_noninferior']}"
            for arm, status in sorted(derived_a.items())
        )
        report.add(
            "PASS",
            "EVAL-ART-0 predeclared status rules",
            f"Derived Part A from protocol 98.33% bounds (window/core > 0, evt_core > {thresholds['evt_noninferior']}) as {derived_label}: {derived_summary}; derived Part B from protocol 95% VUS/AP lower bounds > {thresholds['part_b_lower']} as {derived_b}. Results match ea_stats.json and EA_RESULT; no metric or interval values were recomputed.",
            (EA_PROTOCOL, EA_RESULT, EA_STATS),
        )


def _normalized_upstream_key(row: Mapping[str, str], group: str, evidence_path: str) -> str:
    series = (row.get("series") or "").strip()
    prefix = f"{group}_"
    if not series.startswith(prefix):
        raise ValueError(f"{evidence_path}: unexpected {group} source series key {series!r}")
    return series[len(prefix) :]


def _normalized_public_key(row: Mapping[str, str], field: str, evidence_path: str) -> str:
    raw = (row.get(field) or "").strip()
    if not raw:
        raise ValueError(f"{evidence_path}: empty public key field {field}")
    return raw[:-4] if raw.endswith(".csv") else raw


def _family_macro_delta(
    rows: Sequence[Mapping[str, str]],
    fixed_field: str,
    competitor_field: str,
    family_field: str = "family",
    evidence_path: str = EXT_PER_SERIES,
) -> float:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row[family_field]].append(
            _float(row, fixed_field, evidence_path) - _float(row, competitor_field, evidence_path)
        )
    if not grouped:
        raise ValueError(f"{evidence_path}: cannot average an empty family set")
    return sum(sum(values) / len(values) for values in grouped.values()) / len(grouped)


def _mean(rows: Sequence[Mapping[str, str]], field: str, evidence_path: str) -> float:
    if not rows:
        raise ValueError(f"{evidence_path}: cannot average zero rows")
    return sum(_float(row, field, evidence_path) for row in rows) / len(rows)


def _validate_extjoin(report: AuditReport, contents: Mapping[str, str]) -> None:
    try:
        result = contents[EXT_RESULT]
        summary = _parse_json(contents[EXT_SUMMARY], EXT_SUMMARY)
        output_fields, output_rows = _parse_csv(contents[EXT_PER_SERIES], EXT_PER_SERIES)
        ex_fields, ex_rows = _parse_csv(contents[EXT_EEXPAND], EXT_EEXPAND)
        ee_fields, ee_rows = _parse_csv(contents[EXT_EENC], EXT_EENC)
        public_paths = (EXT_TSBAD, EXT_MMPAD, EXT_SYNTROPIC, EXT_TIMERCD, EXT_TSPULSE, EXT_CHARM)
        public_tables: dict[str, tuple[list[str], list[dict[str, str]]]] = {
            path: _parse_csv(contents[path], path) for path in public_paths
        }
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        report.add(
            "FAIL",
            "EXT-JOIN-0 input parse",
            str(exc),
            (EXT_RESULT, EXT_SUMMARY, EXT_PER_SERIES, EXT_EEXPAND, EXT_EENC, EXT_TSBAD, EXT_MMPAD, EXT_SYNTROPIC, EXT_TIMERCD, EXT_TSPULSE, EXT_CHARM),
        )
        return

    required_output_fields = {
        "set",
        "family",
        "key",
        "VUS|ORIG",
        "VUS|FIXED",
        "Sub-PCA",
        "POLY",
        "MatrixProfile",
        *EXT_COMPARATORS,
    }
    if not required_output_fields.issubset(output_fields):
        report.add(
            "FAIL",
            "EXT-JOIN-0 output schema",
            f"Missing fields={sorted(required_output_fields - set(output_fields))}.",
            (EXT_PER_SERIES,),
        )
        return

    expected_counts = {"X": 188, "Z": 84}
    output_by_set = {
        group: [row for row in output_rows if row["set"] == group]
        for group in expected_counts
    }
    output_key_sets: dict[str, set[str]] = {}
    output_duplicates: dict[str, int] = {}
    for group, rows in output_by_set.items():
        keys = [row.get("key", "").strip() for row in rows]
        output_key_sets[group] = set(keys)
        output_duplicates[group] = len(keys) - len(set(keys))

    source_groups = {"X": (ex_fields, ex_rows, EXT_EEXPAND), "Z": (ee_fields, ee_rows, EXT_EENC)}
    source_rows_by_set: dict[str, list[dict[str, str]]] = {}
    source_maps: dict[str, dict[str, dict[str, str]]] = {}
    source_family_counts: dict[str, Counter[str]] = {}
    source_errors: list[str] = []
    for group, (fields, rows, path) in source_groups.items():
        if not {"group", "series", "family", "VUS|FIXED", "VUS|ORIG", "VUS|SubPCA", "VUS|POLY", "VUS|MP"}.issubset(fields):
            source_errors.append(f"{path} missing required series/score fields")
            continue
        selected = [row for row in rows if row["group"] == group]
        try:
            keyed = {_normalized_upstream_key(row, group, path): row for row in selected}
        except ValueError as exc:
            source_errors.append(str(exc))
            continue
        if len(keyed) != len(selected):
            source_errors.append(f"{path} has duplicate normalized {group} keys")
        source_rows_by_set[group] = selected
        source_maps[group] = keyed
        source_family_counts[group] = Counter(row["family"] for row in selected)

    public_key_maps: dict[str, dict[str, dict[str, str]]] = {}
    public_errors: list[str] = []
    for path, (fields, rows) in public_tables.items():
        key_field = "filename" if "filename" in fields else "file" if "file" in fields else ""
        if not key_field:
            public_errors.append(f"{path} lacks file/filename key")
            continue
        try:
            keyed = {_normalized_public_key(row, key_field, path): row for row in rows}
        except ValueError as exc:
            public_errors.append(str(exc))
            continue
        if len(keyed) != len(rows):
            public_errors.append(f"{path} has duplicate normalized keys")
        public_key_maps[path] = keyed

    key_count_ok = (
        set(row.get("set", "") for row in output_rows) == set(expected_counts)
        and all(len(output_by_set[group]) == expected_counts[group] for group in expected_counts)
        and all(output_duplicates[group] == 0 for group in expected_counts)
        and not source_errors
        and not public_errors
    )
    key_consistency_errors = list(source_errors) + list(public_errors)
    for group, expected_count in expected_counts.items():
        if group not in source_maps:
            key_consistency_errors.append(f"missing {group} upstream source map")
            continue
        if len(source_rows_by_set[group]) != expected_count:
            key_consistency_errors.append(
                f"{group} upstream source rows={len(source_rows_by_set[group])}, expected={expected_count}"
            )
        if output_key_sets[group] != set(source_maps[group]):
            key_consistency_errors.append(f"{group} output keys differ from upstream series keys")
        output_families = Counter(row["family"] for row in output_by_set[group])
        if output_families != source_family_counts.get(group, Counter()):
            key_consistency_errors.append(f"{group} output family counts differ from upstream table")
        for public_path, keyed in public_key_maps.items():
            missing = set(source_maps[group]) - set(keyed)
            if missing:
                key_consistency_errors.append(f"{public_path} lacks {len(missing)} {group} join keys")

    if key_count_ok and not key_consistency_errors:
        report.add(
            "PASS",
            "EXT-JOIN-0 versioned key uniqueness and sample counts",
            "X=188 and Z=84 output keys exactly match their E-EXPAND/E-ENC source groups; keys are unique in source and output, family counts reconcile, and each public comparator snapshot contains every join key.",
            (EXT_RESULT, EXT_PER_SERIES, EXT_EEXPAND, EXT_EENC, EXT_TSBAD, EXT_MMPAD, EXT_SYNTROPIC, EXT_TIMERCD, EXT_TSPULSE, EXT_CHARM),
        )
    else:
        report.add(
            "FAIL",
            "EXT-JOIN-0 versioned key uniqueness and sample counts",
            f"Counts/uniqueness ok={key_count_ok}; details={key_consistency_errors}; observed output X/Z={len(output_by_set['X'])}/{len(output_by_set['Z'])}.",
            (EXT_RESULT, EXT_PER_SERIES, EXT_EEXPAND, EXT_EENC, EXT_TSBAD, EXT_MMPAD, EXT_SYNTROPIC, EXT_TIMERCD, EXT_TSPULSE, EXT_CHARM),
        )

    summary_counts_ok = all(
        summary.get(group, {}).get("n") == count
        and summary.get(group, {}).get("families") == dict(Counter(row["family"] for row in output_by_set[group]))
        for group, count in expected_counts.items()
    )
    if summary_counts_ok:
        report.add(
            "PASS",
            "EXT-JOIN-0 summary population",
            "extjoin_summary.json repeats the per-series sample and family counts for X=188/12 families and Z=84/7 families.",
            (EXT_SUMMARY, EXT_PER_SERIES),
        )
    else:
        report.add(
            "FAIL",
            "EXT-JOIN-0 summary population",
            f"Summary X/Z counts or family maps disagree with per-series rows: X={summary.get('X', {})}; Z={summary.get('Z', {})}.",
            (EXT_SUMMARY, EXT_PER_SERIES),
        )

    # Check the three same-sequence evaluator comparisons using only score
    # columns in the committed per-series inputs and pinned TSB-AD snapshot.
    parity_pairs = (("VUS|SubPCA", "Sub-PCA"), ("VUS|POLY", "POLY"), ("VUS|MP", "MatrixProfile"))
    parity_summary: dict[str, dict[str, float]] = {}
    parity_errors: list[str] = []
    tsbad_map = public_key_maps.get(EXT_TSBAD, {})
    for group in ("X", "Z"):
        if group not in source_maps:
            parity_errors.append(f"missing {group} source keys")
            continue
        source_map = source_maps[group]
        per_metric: dict[str, float] = {}
        for source_field, public_field in parity_pairs:
            residuals = []
            for key, source_row in source_map.items():
                public_row = tsbad_map.get(key)
                if public_row is None:
                    parity_errors.append(f"TSB-AD snapshot missing key {key!r}")
                    continue
                try:
                    residuals.append(
                        abs(
                            _float(source_row, source_field, source_groups[group][2])
                            - _float(public_row, public_field, EXT_TSBAD)
                        )
                    )
                except ValueError as exc:
                    parity_errors.append(str(exc))
            if len(residuals) != expected_counts[group]:
                parity_errors.append(f"{group}/{source_field} parity sample n={len(residuals)}")
            if residuals:
                maximum = max(residuals)
                per_metric[source_field] = maximum
                reported = summary.get(group, {}).get("evaluator_parity_max_abs", {}).get(f"VUS|{source_field.split('|', 1)[1]}")
                # extjoin.py writes the alias VUS|MP for MatrixProfile.
                if source_field == "VUS|MP":
                    reported = summary.get(group, {}).get("evaluator_parity_max_abs", {}).get("VUS|MP")
                if not isinstance(reported, (int, float)) or not math.isclose(maximum, float(reported), rel_tol=0.0, abs_tol=1e-12):
                    parity_errors.append(f"{group}/{source_field} max residual {maximum} differs from summary {reported!r}")
        parity_summary[group] = per_metric
    if not parity_errors:
        details = "; ".join(
            f"{group}: " + ", ".join(f"{name} max|Δ|={value:.6g}" for name, value in metrics.items())
            for group, metrics in parity_summary.items()
        )
        report.add(
            "PASS",
            "EXT-JOIN-0 same-sequence evaluator parity",
            f"Per-series source rows are paired by key to the TSB-AD snapshot; recomputed maximum absolute residuals match the committed summary ({details}).",
            (EXT_PER_SERIES, EXT_EEXPAND, EXT_EENC, EXT_TSBAD, EXT_SUMMARY),
        )
    else:
        report.add(
            "FAIL",
            "EXT-JOIN-0 same-sequence evaluator parity",
            "; ".join(parity_errors[:8]),
            (EXT_PER_SERIES, EXT_EEXPAND, EXT_EENC, EXT_TSBAD, EXT_SUMMARY),
        )

    m0_identity_ok = (
        "FIXED 是 ViT4TS 的 M0（median）記憶，不是 OEWK" in result
        and "X／Z 上沒有 OEWK 向量" in result
        and "VUS|FIXED" in output_fields
        and not any("OEWK" in field.upper() for field in output_fields)
        and "VUS|FIXED" in ex_fields
        and "VUS|ORIG" in ex_fields
        and "VUS|FIXED" in ee_fields
        and "VUS|ORIG" in ee_fields
    )
    if m0_identity_ok:
        report.add(
            "PASS",
            "EXT-JOIN-0 FIXED/M0 identity",
            "Report explicitly identifies FIXED as ViT4TS M0/median and says there is no OEWK vector; committed paired tables contain FIXED and ORIG columns but no OEWK output column.",
            (EXT_RESULT, EXT_PER_SERIES, EXT_EEXPAND, EXT_EENC),
        )
    else:
        report.add(
            "FAIL",
            "EXT-JOIN-0 FIXED/M0 identity",
            "The committed report wording or per-series columns no longer establish the FIXED/M0-only scope.",
            (EXT_RESULT, EXT_PER_SERIES, EXT_EEXPAND, EXT_EENC),
        )

    average_errors: list[str] = []
    rounded_means: dict[str, dict[str, float]] = {}
    for group in ("X", "Z"):
        rows = output_by_set[group]
        set_means: dict[str, float] = {}
        group_summary = summary.get(group, {})
        for output_field in ("VUS|FIXED", *EXT_COMPARATORS):
            set_means[output_field] = _mean(rows, output_field, EXT_PER_SERIES)
        rounded_means[group] = set_means
        for comparator in EXT_COMPARATORS:
            details = group_summary.get("FIXED_minus", {}).get(comparator)
            if not isinstance(details, dict):
                average_errors.append(f"{group}/{comparator} summary paired estimate is missing")
                continue
            observed_delta = _family_macro_delta(rows, "VUS|FIXED", comparator)
            n_better = sum(_float(row, "VUS|FIXED", EXT_PER_SERIES) > _float(row, comparator, EXT_PER_SERIES) for row in rows)
            n = len(rows)
            if not math.isclose(observed_delta, float(details.get("est", math.nan)), rel_tol=0.0, abs_tol=1e-10):
                average_errors.append(f"{group}/{comparator} family-macro paired mean {observed_delta} != summary {details.get('est')!r}")
            if details.get("n") != n or details.get("n_fixed_better") != n_better:
                average_errors.append(f"{group}/{comparator} n/better={details.get('n')}/{details.get('n_fixed_better')}, rows={n}/{n_better}")
            if not math.isclose(float(details.get("fixed_pooled", math.nan)), set_means["VUS|FIXED"], rel_tol=0.0, abs_tol=1e-10):
                average_errors.append(f"{group}/{comparator} pooled FIXED mean differs from summary")
            if not math.isclose(float(details.get("comp_pooled", math.nan)), set_means[comparator], rel_tol=0.0, abs_tol=1e-10):
                average_errors.append(f"{group}/{comparator} pooled comparator mean differs from summary")
        # The narrative reports pooled means rounded to three decimal places.
        for field, report_name in EXT_REPORT_MEAN_NAMES.items():
            rounded = f"{set_means[field]:.3f}"
            expected_phrase = f"{report_name} {rounded}"
            if expected_phrase not in result:
                average_errors.append(f"{group}/{field} narrative lacks reported pooled mean {expected_phrase!r}")

    if not average_errors:
        paired = "; ".join(
            f"{group} FIXED−MMPAD macro paired mean={summary[group]['FIXED_minus']['MMPAD']['est']:+.3f} (n={len(output_by_set[group])})"
            for group in ("X", "Z")
        )
        report.add(
            "PASS",
            "EXT-JOIN-0 reported paired averages",
            f"All seven family-weighted paired deltas, pooled means, and winner counts in extjoin_summary.json reconcile to the committed per-series rows; narrative pooled means round as shown. {paired}. Bootstrap intervals were not recomputed.",
            (EXT_RESULT, EXT_SUMMARY, EXT_PER_SERIES),
        )
    else:
        report.add(
            "FAIL",
            "EXT-JOIN-0 reported paired averages",
            "; ".join(average_errors[:12]),
            (EXT_RESULT, EXT_SUMMARY, EXT_PER_SERIES),
        )

    version_doc_ok = (
        "@`303dffb`" in result
        and "E-EXPAND（PR #37）" in result
        and "E-ENC" in result
        and "303dffb" in EXT_TSBAD
    )
    report.add(
        "PASS" if version_doc_ok else "FAIL",
        "EXT-JOIN-0 snapshot version labels",
        "The report pins the public TSB-AD table to 303dffb and names E-EXPAND PR #37 plus E-ENC." if version_doc_ok else "The report and pinned snapshot path do not agree on the recorded source versions.",
        (EXT_RESULT, EXT_TSBAD, EXT_EEXPAND, EXT_EENC),
    )
    report.add(
        "WARN",
        "EXT-JOIN-0 upstream provenance NOT_VERIFIED",
        "The TSB-AD input filename carries abbreviated revision 303dffb, but the audit cannot independently verify its upstream commit contents; the committed E-EXPAND/E-ENC CSV snapshots do not pin full source commit IDs. No network or outside-repository source was read.",
        (EXT_RESULT, EXT_TSBAD, EXT_EEXPAND, EXT_EENC),
    )

    # The implementation contract for FIXED is intentionally outside this
    # report/manifest/table-only verifier boundary.  The report establishes
    # the intended M0 label; the code path itself remains uninspected here.
    report.add(
        "WARN",
        "EXT-JOIN-0 implementation identity NOT_VERIFIED",
        "The result names FIXED as M0/median and excludes OEWK, but this verifier does not inspect the implementation's per-position median plus patched isin(idx) aggregation path; report-level identity is not an implementation audit.",
        (EXT_RESULT, EXT_EEXPAND, EXT_EENC, "NOT_READ: ex_score.py:59-72 (outside allowlist)"),
    )

    if "零運算" in result and "B=10,000" in result and "bootstrap" in result:
        report.add(
            "WARN",
            "EXT-JOIN-0 zero-computation wording",
            "The report labels the join zero-computation while also reporting family-stratified B=10,000 bootstrap intervals; interpret zero-computation as no new score/label/encoding generation. This verifier reconciles existing point averages and does not verify or rerun the bootstrap implementation.",
            (EXT_RESULT, EXT_SUMMARY, EXT_PER_SERIES),
        )

    limitation_tokens = (
        "已曝光",
        "不是 OEWK",
        "專有嵌入 API、不可重現",
        "乾淨 train prefix",
        "調參過程未檢查",
        "資訊資格不同",
        "CI 偏樂觀",
    )
    limitations_ok = all(token in result for token in limitation_tokens)
    if limitations_ok:
        report.add(
            "PASS",
            "EXT-JOIN-0 limitations disclosure",
            "Committed result states the exposed-data and FIXED/M0 scope, proprietary/clean-prefix comparator qualifications, unchecked leaderboard tuning, information-qualification differences, and optimistic singleton-family CI limitation.",
            (EXT_RESULT,),
        )
    else:
        report.add(
            "FAIL",
            "EXT-JOIN-0 limitations disclosure",
            f"One or more required limitation statements are absent: {[token for token in limitation_tokens if token not in result]}.",
            (EXT_RESULT,),
        )


def _validate_followup_document_drift(
    report: AuditReport,
    contents: Mapping[str, str],
) -> None:
    result = contents.get(EA_RESULT, "")
    erratum = contents.get(EA_ERRATUM, "")
    ext_result = contents.get(EXT_RESULT, "")
    evidence_map = contents.get(EVIDENCE_MAP, "")
    forensics_early = contents.get(FORENSICS_EARLY, "")
    forensics_late = contents.get(FORENSICS_LATE, "")
    ext_z_count = 0
    try:
        _, ext_rows = _parse_csv(contents[EXT_PER_SERIES], EXT_PER_SERIES)
        ext_z_count = sum(row.get("set") == "Z" for row in ext_rows)
    except (KeyError, ValueError):
        pass

    if "INC 在 16 臂中的排名" in result and "「16 臂排名」實為 19 臂" in erratum and ext_z_count == 84:
        report.add(
            "WARN",
            "EA-RESULT historical arm-ranking wording",
            "EA_RESULT.md still says INC ranks among 16 arms, while Erratum E4 corrects the overall result table/ranking to 19 arms including three MA240 arms; table counts confirm 19 output arms. The original report is retained unchanged.",
            (EA_RESULT, EA_ERRATUM, EA_PER_SERIES),
        )

    if "Z（85）" in evidence_map and "188 + 85 條" in forensics_late and ext_z_count == 84:
        clarified = "85（84 有效" in forensics_early or "85 條（84" in forensics_early
        report.add(
            "WARN",
            "TSB-AD-U Z inventory versus EXT-JOIN denominator",
            f"A_EVIDENCE_MAP and late forensics inventory say X=188/Z=85, while EXT-JOIN's committed joined output has Z={ext_z_count}; early forensics describes 85 source entries with 84 effective. Treat 85 as the broader inventory and 84 as the joined denominator; the omitted-row identity is NOT_VERIFIED by this join snapshot.",
            (EVIDENCE_MAP, FORENSICS_EARLY, FORENSICS_LATE, EXT_RESULT, EXT_PER_SERIES, EXT_EENC),
        )
    elif ext_z_count:
        report.add(
            "PASS",
            "TSB-AD-U Z inventory wording",
            f"EXT-JOIN committed output contains Z={ext_z_count} rows; the broader report inventories do not create a second joined denominator.",
            (EVIDENCE_MAP, FORENSICS_EARLY, FORENSICS_LATE, EXT_PER_SERIES),
        )


def verify(reader: TextReader | None = None) -> AuditReport:
    """Audit committed inputs and return findings without writing files."""
    source = reader or CommittedArtifactReader()
    report = AuditReport()
    contents: dict[str, str] = {}
    for path in sorted(INPUT_PATHS):
        try:
            # Recheck here even for injected readers so tests and future callers
            # cannot accidentally broaden the production input boundary.
            safe_path = CommittedArtifactReader._validate_path(path)
            contents[safe_path] = source.read_text(safe_path)
        except (ArtifactAccessError, OSError, KeyError, UnicodeError) as exc:
            report.add("FAIL", "Committed input unavailable", str(exc), (path,))
    if len(contents) != len(INPUT_PATHS):
        # Continue through any section whose inputs are available so one missing
        # blob does not hide all of the other concrete failures.
        pass
    for title, section in (
        ("Evidence ledger", _compare_ledger),
        ("EVAL-ART-0", _validate_evalart),
        ("EVAL-ART-0 reported numeric tables", _validate_evalart_report_values),
        ("EXT-JOIN-0", _validate_extjoin),
    ):
        try:
            section(report, contents)
        except Exception as exc:  # keep malformed/incomplete input as an audit finding
            report.add(
                "FAIL",
                f"{title} audit stopped safely",
                f"Unexpected input shape or calculation error: {type(exc).__name__}: {exc}.",
                tuple(sorted(INPUT_PATHS)),
            )
    try:
        _validate_followup_document_drift(report, contents)
    except Exception as exc:
        report.add(
            "FAIL",
            "Follow-up document checks stopped safely",
            f"Unexpected input shape or calculation error: {type(exc).__name__}: {exc}.",
            (EA_RESULT, EA_ERRATUM, EVIDENCE_MAP, FORENSICS_EARLY, FORENSICS_LATE, EXT_PER_SERIES),
        )
    scope_status = "PASS" if len(contents) == len(INPUT_PATHS) else "FAIL"
    report.add(
        scope_status,
        "Read-only scope guard",
        f"Read {len(contents)}/{len(INPUT_PATHS)} allowlisted committed text artifacts; no raw label files, study/source scripts, logs, model/scorer execution, network calls, or working-tree artifact contents were used.",
        (ARTIFACT_ROOT,),
    )
    return report


def main() -> int:
    report = verify()
    print(report.render())
    return report.exit_code


if __name__ == "__main__":
    sys.exit(main())
