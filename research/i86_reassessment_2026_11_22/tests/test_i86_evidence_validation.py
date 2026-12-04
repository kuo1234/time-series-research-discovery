from __future__ import annotations

import sys
from pathlib import Path

import pytest


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

import verify_evidence as audit  # noqa: E402


class MappingReader:
    def __init__(self, values: dict[str, str]) -> None:
        self.values = values
        self.read_paths: list[str] = []

    def read_text(self, relative_path: str) -> str:
        self.read_paths.append(relative_path)
        if relative_path not in self.values:
            raise KeyError(f"missing fixture artifact: {relative_path}")
        return self.values[relative_path]


def test_family_weighted_paired_mean_uses_existing_rows_only() -> None:
    rows = [
        {"family": "A", "fixed": "0.8", "base": "0.6"},
        {"family": "A", "fixed": "0.5", "base": "0.4"},
        {"family": "B", "fixed": "0.9", "base": "0.2"},
    ]

    # Mean(A deltas)=0.15 and mean(B deltas)=0.70, then equal family weights.
    assert audit._family_macro_delta(rows, "fixed", "base") == pytest.approx(0.425)


@pytest.mark.parametrize(
    "path",
    [
        "../labels.csv",
        "/tmp/labels.csv",
        "research/i86_reassessment_2026_11_22/evalart/code/ea_eval.py",
        "research/i86_reassessment_2026_11_22/not_allowlisted.csv",
    ],
)
def test_committed_reader_rejects_unsafe_or_non_allowlisted_paths(path: str) -> None:
    with pytest.raises(audit.ArtifactAccessError, match="refused non-allowlisted"):
        audit.CommittedArtifactReader._validate_path(path)


def test_csv_parser_rejects_incomplete_or_unsafe_rows() -> None:
    with pytest.raises(ValueError, match="header is missing"):
        audit._parse_csv("", "fixture.csv")

    with pytest.raises(ValueError, match="more fields than the header"):
        audit._parse_csv("a,b\n1,2,3\n", "fixture.csv")


def test_report_numeric_cells_match_only_displayed_rounding() -> None:
    assert audit._cell_matches("−0.007 [−0.079, +0.054]", [-0.0071, -0.0792, 0.0541])
    assert not audit._cell_matches("+0.139 [+0.065, +0.209]", [0.19, 0.065, 0.209])


def test_markdown_table_parser_rejects_duplicate_row_keys() -> None:
    table = "| Arm | Value |\n|---|---|\n| INC | 0.5 |\n| INC | 0.6 |\n"

    with pytest.raises(ValueError, match="duplicate markdown table row key"):
        audit._markdown_table_rows(table)


def _contrast(window_ci: list[float], core_ci: list[float], evt_ci: list[float]) -> dict:
    return {
        "VUS_window": {"ci98": window_ci},
        "VUS_core": {"ci98": core_ci},
        "EVT_core_evt": {"ci98": evt_ci},
    }


def test_part_a_status_derivation_obeys_strict_protocol_boundaries() -> None:
    thresholds = {
        "window_adv": 0.0,
        "core_lower": 0.0,
        "core_upper": 0.0,
        "evt_noninferior": -0.02,
    }
    contrasts = {
        "DIFF": _contrast([0.01, 0.1], [0.01, 0.1], [-0.019, 0.1]),
        "CHRONOS": _contrast([0.01, 0.1], [-0.1, -0.001], [-0.019, 0.1]),
        "A16_RAW": _contrast([0.01, 0.1], [-0.1, 0.1], [-0.02, 0.1]),
    }

    statuses, label = audit.derive_part_a_statuses(contrasts, thresholds)

    assert statuses["DIFF"] == {
        "window_adv": True,
        "core": "SURVIVES",
        "evt_core_noninferior": True,
    }
    assert statuses["CHRONOS"]["core"] == "REVERSES"
    assert statuses["A16_RAW"]["core"] == "VANISHES"
    assert statuses["A16_RAW"]["evt_core_noninferior"] is False
    assert label == "NAB_ADVANTAGE_LABEL_WIDTH_DEPENDENT"


def test_part_a_survival_and_part_b_require_strict_lower_bounds() -> None:
    thresholds = {
        "window_adv": 0.0,
        "core_lower": 0.0,
        "core_upper": 0.0,
        "evt_noninferior": -0.02,
    }
    survivors = {
        arm: _contrast([0.001, 0.1], [0.001, 0.1], [-0.019, 0.1])
        for arm in audit.PART_A_PRIMARY
    }
    _, label = audit.derive_part_a_statuses(survivors, thresholds)
    assert label == "NAB_ADVANTAGE_SURVIVES_CORE"

    # Equality at either predeclared lower-bound threshold does not pass.
    assert audit.derive_part_b_label([-0.019, 0.2], [-0.019, 0.2], -0.02) == "MATCHES_INC_COVERAGE"
    assert audit.derive_part_b_label([-0.02, 0.2], [-0.019, 0.2], -0.02) == "NOT_MATCHED"
    assert audit.derive_part_b_label([-0.019, 0.2], [-0.02, 0.2], -0.02) == "NOT_MATCHED"


def test_committed_report_tables_reconcile_end_to_end() -> None:
    reader = audit.CommittedArtifactReader()
    contents = {
        path: reader.read_text(path)
        for path in (audit.EA_PROTOCOL, audit.EA_RESULT, audit.EA_ERRATUM, audit.EA_STATS)
    }
    report = audit.AuditReport()

    audit._validate_evalart_report_values(report, contents)

    findings = {finding.title: finding.status for finding in report.findings}
    assert findings["EVAL-ART-0 reported numeric table values"] == "PASS"
    assert findings["EVAL-ART-0 Erratum E1 numeric claims"] == "PASS"
    assert findings["EVAL-ART-0 predeclared status rules"] == "PASS"


def test_missing_committed_inputs_emit_failures_without_crashing() -> None:
    reader = MappingReader({})

    result = audit.verify(reader)
    rendered = result.render()

    assert result.exit_code == 1
    assert "**Overall: FAIL**" in rendered
    assert "Committed input unavailable" in rendered
    assert "Read-only scope guard" in rendered
    assert "0/" in rendered
    assert len(reader.read_paths) == len(audit.INPUT_PATHS)


def test_production_reader_uses_a_fixed_allowlist_and_committed_head_blobs() -> None:
    reader = audit.CommittedArtifactReader(repo_root=Path("/nonexistent"))

    assert reader.commit == "HEAD"
    assert audit.EVIDENCE_ALL in audit.INPUT_PATHS
    with pytest.raises(audit.ArtifactAccessError, match="refused non-allowlisted"):
        reader.read_text(f"{audit.ARTIFACT_ROOT}/evalart/run/logs/eval.log")
