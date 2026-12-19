import numpy as np
from tables import _validate_event_recall

from package_owner_v3 import (
    _score_artifact,
    _validate_package_roster,
    _write_archive,
    legal_reference_counts,
    make_starts,
    make_view_evidence,
    paired_sensitivity,
    sha_f32,
    source_record_is_safe,
    summarize_legal_reference_counts,
    verify_input_identity,
    verify_legal_reference_audit,
    verify_run_identity,
)


def test_empty_recall_is_valid_only_for_series_without_events():
    _validate_event_recall({
        "id": "no-events", "system": "B0", "events": "0",
        "event_hits": "0", "event_recall": "",
    })
    _validate_event_recall({
        "id": "with-events", "system": "B0", "events": "2",
        "event_hits": "1", "event_recall": "0.5",
    })
    try:
        _validate_event_recall({
            "id": "no-events", "system": "B0", "events": "0",
            "event_hits": "0", "event_recall": "0",
        })
    except ValueError as exc:
        assert "recall should be blank" in str(exc)
    else:
        raise AssertionError("no-event recall must remain blank")


def test_packager_accepts_only_documented_tables_only_recovery():
    original = {"source_sha256": {"runner.py": "runner", "tables.py": "old"}}
    recovered = {"source_sha256": {"runner.py": "runner", "tables.py": "new"}}
    recovery = {
        "kind": "tables_only", "scope": "tables.py",
        "original_sha256": "old", "recovered_sha256": "new",
        "scoring_rerun": False, "label_evaluation_rerun": False,
    }
    verify_run_identity(recovered, original, recovery)
    try:
        verify_run_identity(
            {"source_sha256": {"runner.py": "changed", "tables.py": "new"}},
            original, recovery,
        )
    except ValueError as exc:
        assert "only the tables.py fingerprint" in str(exc)
    else:
        raise AssertionError("recovery must refuse unrelated run-code changes")


def test_right_edge_geometry_keeps_zero_legal_queries_visible():
    starts = make_starts(1000, 480, 120, include_right=True)
    refs, legal, query_scored = make_view_evidence(
        starts, 480, lambda n: np.arange(n, dtype=np.int64)
    )

    assert starts.tolist() == [0, 120, 240, 360, 480, 520]
    assert refs.tolist() == [0, 1, 2, 3, 4, 5]
    assert legal.tolist() == [2, 0, 0, 0, 1, 1]
    assert query_scored.tolist() == [True, False, False, False, True, True]
    assert (legal > 0).tolist() == query_scored.tolist()


def test_sampled_reference_counts_match_distance_rule():
    n = 1501
    starts = np.arange(n, dtype=np.int64) * 120
    refs = np.unique(np.linspace(0, n - 1, 1500, dtype=np.int64))
    actual = legal_reference_counts(starts, 480, refs)
    expected = (np.abs(starts[refs][None, :] - starts[:, None]) >= 480).sum(axis=1)
    assert np.array_equal(actual, expected)


def test_legal_reference_audit_is_derived_from_each_series_geometry():
    rows = [
        ("zero", np.array([0, 1, 3])),
        ("under3", np.array([2, 3])),
        ("valid", np.array([3, 4])),
    ]
    expected = {
        "zero_legal_series": [
            {"id": "zero", "zero_legal_views": 1, "n_views": 3},
        ],
        "zero_legal_query_views": 1,
        "series_with_any_query_below_3_legal_references": ["under3", "zero"],
        "series_below_3_count": 2,
        "query_views_below_3_legal_references": 3,
    }
    assert summarize_legal_reference_counts(rows) == expected
    packaged = {
        **expected,
        "W480_S120_zero_legal_series": expected["zero_legal_series"],
        "zero_legal_series_count": 1,
    }
    verify_legal_reference_audit(packaged, rows)
    packaged["W480_S120_zero_legal_series"] = []
    try:
        verify_legal_reference_audit(packaged, rows)
    except ValueError as exc:
        assert "differs from packaged geometry" in str(exc)
    else:
        raise AssertionError("tampered zero-legal roster should be refused")


def test_point_hash_uses_canonical_little_endian_float32():
    little = np.array([0.25, -1.5], dtype="<f4")
    big = little.astype(">f4")
    assert sha_f32(little) == sha_f32(big)


def test_input_fingerprint_must_match_current_unlabeled_input():
    verify_input_identity("series", "a" * 64, "a" * 64)
    try:
        verify_input_identity("series", "a" * 64, "b" * 64)
    except ValueError as exc:
        assert "current unlabeled input SHA" in str(exc)
    else:
        raise AssertionError("changed input fingerprint should be refused")


def test_source_fingerprint_paths_cannot_escape_package_root():
    assert source_record_is_safe("runner.py", {"file": "source/runner.py"})
    assert not source_record_is_safe("../../outside", {"file": "source/../../outside"})


def test_excluding_zero_legal_series_is_secondary_paired_group_sensitivity():
    metrics = []
    hits = {
        "a": (0, 0, 1),
        "b": (0, 1, 0),
        "c": (1, 1, 1),
        "d": (0, 1, 0),
        "excluded": (0, 1, 1),
    }
    groups = {"a": "G1", "b": "G1", "c": "G2", "d": "G2", "excluded": "G3"}
    for sid, values in hits.items():
        for system, hit in zip(("B0", "S240_S120", "W480_S120"), values):
            metrics.append({
                "id": sid, "group": groups[sid], "system": system,
                "events": "1", "event_hits": str(hit),
            })

    estimates, group_ids, indices = paired_sensitivity(
        metrics, {"excluded"}, seed=17, draws=1000
    )

    assert group_ids == ["G1", "G2"]
    assert estimates["W480_S120"]["mean_pp"] == 25.0
    assert estimates["W480_S120"]["eventful_series"] == 4
    assert indices.shape == (1000, 2)
    assert int(indices.max()) < 2


def test_v3_sidecar_hash_does_not_create_a_self_referential_npz_hash(tmp_path):
    points = np.arange(6, dtype=np.float32)
    coverage = np.ones(6, dtype=np.bool_)
    geometry = {
        "starts": np.array([0, 2], dtype=np.int64),
        "reference_ids": np.array([0], dtype=np.int64),
        "legal_reference_counts": np.array([0, 1], dtype=np.int64),
        "query_scored": np.array([False, True]),
        "query_legal": np.array([False, True]),
    }
    metadata = {"id": "series", "system": "W480_S120", "T": 6}
    embedded_metadata = dict(metadata)

    npz, sidecar = _score_artifact(
        tmp_path, "key", "W480_S120",
        points, coverage, geometry, metadata,
    )

    import json

    written = json.loads(sidecar.read_text())
    assert written["npz_sha256"]
    with np.load(npz, allow_pickle=False) as archive:
        assert json.loads(str(archive["meta_json"].item())) == embedded_metadata


def test_archive_is_external_verified_and_never_overwritten(tmp_path):
    root = tmp_path / "package"
    root.mkdir()
    (root / "payload.txt").write_text("immutable\n")
    try:
        _write_archive(root, root / "inside.tar.gz")
    except ValueError as exc:
        assert "outside" in str(exc)
    else:
        raise AssertionError("archive inside package should be refused")

    archive = tmp_path / "package.tar.gz"
    _write_archive(root, archive)
    before = archive.read_bytes()
    try:
        _write_archive(root, archive)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing archive should not be overwritten")
    assert archive.read_bytes() == before


def test_package_allowlist_rejects_event_boundaries_and_unknown_label_files():
    accepted = {
        "package.json",
        "sensitivity_metrics.csv",
        "results/series_metrics.csv",
        "points/0123456789abcdef01234567/W480_S120.npz",
        "source/cost_trial.py",
        "source/encoder.py",
        "source/metadata.csv",
    }
    _validate_package_roster(accepted)
    for leaked in (
        "results/event_hits.csv", "points/labels.npz", "labels.csv",
        "sensitivity_bootstrap_indices_n999.u16le",
        "source/cost_metadata.csv",
    ):
        try:
            _validate_package_roster(accepted | {leaked})
        except ValueError as exc:
            assert "possible label leak" in str(exc)
        else:
            raise AssertionError(f"unexpected label file accepted: {leaked}")
    _validate_package_roster(
        accepted | {"sensitivity_bootstrap_indices_n2.u16le"},
        {"sensitivity_bootstrap_indices_n2.u16le"},
    )


if __name__ == "__main__":
    test_empty_recall_is_valid_only_for_series_without_events()
    test_packager_accepts_only_documented_tables_only_recovery()
    test_right_edge_geometry_keeps_zero_legal_queries_visible()
    test_sampled_reference_counts_match_distance_rule()
    test_legal_reference_audit_is_derived_from_each_series_geometry()
    test_point_hash_uses_canonical_little_endian_float32()
    test_input_fingerprint_must_match_current_unlabeled_input()
    test_source_fingerprint_paths_cannot_escape_package_root()
    test_excluding_zero_legal_series_is_secondary_paired_group_sensitivity()
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        test_v3_sidecar_hash_does_not_create_a_self_referential_npz_hash(Path(directory))
        test_archive_is_external_verified_and_never_overwritten(Path(directory))
    test_package_allowlist_rejects_event_boundaries_and_unknown_label_files()
    print("PACKAGE_OWNER_V3_SELF_TEST_PASS")
