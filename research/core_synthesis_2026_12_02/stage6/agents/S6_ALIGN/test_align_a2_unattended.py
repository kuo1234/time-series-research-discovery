from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_align_a2_unattended as runner  # noqa: E402


def test_resume_6_never_dispatches_training(monkeypatch, tmp_path):
    class State:
        value = {}

        def start_step(self, key, name):
            calls.append(key)

        def end_step(self, *args):
            pass

        def save(self, *args):
            pass

    calls = []
    for name in ("RUN_ROOT", "LOG_ROOT", "PROVENANCE_ROOT"):
        monkeypatch.setattr(runner, name, tmp_path)
    monkeypatch.setattr(runner, "STATE", None)
    monkeypatch.setattr(runner, "RunState", lambda **kwargs: State())
    for name in ("_step6_pref_scores", "_step7_analyze", "_step8_report"):
        monkeypatch.setattr(runner, name, dict)
    monkeypatch.setattr(runner, "_step5_train", lambda: calls.append("training"))
    runner._execute_pipeline(resume_from_step=6)
    assert calls == ["6", "7", "8"]


def test_source_sensitivity_weights_merged_sources_not_series(tmp_path):
    import pandas as pd

    manifest = tmp_path / "v2.csv"
    pd.DataFrame([
        dict(dataset="TSB-AD-U", series_id=f"{i}.csv", group_id=g, group_v1=f"v{i}",
             family="OPPORTUNITY" if i == 3 else "SMD")
        for i, g in enumerate(["a", "a", "b", "c"])
    ]).to_csv(manifest, index=False)
    rows = pd.DataFrame([
        dict(sequence=str(i), group=f"v{i}", arm=arm, fold=i+1, stratum="MULTI",
             seed="ensemble", vus_pr=value if arm == "C-align" else 0.0)
        for i, value in enumerate([0.2, 0.6, 1., 0.])
        for arm in ("C-align", "C-full", "C-misalign", "B")
    ])
    result = runner._source_sensitivity(rows, manifest, lambda x: sum(x.values()) / len(x))
    assert (result["sequences"], result["groups"]) == (3, 2)
    assert result["contrasts"]["C-align_minus_C-full"] == 0.7


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_pilot_gate_requires_both_receipts_and_rechecks_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "HOME", tmp_path)
    p2, p3 = [
        tmp_path / "core2612" / f"S7_P{i}_RUN_20261212" / "STATUS.json"
        for i in (2, 3)
    ]
    assert len(runner._stage7_pilot_busy([])) == 2
    _write_json(p2, {"status": "COMPLETE"})
    for status in ("QUEUED", "RUNNING", "FAILED", "UNKNOWN"):
        _write_json(p3, {"status": status})
        assert runner._stage7_pilot_busy([])[0]["source"] == "S7_P3"
    _write_json(p3, {"status": "COMPLETE"})
    assert not runner._stage7_pilot_busy([])
    p2.write_text("{")
    assert runner._stage7_pilot_busy([])[0]["source"] == "S7_P2"


def test_pilot_cpu_wait_then_gpu_takeover_and_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "HOME", tmp_path)
    monkeypatch.setattr(runner, "_cmdline", lambda pid: "python S7_P3/worker.py" if pid == 33 else "")
    p2 = tmp_path / "core2612/S7_P2_RUN_20261212/STATUS.json"
    p3 = tmp_path / "core2612/S7_P3_RUN_20261212/STATUS.json"
    _write_json(p2, {"status": "P2_RUNNING", "step": "WAIT_PHASE1", "pid": 22})
    _write_json(p3, {"status": "P3_WAITING_P2"})
    assert not runner._stage7_pilot_busy([])
    assert not runner._stage7_pilot_busy([99])
    assert runner._stage7_pilot_busy([22])[0]["source"] == "S7_P2"
    assert runner._stage7_pilot_busy([33])[0]["source"] == "S7_P3"
    _write_json(p2, {"status": "P2_RUNNING", "step": "FIT"})
    assert runner._stage7_pilot_busy([])[0]["source"] == "S7_P2"
    _write_json(p2, {"status": "P2_COMPLETE"})
    _write_json(p3, {"status": "P3_NESTED"})
    assert runner._stage7_pilot_busy([])[0]["source"] == "S7_P3"
    _write_json(p3, {"status": "P3_COMPLETE"})
    assert not runner._stage7_pilot_busy([])


def test_s7_gate_waits_when_only_old_failed_closeout_status_exists(tmp_path):
    _write_json(
        tmp_path / "s7_unattended_closeout.status.json",
        {
            "status": "FAILED",
            "failed_step": "encode_589_and_checkpoint_integrity",
        },
    )

    result = runner._stage7_reencode_completion(tmp_path)

    assert result["complete"] is False
    assert result["candidate_found"] is False
    assert "no dedicated" in result["reason"]
    assert "FAILED" in result["reason"]


def test_s7_gate_requires_successful_reencode_of_four_ids(tmp_path):
    status_path = tmp_path / "s7_reencode_4_ids.status.json"
    _write_json(
        status_path,
        {
            "status": "PASS",
            "completed_ids": ["id-a", "id-b", "id-c", "id-d"],
        },
    )

    result = runner._stage7_reencode_completion(tmp_path)

    assert result["complete"] is True
    assert result["status_file"] == str(status_path)


def test_s7_gatefix_receipt_uses_encode_step_ids_not_other_id_result_rows(
    tmp_path,
):
    status_path = tmp_path / "s7_source_repair_closeout_gatefix.status.json"
    target_ids = ["id-a", "id-b", "id-c", "id-d"]
    tree_sha = "a" * 64
    _write_json(
        status_path,
        {
            "schema": "s7-source-repair-closeout-v1",
            "status": "COMPLETE_RECEIPTS_ONLY",
            "main_chain_status": "COMPLETE",
            "ended_utc": "2026-12-12T07:09:48Z",
            "frozen_s7_p1_tree_sha256": tree_sha,
            "target_ids": target_ids,
            "steps": {
                "preflight_and_preserve_old_stores": {"status": "SUCCEEDED"},
                "reencode_four_ids_frozen_tree": {
                    "status": "SUCCEEDED",
                    "ended_utc": "2026-12-12T04:52:14Z",
                    "result": {
                        "status": "COMPLETE",
                        "ids": target_ids,
                        "tree_sha256": tree_sha,
                    },
                    "verified_stores": {
                        "status": "COMPLETE",
                        "ids": target_ids,
                        "tree_sha256": tree_sha,
                    },
                },
                "compare_old_new_point_scores": {
                    "status": "SUCCEEDED",
                    "result": {
                        "ids": [
                            {"id": sequence, "finite_mask_mismatches": 0}
                            for sequence in target_ids
                        ]
                    },
                },
            },
        },
    )

    result = runner._stage7_reencode_completion(tmp_path)

    assert result["complete"] is True
    assert result["status"] == "COMPLETE_RECEIPTS_ONLY"
    assert result["evidence"]["target_id_count"] == 4
    assert result["evidence"]["tree_sha256_matches"] is True


def test_s7_gatefix_fails_closed_if_any_closeout_step_or_tree_differs(tmp_path):
    status_path = tmp_path / "s7_source_repair_closeout_gatefix.status.json"
    target_ids = ["id-a", "id-b", "id-c", "id-d"]
    tree_sha = "a" * 64
    payload = {
        "schema": "s7-source-repair-closeout-v1",
        "status": "COMPLETE_RECEIPTS_ONLY",
        "main_chain_status": "COMPLETE",
        "ended_utc": "2026-12-12T07:09:48Z",
        "frozen_s7_p1_tree_sha256": tree_sha,
        "target_ids": target_ids,
        "steps": {
            "reencode_four_ids_frozen_tree": {
                "status": "SUCCEEDED",
                "ended_utc": "2026-12-12T04:52:14Z",
                "result": {
                    "status": "COMPLETE",
                    "ids": target_ids,
                    "tree_sha256": "b" * 64,
                },
                "verified_stores": {
                    "status": "COMPLETE",
                    "ids": target_ids,
                    "tree_sha256": tree_sha,
                },
            }
        },
    }
    _write_json(status_path, payload)

    result = runner._stage7_reencode_completion(tmp_path)

    assert result["complete"] is False
    assert result["reason"] == "S7 repair closeout/encode evidence is incomplete or inconsistent"


def test_other_stage7_cpu_phase1_process_does_not_override_shared_resource_guard(
    tmp_path, monkeypatch
):
    status_path = tmp_path / "s7_reencode_4_ids.status.json"
    _write_json(
        status_path,
        {"status": "PASS", "completed_ids": ["id-a", "id-b", "id-c", "id-d"]},
    )
    monkeypatch.setattr(runner, "STAGE7_OUT", tmp_path)
    monkeypatch.setattr(
        runner,
        "_process_rows",
        lambda: [
            (
                987654,
                "/usr/bin/python3 /home/kuo/core2612/S7/agents/S7_A4/"
                "run_s7_a4_eval.py --phase1-nested-selection",
            )
        ],
    )

    assert runner._stage7_busy() == []


def test_s7_gate_fails_closed_on_failed_reencode_status(tmp_path):
    _write_json(
        tmp_path / "s7_reencode_4_ids.status.json",
        {
            "status": "FAILED",
            "completed_ids": ["id-a", "id-b", "id-c", "id-d"],
        },
    )

    result = runner._stage7_reencode_completion(tmp_path)

    assert result["complete"] is False
    assert result["reason"] == "S7 repair status is not successful"


def test_s7_gate_accepts_an_observed_encode_process_exit_without_status_update(
    tmp_path, monkeypatch
):
    status_path = tmp_path / "s7_repair_4_ids.status.json"
    _write_json(
        status_path,
        {
            "status": "FAILED",
            "target_ids": ["id-a", "id-b", "id-c", "id-d"],
        },
    )

    class FakeState:
        value = {}

        def save(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(runner, "STATE", FakeState())
    monkeypatch.setattr(runner, "STAGE7_OUT", tmp_path)
    monkeypatch.setattr(
        runner,
        "_process_rows",
        lambda: [
            (
                987654,
                "/usr/bin/python3 /home/kuo/core2612/S7/out/"
                "S7_A3_G1_PILOT025_20261210/reencode_four_ids.py",
            )
        ],
    )
    assert runner._stage7_busy()

    monkeypatch.setattr(runner, "_process_rows", lambda: [])
    assert runner._stage7_busy() == []


def test_s7_gate_does_not_accept_encode_exit_after_new_failed_status(
    tmp_path, monkeypatch
):
    status_path = tmp_path / "s7_repair_4_ids.status.json"
    _write_json(
        status_path,
        {
            "status": "RUNNING",
            "target_ids": ["id-a", "id-b", "id-c", "id-d"],
        },
    )

    class FakeState:
        value = {}

        def save(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(runner, "STATE", FakeState())
    monkeypatch.setattr(runner, "STAGE7_OUT", tmp_path)
    monkeypatch.setattr(
        runner,
        "_process_rows",
        lambda: [
            (
                987654,
                "/usr/bin/python3 /home/kuo/core2612/S7/out/"
                "S7_A3_G1_PILOT025_20261210/reencode_four_ids.py",
            )
        ],
    )
    assert runner._stage7_busy()

    _write_json(
        status_path,
        {
            "status": "FAILED",
            "target_ids": ["id-a", "id-b", "id-c", "id-d"],
        },
    )
    os.utime(
        status_path,
        ns=(status_path.stat().st_atime_ns, status_path.stat().st_mtime_ns + 1_000_000_000),
    )
    monkeypatch.setattr(runner, "_process_rows", lambda: [])

    blockers = runner._stage7_busy()
    assert blockers
    assert blockers[-1]["source"] == "stage7_reencode_gate"


def test_stage8_allows_complete_only_with_service_closed_true(tmp_path):
    status_file = tmp_path / "g1prime_waiter_status.json"
    _write_json(
        status_file,
        {
            "status": "COMPLETE",
            "service_closed": True,
        },
    )

    result = runner._stage8_g1prime_completion(status_file)

    assert result["complete"] is True
    assert result["status"] == "COMPLETE"


def test_stage8_allows_failed_closed_only_with_service_closed_true(tmp_path):
    status_file = tmp_path / "g1prime_waiter_status.json"
    _write_json(
        status_file,
        {
            "status": "FAILED_CLOSED",
            "service_closed": True,
        },
    )

    result = runner._stage8_g1prime_completion(status_file)

    assert result["complete"] is True


def test_stage8_waits_for_disallowed_statuses_and_unverified_closure(tmp_path):
    status_file = tmp_path / "g1prime_waiter_status.json"
    for status in (
        "FAILED_CLOSURE_UNVERIFIED",
        "RUNNING",
        "waiting_for_s7",
        "FAILED_STOPPED",
        "COMPLETE",
        "FAILED_CLOSED",
        "UNKNOWN",
    ):
        _write_json(
            status_file,
            {"status": status, "service_closed": False},
        )
        result = runner._stage8_g1prime_completion(status_file)
        assert result["complete"] is False, status


def test_stage8_missing_or_malformed_designated_status_fails_closed(tmp_path):
    status_file = tmp_path / "g1prime_waiter_status.json"
    result = runner._stage8_g1prime_completion(status_file)
    assert result["complete"] is False
    assert result["status"] == "MISSING"

    status_file.write_text("{not json", encoding="utf-8")
    result = runner._stage8_g1prime_completion(status_file)
    assert result["complete"] is False
    assert result["status"] == "MALFORMED"


def test_stage8_gate_ignores_old_failed_stopped_status_file(tmp_path, monkeypatch):
    _write_json(
        tmp_path / "g1prime_a4_20261212" / "service_status.json",
        {"status": "FAILED_STOPPED", "service_closed": True},
    )
    designated = (
        tmp_path
        / "g1prime_a4_20261212_r2"
        / "g1prime_waiter_status.json"
    )
    _write_json(
        designated,
        {"status": "waiting_for_s7", "service_closed": False},
    )
    monkeypatch.setattr(runner, "STAGE8_G1PRIME_STATUS", designated)

    blockers = runner._stage8_g1prime_busy()

    assert blockers
    assert blockers[0]["status_file"] == str(designated)
    assert blockers[0]["status"] == "waiting_for_s7"


def test_stage8_gate_uses_only_configured_waiter_status(tmp_path, monkeypatch):
    designated = tmp_path / "g1prime_waiter_status.json"
    _write_json(designated, {"status": "FAILED_CLOSED", "service_closed": True})
    _write_json(
        tmp_path / "old" / "service_status.json",
        {"status": "FAILED_STOPPED", "service_closed": False},
    )
    monkeypatch.setattr(runner, "STAGE8_G1PRIME_STATUS", designated)

    assert runner._stage8_g1prime_busy() == []
