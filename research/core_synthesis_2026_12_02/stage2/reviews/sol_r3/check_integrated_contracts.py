"""Read-only CPU audit. Temporary artifacts live alongside this review."""
import csv
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1]
C = STAGE / "agents/S2C_forkenc"
B = STAGE / "agents/S2B_routing/pilot_d"
ART = C / "manifests"
sys.path[:0] = [str(C), str(C / "pilot_v1p"), str(B), str(STAGE / "ledger")]
import analyze_block_m as m
import canonical_ledger as ledger
import decide_block_d as dec
import freeze_sham_manifest as freeze
import runner
import score_block_d as d


def check_canonical():
    with TemporaryDirectory(dir=HERE) as path:
        root = Path(path)
        gate = Barrier(2, timeout=10)
        policy = deepcopy(ledger.POLICY)
        policy["forward_caps"].update(all_stage2=10, exploration=10, confirm=0)
        policy["forward_caps"]["pilot_phase"]["M"] = 10
        def invoke(op):
            return lambda req: {"ok": True, **(
                ledger.CanonicalLedgerStore(root / "one-canonical", policy).reserve(
                    **{k: v for k, v in req.items() if k != "op"})
            )}
        clients = [ledger.CanonicalLedgerClient(root / i / "mirror.jsonl", rpc=invoke(i))
                   for i in ("local-worktree", "gpu-host")]
        def try_reserve(i):
            gate.wait()
            try:
                clients[i].reserve(
                    agent=f"CPU-stub-{i}", scope="exploration", phase="M",
                    n_forward=6, n_new_input_images=0, purpose="test",
                    code_sha256="stub", inputs_sha256="stub", gpu_job_id=f"mock-{i}",
                    gpu_device_hours_reserved=.1, batch_id=f"batch-{i}"
                )
            except ledger.EncodeCapError:
                return "rejected"
            return "reserved"
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(try_reserve, (0, 1)))
        assert sorted(results) == ["rejected", "reserved"]
        small = ledger.CanonicalLedgerStore(root / "one-canonical", policy).snapshot()["summary"]
        assert small["phase_forwards"]["M"] == 6 and len(small["unfinished_jobs"]) == 1
        real = ledger.CanonicalLedgerStore(root / "real-policy")
        for i in range(2):
            real.reserve(agent="stub", scope="exploration", phase="D_sham",
                         n_forward=676, n_new_input_images=0, purpose="repeat same sham",
                         code_sha256="stub", inputs_sha256="stub", gpu_job_id=f"mock-{i}",
                         gpu_device_hours_reserved=.1, batch_id=f"duplicate-sham-{i}",
                         metadata={"arm": "D_SHAM_KB"})
        assert real.snapshot()["summary"]["phase_forwards"]["D_sham"] == 1352
    print("R2-style mirror race: only one 6/10 reservation; two same-arm sham reservations still allowed: 1352 > 700")


def check_m():
    base, cond = "AR2_202612010001", "S|SHIFT128_a3|SAME"
    with TemporaryDirectory(dir=HERE) as path:
        path = Path(path)
        for loader, key, shape in (
            (m.load_final_pack, f"{base}|{cond}|c", (21, 225, 2)),
            (m.load_arm_pack, f"{base}|{cond}|0|c", (225, 2)),
        ):
            archive = path / "test.npz"
            np.savez(archive, **{key: np.ones(shape, dtype=np.float32)})
            try:
                loader(archive)
            except m.AnalysisError as error:
                print("Real M NPZ key rejected:", error)
            else:
                raise AssertionError("expected current parser to reject real condition names")
        rows = m.load_jsonl(ART / "m_view_manifest.jsonl")
        interp = m.load_jsonl(ART / "m_interp_view_manifest.jsonl")
        assert all(r["c_interp_raw_sha256"] == r["ctilde_interp_raw_sha256"]
                   and r["c_interp_image_sha256"] == r["ctilde_interp_image_sha256"]
                   for r in interp)
        assert sum(r["raster_nonempty"] for r in interp) == 183
        print("M INTERP: 183 selected views, all 756 pair image hashes equal;",
              "added pixels-stable patch IDs against prereg O:",
              sum(len(r["O_interp_added_vs_original"]) for r in interp))
        pairs = {(r["base"], r["condition"]) for r in rows}
        c = np.broadcast_to(np.array([1., 0.], np.float32), (21, 225, 2)).copy()
        ct = np.broadcast_to(np.array([0., 1.], np.float32), (21, 225, 2)).copy()
        originals = {(b, n, side): t for b, n in pairs
                     for side, t in (("c", c), ("ctilde", ct))}
        originals.update({(b, "N0", "c"): c for b, _ in pairs})
        class SyntheticScorer:
            @staticmethod
            def score_lmp_windows(query, _reference):
                return query[..., 0].mean(axis=1)[:, None] + np.linspace(0, 1, 240)[None, :]
            score_p_windows = score_lmp_windows
            stitch_windows = staticmethod(m.TokenScorer.stitch_windows)
        assert np.array_equal(m._arm_tokens(originals, {}, base, cond, "c", "KB_ALL"), c)
        with patch.object(m, "load_final_pack", return_value=originals), \
             patch.object(m, "load_arm_pack", return_value={}):
            try:
                m.analyze(manifest_dir=ART, final_pack_path=path / "unused",
                          arm_pack_dir=path, scorer=SyntheticScorer(), out_dir=path / "results")
            except ValueError as error:
                assert "not enough values to unpack" in str(error)
                print("M analyze() with parser bypass and no-op arrays reaches DISP and crashes:", error)
            else:
                raise AssertionError("expected integrated DISP unpack failure")
    s = m.base_bootstrap([.8, np.nan, np.nan, np.nan, np.nan, np.nan])
    assert s["n_base"] == 1 and s["ci95_low"] == .8
    print("One evaluable R base yields CI=[.8,.8] and can pass current score gate")


def check_d():
    diffs = {
        "D_VIEWEX": np.zeros(6),
        "D_KB": .1 * np.array([1.11, 1.35, 1.77, .96, .05, -.68]),
        "D_INTERP": .1 * np.array([1., -.46, -.06, 1.1, 1.69, .44]),
    }
    example = pd.DataFrame([{"base": f"base-{i}", "group": "WS", "metric": "weak_local_ap",
                             "method": name, "value": .5 + delta[i]}
                            for name, delta in diffs.items() for i in range(6)])
    holm, _ = dec._primary_holm(example)
    assert [r["holm_pass"] for r in holm] == [False, True]
    print("Holm false pass:", [(r["arm"], r["bootstrap_two_sided_p"], r["ci_lo"], r["holm_pass"]) for r in holm])
    with TemporaryDirectory(dir=HERE) as path:
        path = Path(path)
        metrics = path / "condition_metrics.csv"
        example.to_csv(metrics, index=False)
        (path / "run_manifest.json").write_text(json.dumps({
            "output_sha256": {metrics.name: dec.sha_file(metrics)},
            "no_encode": True, "no_training": True,
            "sham_manifest_sha256": dec.sha_file(B / "sham_manifest.json"),
        }))
        with patch.object(sys, "argv", ["decide_block_d.py", "--run-dir", str(path)]):
            try:
                dec.main()
            except NameError as error:
                assert "SHAM_METHODS" in str(error)
                print("Decision CLI crashes:", error)
            else:
                raise AssertionError("expected decision CLI to fail")

    main, sham, masks = d._read_frozen_manifests()
    cases = {(b, c): i for i, (b, c) in enumerate(zip(main["bases"], main["conditions"]))}
    folds = {b: i for i, b in enumerate(main["folds"])}
    items, _, _, _ = d.h.build_data()
    tau = d.h.normal_calibrations(items)
    bad_gate = 0
    for row in main["main_repair_rows"]:
        f, b, c = row["fold"], row["base"], row["condition"]
        mask = masks[folds[f], cases[b, c]]
        item = items[b, c]
        routed = item["lmp"].copy()
        reach = ~mask & d.h.context_reachable(mask)
        routed[reach] = d.rz_aligned_to(item["lmp"], item["num"])[reach]
        expected = d.strict_score(routed, item["lmp"], item["num"], mask)
        bad_gate += not np.array_equal(expected, d.candidate_score(item, mask, "D_GATE"))
    print("D_GATE differs from prereg aligned-NUM control on", bad_gate, "of 144 cases")
    match = {(r["fold"], r["base"], r["condition"]): r for r in main["main_repair_rows"]}
    with (ART / "d_fold_views.csv").open() as handle:
        actual = {(r["held_base"], r["base"], r["condition"], int(r["view"])):
                  tuple(json.loads(r[field]) for field in ("raster_changed_pixel_columns", "raster_patch_columns",
                                                             "D_KB_key_token_ids_row_major_ex_cls"))
                  for r in csv.DictReader(handle) if r["used_for_outer_score_or_tau"] == "True"}
    expected = {(*k, v["view"]): tuple(v[field] for field in ("pixel_columns", "patch_columns", "key_tokens"))
                for k, row in match.items() for v in row["view_key_manifest"]}
    assert len(actual) == 676 and actual == expected
    pairable = [r for r in sham["rows"] if r["pairable"]]
    for row in pairable:
        f, b, c = row["fold"], row["base"], row["condition"]
        k = (f, b, c)
        shifted = freeze.translate(masks[folds[f], cases[b, c]], row["chosen_shift"])
        assert d.sha_mask(shifted) == row["chosen_mask_sha256"]
        assert not (shifted & (items[b, c]["lmp"] > tau[f]["lmp_hi"])).any()
        assert len(row["sham_raster_nonempty_view_ids"]) == len(match[k]["raster_nonempty_view_ids"])
    print("D manifests: 676 rows incl pixel/patch/key exact; all 114 chosen shifts gate-disjoint and equal view counts")
    with TemporaryDirectory(dir=HERE) as cache:
        with patch.dict(os.environ, {"MPLCONFIGDIR": cache}):
            for row in pairable[:3]:
                f, b, c = row["fold"], row["base"], row["condition"]
                source = items[b, c]
                original_mask = masks[folds[f], cases[b, c]]
                shifted = freeze.translate(original_mask, row["chosen_shift"])
                own = freeze.core.pl.Own()
                fit = own.fit(source["raw"])
                originals = dict(enumerate(freeze.core.pl.render_series(source["raw"], own)))
                footprint = freeze.changed_views(source, own, fit, shifted, originals)
                assert sorted(footprint) == row["sham_raster_nonempty_view_ids"]
                assert [{"view": i, **footprint[i]} for i in sorted(footprint)] == row["view_key_manifest"]
    print("Re-rendered 3 frozen sham placements, view/footprint columns exact")


def check_gate():
    draft = STAGE / "PREREG_V1P_DRAFT.md"
    observed = hashlib.sha256(draft.read_bytes()).hexdigest()
    pinned = json.loads((ART / "pilot_forward_counts.json").read_text())["draft_prereg_sha256"]
    print("Draft and pinned manifest SHA:", observed, pinned)
    import gate
    reconciliation = {
        "match": True, "canonical_summary": {"total_forwards": 236,
        "exploration_forwards": 236, "confirmation_forwards": 0, "unfinished_jobs": []},
    }
    with patch.object(gate, "file_sha", side_effect=lambda f: pinned if f == draft else runner.file_sha(f)):
        try:
            gate.verify_bundle(ART, draft, C / "build_pilot_manifests.py",
                               B / "d_manifest.json", B / "sham_manifest.json", reconciliation)
        except gate.GateError as exc:
            assert "history is not exactly 182" in str(exc)
            print("After simulating corrected prereg SHA, gate rejects 236 forwards (182+successful 54 smoke):", exc)
        else:
            raise AssertionError("expected current initial-only ledger check to reject continuation")
    with TemporaryDirectory(dir=HERE) as path:
        root = Path(path)
        dummy = root / "successful_encode_manifest.json"
        dummy.write_text(json.dumps({"arm": "D_KB", "only": "bytes; no metrics or decision"}))
        digest = runner.file_sha(dummy)
        trigger = {
            "approved_by": "Sol R3", "arm": "D_SHAM_KB", "main_arm": "D_KB",
            "decision": "increment_confirmed", "prereg_sha256": "a" * 64,
            "d_main_result_sha256": digest, "d_main_result_path": str(dummy),
        }
        trigger["approval_sha256"] = runner.canonical_sha(trigger)
        p = root / "trigger.json"
        p.write_text(json.dumps(trigger))
        events = [{"event": "reservation", "phase": "D_main", "arm": "D_KB", "batch_id": "mock"},
                  {"event": "result", "status": "ok", "result_sha256": digest, "batch_id": "mock"}]
        assert runner.verify_sham_trigger(p, "D_SHAM_KB", "a" * 64, root, events) == trigger
        print("Current sham gate accepts self-hashed positive trigger with encode result only, no D decision")


if __name__ == "__main__":
    check_canonical()
    check_m()
    check_d()
    check_gate()
