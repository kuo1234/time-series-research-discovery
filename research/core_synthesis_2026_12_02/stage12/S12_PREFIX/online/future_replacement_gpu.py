#!/usr/bin/env python3
"""GPU end-to-end future-replacement check (label-free; reads x only).

For each chosen E1 target and as-of time t, run the real runner path
(`score_target` + `reference_arms`) on x and on x' with x'[t+1:] replaced.
Every causal arm must keep bit-identical scores, reference counts, reasons and
alert decisions for windows emitted at or before t, and identical prefix
calibration. fff_OFFLINE is non-causal and serves as a negative control.
"""

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from approval import (
    FR_VERSION,
    NEGATIVE_CONTROL,
    EvidenceError,
    current_sources,
    validate_future_replacement,
    write_approval,
)
from online_contracts import group_capacities
from run_online import CONFIG, reference_arms, score_target
from run_preflight import array_sha, read_cohort

HERE = Path(__file__).resolve().parent


def pick_targets(rows):
    from logic import window_layout

    by_id = {row["id"]: row for row in rows}
    short = by_id["TSBADU::780_YAHOO_id_230_Synthetic_tr_500_1st_893"]
    rich = min(
        (row for row in rows
         if len(window_layout(int(row["T"]), int(row["train_end"]))[1]) >= 300),
        key=lambda row: (int(row["T"]), row["id"]),
    )
    return [short, rich]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out = args.out.resolve()  # the encoder loader may change the cwd
    import encode_s7_tokens as enc
    import period
    import visual

    config = json.loads(CONFIG.read_text())
    rows = read_cohort(config)
    capacities = group_capacities(rows)
    loader = SimpleNamespace(
        harness_dir=visual.HARNESS, upstream_src=visual.ROOT / "src",
        expected_commit="0be0fc5", weights=visual.ROOT / "model.pt",
    )
    _, _, _, model, preprocess, _, _, weight_sha, _ = enc.load_encoder(loader)
    scratch = args.out.parent / (args.out.stem + "_scratch")
    report = {
        "version": FR_VERSION,
        "source_sha256": current_sources(),
        "weights_sha256": weight_sha,
        "labels_read": False,
        "targets": [],
    }
    no_events = np.empty((0, 2), dtype=np.int64)

    def run(row, x, tag):
        work = scratch / tag
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        record, arrays = score_target(
            row, x, no_events, "no-labels", "E1", rows, capacities, period,
            model, preprocess, visual, work,
            references=lambda *a: reference_arms(
                *a, model=model, preprocess=preprocess, period=period
            ),
        )
        shutil.rmtree(work, ignore_errors=True)
        return record, arrays

    for row in pick_targets(rows):
        x = period.load(row["id"], field="x")
        cut, n = int(row["train_end"]), len(x)
        base, base_arrays = run(row, x, "base")
        emitted_all = base_arrays["test_emitted_at"]
        for as_of in sorted({int(emitted_all[len(emitted_all) // 3]),
                             int(emitted_all[2 * len(emitted_all) // 3])}):
            changed = np.array(x, copy=True)
            rng = np.random.default_rng(as_of)
            changed[as_of + 1:] = (
                changed[as_of + 1:][::-1] * 3 + rng.normal(0, 1, n - as_of - 1)
            ).astype(changed.dtype)
            other, other_arrays = run(row, changed, f"t{as_of}")
            emitted = emitted_all <= as_of
            arms = {}
            for key, arm in base["arms"].items():
                if arm.get("status") != "scored":
                    continue
                same_cal = arm["calibration"] == other["arms"][key].get("calibration")
                fields = {}
                for suffix in ("test", "test_refs", "test_reason", "test_alert_class"):
                    a = base_arrays[f"{key}_{suffix}"][emitted]
                    b = other_arrays[f"{key}_{suffix}"][emitted]
                    fields[suffix] = bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
                later = not np.array_equal(
                    base_arrays[f"{key}_test"][~emitted],
                    other_arrays[f"{key}_test"][~emitted], equal_nan=True,
                )
                arms[key] = {
                    "calibration_identical": same_cal,
                    "emitted_identical": fields,
                    "later_windows_changed": later,
                    "causal": arm.get("causal", True),
                }
            causal_ok = all(
                item["calibration_identical"] and all(item["emitted_identical"].values())
                for name, item in arms.items() if name != NEGATIVE_CONTROL
            )
            control = arms.get(NEGATIVE_CONTROL, {})
            report["targets"].append({
                "id": row["id"], "T": n, "train_end": cut, "as_of": as_of,
                "x_sha256": array_sha(x), "changed_x_sha256": array_sha(changed),
                "arm_status": {
                    key: {
                        "status": arm.get("status"),
                        "reason": arm.get("reason"),
                        "prefix_score_sha256": arm.get("prefix_score_sha256"),
                        "test_score_sha256": arm.get("test_score_sha256"),
                    }
                    for key, arm in base["arms"].items()
                },
                "emitted_windows": int(emitted.sum()),
                "later_windows": int((~emitted).sum()),
                "causal_arms_pass": causal_ok,
                "noncausal_control_changed_emitted": (
                    None if not control else not (
                        control["calibration_identical"]
                        and all(control["emitted_identical"].values())
                    )
                ),
                "arms": arms,
            })
    # pass is decided by the same strict validator the launcher and runner use.
    report["pass"] = all(item["causal_arms_pass"] for item in report["targets"])
    try:
        validate_future_replacement(
            report, weights_sha=weight_sha, sources=report["source_sha256"]
        )
    except EvidenceError as exc:
        report["pass"] = False
        report["failure"] = str(exc)
    write_approval(args.out, report)  # atomic write (temp + fsync + replace)
    shutil.rmtree(scratch, ignore_errors=True)
    print("FUTURE_REPLACEMENT_GPU", "PASS" if report["pass"] else "FAIL", flush=True)
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
