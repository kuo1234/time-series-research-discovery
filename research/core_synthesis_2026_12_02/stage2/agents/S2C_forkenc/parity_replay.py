#!/usr/bin/env python3
"""Zero-encode DEV raw/global-render/tile/I1-render parity replay.

Run on kuo in the approved venv with the original i96_r1/code_v5 sources.
All outputs are written under ~/core2612/S2_S2C_forkenc/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np


HOME = Path.home()
I96 = HOME / "i96_r1" / "code_v5"
P1 = HOME / "i96_r1" / "p1" / "run"
I1 = HOME / "i102" / "out" / "i1"
sys.path.insert(0, str(I96))
sys.path.insert(0, str(I96 / "vendor_i94"))

import i96_core as core  # noqa: E402
import i94_fixture as fx  # noqa: E402
from stageA_run import STRONG  # noqa: E402


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_sha(series: np.ndarray) -> str:
    # Match H1_replay.py:raw_sha exactly (explicit little-endian float64).
    return hashlib.sha256(np.ascontiguousarray(series, dtype="<f8").view(np.uint8)).hexdigest()


def partner(cond: str) -> str:
    parts = cond.split("|")
    return "N0" if parts[0] == "S" else f"W|{parts[1]}"


def load_expected(path: Path) -> dict[str, str]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = {row["key"]: row["raw_sha256"] for row in rows}
    assert len(out) == len(rows) == 144, (len(out), len(rows))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected-raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    expected_raw = load_expected(args.expected_raw)
    plan = json.loads((P1 / "plan.json").read_text())
    manifest = json.loads((P1 / "cache_manifest.json").read_text())
    entries = {f"{e['base']}|{e['cond']}": e for e in manifest["entries"]}
    plan_cases = {f"{c['base']}|{c['cond']}": c for c in plan["cases"]}
    assert len(entries) == len(plan_cases) == 144
    assert entries.keys() == plan_cases.keys()

    i1_rows = [json.loads(line) for line in (I1 / "ledger.jsonl").read_text().splitlines()]
    i1_entries = {r["key"]: r for r in i1_rows if r.get("key") != "smoke"}
    assert len(i1_entries) == 108

    bases = {b.name: b for b in fx.bases("DEV", n_per_gen=2)}
    conditions = {
        name: fx.conditions(base, fx.WEAK_CORE, STRONG, fx.POS_CORE)
        for name, base in bases.items()
    }
    assert len(bases) == 6
    assert all(len(cases) >= 24 for cases in conditions.values())

    rows: list[dict] = []
    for key, entry in sorted(entries.items()):
        base, cond = key.split("|", 1)
        item = conditions[base][cond]
        series = np.asarray(item["x"], dtype=np.float64)
        actual_raw = raw_sha(series)
        expected_h1 = expected_raw[key]
        plan_raw = plan_cases[key]["raw_sha256"]

        images = np.stack(core.pl.render_series(series, core.pl.Own()))
        tiles = np.stack([tile for image in images for tile in core.tiles_of(image)])
        global_sha = array_sha(images)
        tile_sha = array_sha(tiles)

        rows.append(
            dict(
                key=key,
                raw_sha256=actual_raw,
                h1_raw_sha256=expected_h1,
                plan_raw_sha256=plan_raw,
                raw_match_h1=actual_raw == expected_h1,
                raw_match_plan=actual_raw == plan_raw,
                global_render_sha256=global_sha,
                global_render_expected=entry["global_render_sha256"],
                global_render_match=global_sha == entry["global_render_sha256"],
                tile_render_sha256=tile_sha,
                tile_render_expected=entry["tile_render_sha256"],
                tile_render_match=tile_sha == entry["tile_render_sha256"],
            )
        )

    for key, ledger in sorted(i1_entries.items()):
        base, cond = key.split("|", 1)
        c_raw = np.asarray(conditions[base][cond]["x"], dtype=np.float64)
        p_raw = np.asarray(conditions[base][partner(cond)]["x"], dtype=np.float64)
        own = core.pl.Own()
        fit = own.fit(c_raw)
        z_tilde = own.apply(p_raw, fit)
        # Use the P1/I1 rendering contract explicitly: one Own.apply(c-) canvas,
        # then pl.draw at the same 21 absolute starts.
        images = np.stack(
            [core.pl.draw(z_tilde[s : s + core.WIN], s) for s in core.STARTS60]
        )
        actual = array_sha(images)
        rows.append(
            dict(
                key=f"I1|{key}",
                i1_render_sha256=actual,
                i1_render_expected=ledger["render_sha256"],
                i1_render_match=actual == ledger["render_sha256"],
            )
        )

    csv_path = args.out / "raw_render_parity_by_case.csv"
    with csv_path.open("w", newline="") as f:
        fields = sorted({k for row in rows for k in row})
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    p1_rows = [r for r in rows if not r["key"].startswith("I1|")]
    i1_parity = [r for r in rows if r["key"].startswith("I1|")]
    summary = {
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "numpy": np.__version__,
        "s2c_source_sha256": {
            name: file_sha(Path(__file__).with_name(name))
            for name in (
                "parity_replay.py",
                "gpu_pilot.py",
                "s2_fork_encoder.py",
                "ledger_protocol.py",
            )
        },
        "i96_code": str(I96),
        "i96_core_sha256": hashlib.sha256((I96 / "i96_core.py").read_bytes()).hexdigest(),
        "pipeline_sha256": hashlib.sha256(
            (I96 / "vendor_i94" / "i94_pipeline.py").read_bytes()
        ).hexdigest(),
        "fixture_sha256": hashlib.sha256(
            (I96 / "vendor_i94" / "i94_fixture.py").read_bytes()
        ).hexdigest(),
        "artifact_sha256": {
            "expected_raw_inputs.csv": file_sha(args.expected_raw),
            "p1_plan.json": file_sha(P1 / "plan.json"),
            "p1_cache_manifest.json": file_sha(P1 / "cache_manifest.json"),
            "i1_ledger.jsonl": file_sha(I1 / "ledger.jsonl"),
            "raw_render_parity_by_case.csv": file_sha(csv_path),
        },
        "n_dev_conditions": len(p1_rows),
        "raw_h1_exact": sum(r["raw_match_h1"] for r in p1_rows),
        "raw_plan_exact": sum(r["raw_match_plan"] for r in p1_rows),
        "global_render_exact": sum(r["global_render_match"] for r in p1_rows),
        "tile_render_exact": sum(r["tile_render_match"] for r in p1_rows),
        "n_i1_ctilde": len(i1_parity),
        "i1_render_exact": sum(r["i1_render_match"] for r in i1_parity),
        "all_pass": bool(
            all(
                r["raw_match_h1"]
                and r["raw_match_plan"]
                and r["global_render_match"]
                and r["tile_render_match"]
                for r in p1_rows
            )
            and all(r["i1_render_match"] for r in i1_parity)
        ),
    }
    (args.out / "raw_render_parity_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["all_pass"]:
        raise SystemExit("raw/render parity failed; stop all encode work")


if __name__ == "__main__":
    main()
