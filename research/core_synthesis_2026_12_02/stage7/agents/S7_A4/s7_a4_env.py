#!/usr/bin/env python3
"""Dependency and environment receipt — the 10th unlock binding (PREREG S7-A6 item 1).

``s4_metrics.py`` being hash-bound does not freeze what it imports.  The receipt
records, for the interpreter that will actually run the formal evaluation:

* Python / NumPy / SciPy / scikit-learn / Torch / pandas / TSB-AD versions;
* the source files that *define* the official VUS, metric and window-finder symbols;
* the transitive import list of ``s4_metrics`` after it has evaluated real fixture
  series (a fresh subprocess), with the SHA-256 of every non-standard-library
  module's ``__file__``;
* frozen expected metrics for deterministic synthetic fixtures, produced through the
  actual gated evaluation entry (``make_gated_official_metric``).

``verify_env_receipt`` repeats all of this at unlock time and refuses on any difference
(changed version, changed file, a module that disappeared or appeared, a changed metric).
No study metric is computed; fixtures are closed-form synthetic series.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import s7_a4_data as data  # noqa: E402
import s7_a4_eval as ev  # noqa: E402
import s7_a4_fixture as fixture  # noqa: E402
import s7_a4_lock as lk  # noqa: E402

SCHEMA = "s7-a6-env-receipt-v1"
PROBE = HERE / "s7_a4_env_probe.py"
FIXTURE_TOLERANCE = 1e-12
DEFAULT_REQUIRED_PACKAGES = ("numpy", "scipy", "scikit-learn", "TSB-AD")


class EnvReceiptError(RuntimeError):
    """The environment now differs from the frozen dependency/environment receipt."""


def run_probe(metrics_dir: Path, *, timeout: int = 900) -> dict:
    """Execute the probe in a clean interpreter (no PYTHON* env, no script-dir on path)."""
    with tempfile.TemporaryDirectory(prefix="s7a4-probe-") as scratch:
        completed = subprocess.run(
            [sys.executable, "-E", "-P", str(PROBE), "--metrics-dir", str(metrics_dir),
             "--fixture-dir", scratch],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
    if completed.returncode != 0:
        raise EnvReceiptError(
            f"environment probe failed (exit {completed.returncode}): "
            f"{completed.stderr.strip()[-2000:]}"
        )
    try:
        return json.loads(completed.stdout)
    except ValueError as exc:
        raise EnvReceiptError("environment probe printed invalid JSON") from exc


def run_fixture_through_gate(loaded: data.LoadedMetrics) -> dict:
    """Evaluate the synthetic fixtures through the real gated evaluator, in this process."""
    with tempfile.TemporaryDirectory(prefix="s7a4-fixture-") as scratch:
        items = fixture.write_fixture(Path(scratch))
        lock = lk.EvaluationLock(lk.Ledger(None))
        records = {sid: dict(fixture.ROW) for sid in items}
        digests = {sid: lk.score_sha256(item["score"]) for sid, item in items.items()}
        gate = ev.make_gated_official_metric(
            lock, records, expected_b0_sha256=digests, s4_metrics=loaded.module,
            record_loader=lambda sid: loaded.module.load_record(Path(scratch), sid),
        )
        out = {}
        for sid in sorted(items):
            result = gate(sid, items[sid]["score"], arm="B0", scope="b0_parity")
            out[sid] = {
                "metric_status": str(result.get("metric_status")),
                "VUS-PR": _num(result.get("VUS-PR")),
                "AUC-PR": _num(result.get("AUC-PR")),
            }
    return out


def _num(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def build_env_receipt(
    loaded: data.LoadedMetrics, *,
    required_packages: Sequence[str] = DEFAULT_REQUIRED_PACKAGES,
    created_unix: float | None = None,
) -> dict:
    probe = run_probe(loaded.path.parent)
    problems = []
    for name in required_packages:
        if probe["packages"].get(name) in (None, "not-installed"):
            problems.append(f"required package {name} is not installed")
    for key, entry in probe["official_symbols"].items():
        if "error" in entry:
            problems.append(f"official symbol {key} not resolvable: {entry['error']}")
    if problems:
        raise EnvReceiptError("cannot freeze the environment receipt: " + "; ".join(problems))
    if probe["modules"]["s4_metrics (executed from hashed bytes)"]["sha256"] != loaded.sha256:
        raise EnvReceiptError("probe executed a different s4_metrics than the loaded one")
    return {
        "schema": SCHEMA,
        "created_unix": time.time() if created_unix is None else created_unix,
        "s4_metrics_module_sha256": loaded.sha256,
        "python": probe["python"],
        "packages": probe["packages"],
        "official_symbols": probe["official_symbols"],
        "transitive_modules": probe["modules"],
        "n_transitive_modules": len(probe["modules"]),
        "fixture": {
            "ids": list(fixture.FIXTURE_IDS), "length": fixture.LENGTH,
            "tolerance": FIXTURE_TOLERANCE,
            "expected": run_fixture_through_gate(loaded),
            "through": "s7_a4_eval.make_gated_official_metric (B0 parity scope)",
        },
        "note": "no study metric; closed-form synthetic fixtures only",
    }


def _diff_maps(label: str, frozen: Mapping, now: Mapping, key: str | None = None) -> list[str]:
    out = []
    for name in sorted(set(frozen) | set(now)):
        if name not in now:
            out.append(f"{label} {name} is missing now (was in the receipt)")
        elif name not in frozen:
            out.append(f"{label} {name} is new (not in the receipt)")
        else:
            a, b = (frozen[name], now[name]) if key is None else (frozen[name][key], now[name][key])
            if a != b:
                out.append(f"{label} {name} changed: receipt {a!r} != now {b!r}")
    return out


def compare_probe_to_receipt(receipt: Mapping, probe: Mapping) -> list[str]:
    problems = []
    for field in ("version", "implementation", "machine", "system"):
        if receipt["python"].get(field) != probe["python"].get(field):
            problems.append(
                f"python {field}: receipt {receipt['python'].get(field)!r} != "
                f"now {probe['python'].get(field)!r}"
            )
    problems += _diff_maps("package", receipt["packages"], probe["packages"])
    problems += _diff_maps("official symbol", receipt["official_symbols"],
                           probe["official_symbols"], key="sha256")
    problems += _diff_maps("transitive module", receipt["transitive_modules"],
                           probe["modules"], key="sha256")
    return problems


def compare_fixture_to_receipt(receipt: Mapping, now: Mapping) -> list[str]:
    frozen = receipt["fixture"]["expected"]
    tol = float(receipt["fixture"].get("tolerance", FIXTURE_TOLERANCE))
    problems = []
    if set(frozen) != set(now):
        return [f"fixture IDs differ: {sorted(set(frozen) ^ set(now))}"]
    for sid in sorted(frozen):
        if frozen[sid]["metric_status"] != now[sid]["metric_status"]:
            problems.append(
                f"fixture {sid}: status {frozen[sid]['metric_status']!r} != {now[sid]['metric_status']!r}")
        for metric in ("VUS-PR", "AUC-PR"):
            a, b = frozen[sid][metric], now[sid][metric]
            if (a is None) != (b is None) or (a is not None and abs(a - b) > tol):
                problems.append(f"fixture {sid}: {metric} {a!r} != {b!r}")
    return problems


def verify_env_receipt(receipt: Mapping, loaded: data.LoadedMetrics, *,
                       probe: Mapping | None = None) -> dict:
    """Refuse (``EnvReceiptError``) unless the environment matches the receipt exactly."""
    if receipt.get("schema") != SCHEMA:
        raise EnvReceiptError("environment receipt has the wrong schema")
    if receipt.get("s4_metrics_module_sha256") != loaded.sha256:
        raise EnvReceiptError("environment receipt was made for a different s4_metrics.py")
    probe = run_probe(loaded.path.parent) if probe is None else probe
    problems = compare_probe_to_receipt(receipt, probe)
    problems += compare_fixture_to_receipt(receipt, run_fixture_through_gate(loaded))
    if problems:
        raise EnvReceiptError(
            f"{len(problems)} dependency/environment mismatch(es): " + " | ".join(problems[:12])
        )
    return {"n_transitive_modules": receipt["n_transitive_modules"],
            "packages": dict(receipt["packages"])}
