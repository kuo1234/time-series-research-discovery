"""Fail-closed verification of the post-freeze V1' execution bundle."""
from __future__ import annotations

import hashlib
import csv
import json
import re
from pathlib import Path

import numpy as np


class GateError(RuntimeError):
    """A required pilot preflight invariant failed."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise GateError(message)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def preregistration_is_draft(text: str) -> bool:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return bool(
        (
            first_line.startswith("#")
            and re.search(r"DRAFT(?:$|[\s:–—-])", first_line, re.I)
        )
        or re.search(
            r"(?im)^\s*(?:status|freeze_status)\s*:\s*DRAFT(?:$|\s|#)", text
        )
    )


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError(f"cannot read JSON artifact {path}: {exc}") from exc
    require(isinstance(value, dict), f"artifact is not a JSON object: {path}")
    return value


def repository_root(path: Path) -> Path:
    for candidate in (path.resolve(), *path.resolve().parents):
        if (candidate / ".git").exists():
            return candidate
    raise GateError(f"cannot locate repository root above {path}")


def bound_path(root: Path, files: dict, suffix: str) -> Path:
    matches = [relative for relative in files if relative.endswith(suffix)]
    require(len(matches) == 1, f"freeze bundle must bind exactly one {suffix}")
    path = (root / matches[0]).resolve()
    require(path.is_relative_to(root), f"bound path escapes repository: {matches[0]}")
    return path


def verify_bundle(bundle_path: Path, ledger_reconcile: dict,
                  ledger_events: list[dict] | None = None) -> dict:
    require(bundle_path.is_file(), f"freeze bundle is missing: {bundle_path}")
    sidecar = bundle_path.with_suffix(".sha256")
    require(sidecar.is_file(), f"freeze bundle SHA sidecar is missing: {sidecar}")
    sidecar_parts = sidecar.read_text().strip().split()
    require(sidecar_parts, "freeze bundle SHA sidecar is empty")
    expected_bundle_sha = sidecar_parts[0]
    require(
        re.fullmatch(r"[0-9a-f]{64}", expected_bundle_sha) is not None
        and expected_bundle_sha == file_sha(bundle_path),
        "freeze bundle SHA sidecar mismatch",
    )
    bundle = read_json(bundle_path)
    require(bundle.get("format_version") == 1, "unsupported freeze bundle version")
    require(
        bundle.get("bundle_id") == "stage2-v1p-v4"
        and bundle.get("status") == "freeze_candidate",
        "bundle is not a V1P v4 freeze candidate",
    )
    content_sha = bundle.get("content_sha256")
    unsigned = {key: value for key, value in bundle.items() if key != "content_sha256"}
    require(content_sha == canonical_sha(unsigned), "freeze bundle content SHA mismatch")
    root = repository_root(bundle_path)
    files = bundle.get("files")
    require(isinstance(files, dict) and files, "freeze bundle has no file SHA map")
    for relative, expected in files.items():
        require(
            isinstance(relative, str)
            and isinstance(expected, str)
            and re.fullmatch(r"[0-9a-f]{64}", expected) is not None,
            "freeze bundle contains an invalid path or SHA-256 entry",
        )
        path = (root / relative).resolve()
        require(path.is_relative_to(root), f"bundle path escapes repository: {relative}")
        require(path.is_file(), f"bundle input is missing: {relative}")
        require(file_sha(path) == expected, f"freeze bundle SHA mismatch: {relative}")

    prereg = bundle.get("preregistration", {})
    prereg_path = root / str(prereg.get("path", ""))
    sidecar_path = root / str(prereg.get("sidecar_path", ""))
    require(prereg_path.name == "PREREG_V1P.md", "bundle does not name frozen prereg")
    require(prereg_path.is_file() and sidecar_path.is_file(), "frozen prereg files missing")
    require(
        prereg_path.resolve().is_relative_to(root)
        and sidecar_path.resolve().is_relative_to(root),
        "frozen preregistration path escapes repository",
    )
    require(
        not preregistration_is_draft(prereg_path.read_text()),
        "frozen prereg still says DRAFT",
    )
    prereg_sidecar_value = sidecar_path.read_text().strip().split()
    require(
        file_sha(prereg_path) == prereg.get("sha256")
        and bool(prereg_sidecar_value)
        and prereg_sidecar_value[0] == prereg.get("sha256"),
        "frozen preregistration SHA mismatch",
    )
    require(
        file_sha(sidecar_path) == prereg.get("sidecar_sha256"),
        "frozen preregistration sidecar changed",
    )
    require(
        files.get(prereg.get("path")) == prereg.get("sha256")
        and files.get(prereg.get("sidecar_path")) == prereg.get("sidecar_sha256"),
        "frozen preregistration and sidecar are not directly bound in file map",
    )

    artifacts = root / "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests"
    manifest_files = {
        name: bound_path(root, files, f"/agents/S2C_forkenc/manifests/{name}")
        for name in (
            "m_manifest.json",
            "m_forward_counts.json",
            "m_view_manifest.jsonl",
            "m_smoke_manifest.json",
            "d_manifest.json",
            "d_sham_summary.json",
            "d_sham_placements.jsonl",
            "d_sham_masks.npz",
            "d_sham_views.csv",
            "pilot_forward_counts.json",
        )
    }
    m = read_json(manifest_files["m_manifest.json"])
    m_counts = read_json(manifest_files["m_forward_counts.json"])
    d = read_json(manifest_files["d_manifest.json"])
    d_sham = read_json(manifest_files["d_sham_summary.json"])
    combined = read_json(manifest_files["pilot_forward_counts.json"])
    smoke = read_json(bound_path(root, files, "/agents/S2C_forkenc/manifests/m_smoke_manifest.json"))
    require(m.get("n_conditions") == 36 and m.get("views_per_condition") == 21,
            "M manifest coverage differs from frozen design")
    require(
        m.get("conditions") and len(m["conditions"]) == 36
        and len({item.split("|", 1)[0] for item in m["conditions"]}) == 6,
        "M manifest condition/base keys are incomplete",
    )
    require(
        0 < m_counts["counts"]["M_scheduled_exact_unique_forwards"] <= 2450,
        "M schedule is empty or exceeds phase cap",
    )
    require(
        0 < smoke.get("planned_exact_forwards", 0) <= 60,
        "smoke schedule is empty or exceeds phase cap",
    )
    require(
        d["counts"]["outer_lobo_unique_forwards_both_arms"] <= 1400,
        "D main schedule exceeds phase cap",
    )
    require(
        d["counts"]["outer_lobo_unique_forwards_both_arms"]
        == d["counts"]["outer_lobo_unique_D_KB_forwards"]
        + d["counts"]["outer_lobo_unique_D_INTERP_forwards"],
        "D main arm counts do not sum to the registered schedule",
    )
    require(
        d_sham.get("official_pairable_conditions") == 114
        and d_sham.get("official_raster_nonempty_view_rows_per_arm") == 676
        and d_sham.get("per_arm_forward_cap") == 700,
        "S2B sham manifest does not match the frozen per-arm contract",
    )
    require(
        combined.get("D_sham", {}).get("per_arm_cap") == 700,
        "combined count manifest has a wrong D sham arm cap",
    )
    s2b_inputs = bundle.get("s2b_frozen_inputs", {})
    s2b_d_sha = s2b_inputs.get("d_manifest.json")
    s2b_sham_sha = s2b_inputs.get("sham_manifest.json")
    require(
        isinstance(s2b_d_sha, str)
        and isinstance(s2b_sham_sha, str)
        and combined.get("cross_block", {}).get("s2b_d_manifest_sha256") == s2b_d_sha
        and d_sham.get("official_source_manifest_sha256") == s2b_sham_sha,
        "S2C manifests are not joined to the S2B manifests in this bundle",
    )
    for s2b_name, expected_sha in (
        ("d_manifest.json", s2b_d_sha),
        ("sham_manifest.json", s2b_sham_sha),
    ):
        path = bound_path(root, files, f"/pilot_d/{s2b_name}")
        require(file_sha(path) == expected_sha,
                f"bundle S2B {s2b_name} SHA does not match its frozen-input map")
    with manifest_files["d_sham_views.csv"].open(newline="") as handle:
        sham_views = list(csv.DictReader(handle))
    require(
        len(sham_views) == 676
        and len({
            (row["held_base"], row["base"], row["condition"], row["view"])
            for row in sham_views
        }) == 676,
        "frozen sham view manifest must contain 676 unique views",
    )
    with np.load(manifest_files["d_sham_masks.npz"], allow_pickle=False) as archive:
        mask_keys = [str(value) for value in archive["keys"]]
        masks = np.asarray(archive["masks"], dtype=bool)
    require(
        masks.shape == (114, 1440)
        and len(mask_keys) == len(set(mask_keys)) == 114,
        "frozen sham mask archive must contain 114 keyed [1440] masks",
    )
    mask_by_key = {key: masks[index] for index, key in enumerate(mask_keys)}
    for row in sham_views:
        composite = f"{row['held_base']}|{row['base']}|{row['condition']}"
        require(composite in mask_by_key, f"sham view has no frozen mask: {composite}")
        expected_mask_sha = hashlib.sha256(
            np.ascontiguousarray(mask_by_key[composite]).view(np.uint8)
        ).hexdigest()
        require(
            row.get("chosen_mask_sha256") == expected_mask_sha,
            f"sham view mask SHA mismatch: {composite}",
        )

    local_policy_path = bound_path(root, files, "/ledger/canonical_policy.json")
    local_policy = read_json(local_policy_path)
    require(
        ledger_reconcile.get("policy") == local_policy,
        "local and canonical remote ledger policies differ",
    )
    require(ledger_reconcile.get("match") is True,
            "local canonical ledger mirror does not match remote")
    summary = ledger_reconcile.get("canonical_summary", {})
    require(
        summary.get("history_import_forwards") == 182
        and summary.get("confirmation_forwards") == 0
        and not summary.get("unfinished_jobs"),
        "canonical ledger history/confirmation/job gate failed",
    )
    events = ledger_events or []
    imported = sum(
        int(row.get("n_forward", 0))
        for row in events if row.get("event") == "history_import"
    )
    require(imported == 182, f"fixed history import must be 182, found {imported}")
    return {
        "ok": True,
        "status": "bundle_verified_encode_not_authorized_by_this_check",
        "bundle_sha256": file_sha(bundle_path),
        "content_sha256": content_sha,
        "prereg_sha256": prereg["sha256"],
        "n_bound_files": len(files),
        "ledger_summary": summary,
        "M_forwards": m_counts["counts"]["M_scheduled_exact_unique_forwards"],
        "smoke_forwards": smoke["planned_exact_forwards"],
        "D_main_forwards": d["counts"]["outer_lobo_unique_forwards_both_arms"],
        "D_sham_views_per_arm": 676,
        "artifact_root": str(artifacts),
    }


def successful_result(events: list[dict], batch_id: str) -> dict | None:
    matches = [
        row for row in events
        if row.get("event") == "result" and row.get("batch_id") == batch_id
    ]
    return matches[0] if len(matches) == 1 and matches[0].get("status") == "ok" else None


def require_smoke_success(events: list[dict]) -> dict:
    reservations = {
        row.get("batch_id"): row
        for row in events
        if row.get("event") == "reservation" and row.get("phase") == "smoke"
    }
    successes = [
        result for batch_id in reservations
        if (result := successful_result(events, str(batch_id))) is not None
    ]
    require(successes, "a successful canonical smoke receipt is required before M/D")
    return successes[-1]
