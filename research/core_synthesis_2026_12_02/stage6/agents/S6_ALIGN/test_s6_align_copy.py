from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from verify_align_copy import (
    create_source_manifest,
    verify_source_in_place,
    verify_staged_copy,
)


def _write_fake_store(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "folds").mkdir()
    (root / "pcw_states").mkdir()
    index = {
        "token_dtype": "float16",
        "token_file": "pcw_tokens.float16",
        "sequences": {
            "series_a": {"pcw_state_file": "pcw_states/series_a.npz"}
        },
    }
    (root / "index.json").write_text(json.dumps(index), encoding="utf-8")
    for relative in (
        "pcw_tokens.float16",
        "e_features.float32",
        "window_starts.int32",
        "valid_windows.uint8",
        "selection_reference_index.int16",
        "selection_argmax_patch_index.uint8",
        "selection_distance.float32",
        "pcw_states/series_a.npz",
        *(f"folds/fold_{fold}.json" for fold in range(1, 6)),
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(relative.encode("utf-8"))


def _copy_listed_files(source_store: Path, staged_store: Path, manifest: dict) -> None:
    for row in manifest["files"]:
        relative = row["relative_path"]
        target = staged_store / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_store / relative, target)


def test_source_manifest_and_staged_copy_hash_receipt(tmp_path):
    source_root = tmp_path / "HDD" / "S6_W2R_RUN_20261210"
    source_store = source_root / "fp16_store"
    _write_fake_store(source_store)
    source_manifest = tmp_path / "source_manifest.json"
    manifest = create_source_manifest(
        source_root=source_root,
        source_store=source_store,
        output=source_manifest,
    )

    staged_store = tmp_path / "lab" / "ALIGN" / "feature_store"
    _copy_listed_files(source_store, staged_store, manifest)
    staged_receipt = tmp_path / "lab" / "ALIGN" / "source_copy_receipt.json"
    receipt = verify_staged_copy(
        manifest_path=source_manifest,
        staged_store=staged_store,
        output=staged_receipt,
    )
    assert manifest["source_read_only"] is True
    assert receipt["status"] == "PASS_S6_ALIGN_SOURCE_COPY_SHA256"
    assert receipt["source"] == "kuo:~/HDD/S6_W2R_RUN_20261210"
    assert receipt["file_count"] == len(manifest["files"])
    assert "pcw_states/series_a.npz" in {
        row["relative_path"] for row in manifest["files"]
    }
    assert all(
        row["source_sha256"] == row["staged_sha256"]
        for row in receipt["files"]
    )


def test_staged_copy_hash_verification_fails_closed(tmp_path):
    source_root = tmp_path / "HDD" / "S6_W2R_RUN_20261210"
    source_store = source_root / "fp16_store"
    _write_fake_store(source_store)
    source_manifest = tmp_path / "source_manifest.json"
    create_source_manifest(
        source_root=source_root,
        source_store=source_store,
        output=source_manifest,
    )
    manifest = json.loads(source_manifest.read_text())

    staged_store = tmp_path / "lab" / "ALIGN" / "feature_store"
    _copy_listed_files(source_store, staged_store, manifest)
    (staged_store / "pcw_tokens.float16").write_bytes(b"modified")
    with pytest.raises(ValueError, match="differs from approved source"):
        verify_staged_copy(
            manifest_path=source_manifest,
            staged_store=staged_store,
            output=tmp_path / "receipt.json",
        )


def test_staged_copy_rejects_unapproved_extra_file(tmp_path):
    source_root = tmp_path / "HDD" / "S6_W2R_RUN_20261210"
    source_store = source_root / "fp16_store"
    _write_fake_store(source_store)
    source_manifest = tmp_path / "source_manifest.json"
    manifest = create_source_manifest(
        source_root=source_root,
        source_store=source_store,
        output=source_manifest,
    )
    staged_store = tmp_path / "lab" / "ALIGN" / "feature_store"
    _copy_listed_files(source_store, staged_store, manifest)
    (staged_store / "unapproved.bin").write_bytes(b"extra")
    with pytest.raises(ValueError, match="unapproved extra"):
        verify_staged_copy(
            manifest_path=source_manifest,
            staged_store=staged_store,
            output=tmp_path / "receipt.json",
        )


def test_source_manifest_refuses_a_different_source_tree(tmp_path):
    wrong_root = tmp_path / "other" / "S6_W2R_RUN_20261210"
    source_store = wrong_root / "fp16_store"
    _write_fake_store(source_store)
    with pytest.raises(ValueError, match="approved"):
        create_source_manifest(
            source_root=wrong_root,
            source_store=source_store,
            output=tmp_path / "source_manifest.json",
        )


def test_in_place_source_verification_is_read_only_and_scoped(tmp_path, monkeypatch):
    home = tmp_path / "home"
    source_root = home / "HDD" / "S6_W2R_RUN_20261210"
    source_store = source_root / "fp16_store"
    _write_fake_store(source_store)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
    source_before = {
        path.relative_to(source_store).as_posix(): (
            path.read_bytes(),
            path.stat().st_mtime_ns,
        )
        for path in source_store.rglob("*")
        if path.is_file()
    }

    receipt = verify_source_in_place(
        source_root=source_root,
        source_store=source_store,
        output=tmp_path / "align" / "source_receipt.json",
    )

    assert receipt["verification_mode"] == "approved_source_in_place_read_only"
    assert receipt["staged_root"] == str(source_store.resolve())
    assert receipt["source_read_only"] is True
    assert {
        path.relative_to(source_store).as_posix(): (
            path.read_bytes(),
            path.stat().st_mtime_ns,
        )
        for path in source_store.rglob("*")
        if path.is_file()
    } == source_before

    with pytest.raises(ValueError, match="external receipt path"):
        verify_source_in_place(
            source_root=source_root,
            source_store=source_store,
            output=source_root / "source_receipt.json",
        )
