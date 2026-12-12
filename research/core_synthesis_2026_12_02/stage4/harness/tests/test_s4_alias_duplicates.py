"""CPU-only checks for exact-raw-duplicate score aliases."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s4_alias_duplicates as alias  # noqa: E402


def test_raw_duplicate_alias_copies_scores_and_updates_provenance() -> None:
    source_id = "UCR2021::source"
    target_id = "TSBADU::target"
    raw_sha = "a" * 64
    manifest = pd.DataFrame([{
        "id": target_id,
        "dataset": "TSB-AD-U",
        "ucr_archive_match": f"UCR2021::missing|{source_id}",
        "ucr_match_type": "raw_sha256",
        "sha256": raw_sha,
        "z_sha256": "b" * 64,
        "source_file": "target.csv",
        "eva_member": True,
    }])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = alias.npz_path(root, source_id)
        src.parent.mkdir(parents=True)
        np.savez_compressed(
            src,
            score_AP_k3_ovl=np.arange(8, dtype=np.float32),
            meta_json=np.asarray(json.dumps({
                "id": source_id,
                "dataset": "UCR-Archive-2021",
                "raw_sha256": raw_sha,
                "forward_count": 8,
            })),
        )

        result = alias.alias_scores(
            manifest, root,
            eva_only=True,
            remote_ledger=root / "remote_ledger.jsonl",
            local_pending=root / "local_pending.jsonl",
        )

        assert result[0]["status"] == "aliased"
        target = alias.npz_path(root, target_id)
        with np.load(target, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["score_AP_k3_ovl"], np.arange(8, dtype=np.float32))
            meta = json.loads(str(z["meta_json"].item()))
        assert meta["id"] == target_id
        assert meta["dataset"] == "TSB-AD-U"
        assert meta["forward_count"] == 0
        assert meta["gpu_seconds"] == 0
        assert meta["score_alias"]["source_id"] == source_id
        assert meta["score_alias"]["alias_forward_count"] == 0
        assert meta["score_alias"]["source_forward_count"] == 8
        remote_rows = (root / "remote_ledger.jsonl").read_text().splitlines()
        local_rows = (root / "local_pending.jsonl").read_text().splitlines()
        assert len(remote_rows) == len(local_rows) == 1
        assert json.loads(remote_rows[0])["n_forward"] == 0


if __name__ == "__main__":
    test_raw_duplicate_alias_copies_scores_and_updates_provenance()
    print("exact raw duplicate alias CPU regression: PASS")
