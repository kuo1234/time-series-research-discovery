"""Lab-only independent check of stored top-five contributions and paired effects."""
import hashlib
import json
from pathlib import Path

import numpy as np


def check(z, row):
    over = z["over"]
    assert np.all(np.diff(z["start"]) == 60)
    assert over.any() and (~over).any()
    for cell in row["cells"]:
        bank, mode, arm = [cell[k] for k in ("bank", "mode", "arm")]
        key = f"{bank}_{mode}_{arm}"
        if key+"_reuse" in z:
            key = str(z[key+"_reuse"])
        idx, dist, y = [z[key+"_"+k] for k in ("index", "distance", "y")]
        assert idx.shape == dist.shape == (len(over), 225, 5)
        assert idx.max() < 16 and np.all(np.diff(np.sort(idx, axis=-1), axis=-1) > 0)
        assert np.all(dist[..., 1:] >= dist[..., :-1])
        np.testing.assert_allclose(dist.mean((1, 2), dtype=np.float64), y, atol=1e-7, rtol=0)
        if arm[1] == "C":
            assert len(z[bank+"_start"]) == len(z[bank+"_id"]) == 16
            assert row["id"] not in z[bank+"_id"]
        else:
            assert z["self_start"].max()+240 <= z["start"][0]
        diff = y[over, None] - y[~over]
        assert abs(diff.mean() - cell["delta"]) < 1e-12
        assert (diff == 0).sum() == cell["ties"]
        assert abs(((diff > 0).mean()+.5*(diff == 0).mean()) - cell["auc"]) < 1e-12
        if arm == "SC":
            cos = z[key+"_cos"]
            assert abs(cos[over].mean()-cos[~over].mean()-cell["cos_delta"]) < 1e-12


if __name__ == "__main__":
    manifest = json.loads(Path("v3_manifest.json").read_text())["completed"]
    records = {m["id"]: m["record_sha256"] for m in manifest.values()}
    data = json.loads(Path("summary.json").read_text())
    for row in data:
        path = Path("cache")/records[row["id"]]/"windows.npz"
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == row["sha"]
        with np.load(path) as z:
            check(z, row)
    print("WINDOWS_MATCH", len(data))
