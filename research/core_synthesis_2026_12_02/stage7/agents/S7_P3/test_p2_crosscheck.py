from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "S7_P2"))
import json

import numpy as np
import pytest

import s7_p2_crosscheck as cc
from test_parallel_metrics import fixture


def test_crosscheck_pass_and_fail(tmp_path):
    kw = fixture(30)
    reference = cc.synthetic_reference(tmp_path / "eval.json", **kw)
    receipt = cc.check(**kw, evaluation_path=reference)
    assert receipt["passed"] and receipt["n_ids"] == 20 and receipt["max_abs_diff"] == 0
    assert receipt["ids"] == cc.sample_ids([r["id"] for r in kw["records"]])
    data = json.loads(Path(reference).read_text())
    sid = receipt["ids"][4]
    data["per_id_metrics"]["B"][sid]["VUS-PR"] += 2e-9
    Path(reference).write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"B/{sid}"):
        cc.check(**kw, evaluation_path=reference)
    data["per_id_metrics"]["B"][sid]["VUS-PR"] -= 2e-9 - 5e-10
    Path(reference).write_text(json.dumps(data))
    assert cc.check(**kw, evaluation_path=reference)["passed"]
