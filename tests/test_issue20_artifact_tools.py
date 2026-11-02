import importlib.util
from pathlib import Path
import json

import pytest

PATH = Path(__file__).parents[1] / "research/issue20_integration_design/verify_p05_artifacts.py"
SPEC = importlib.util.spec_from_file_location("verify_p05", PATH)
verify_p05 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify_p05)


def test_unavailable_original_is_explicit(tmp_path):
    with pytest.raises(ValueError, match="ARTIFACT_UNAVAILABLE"):
        verify_p05.verify(tmp_path)


def test_corrupt_model_rejected_even_when_receipts_claim_original(tmp_path):
    for name in verify_p05.FILES:
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "scores_manifest.json").write_text(json.dumps({
        "model_sha256": verify_p05.MODEL_SHA, "scores_sha256": verify_p05.SCORES_SHA,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="original model"):
        verify_p05.verify(tmp_path)
