import pytest
import torch
import p3_isolated as jobs


@pytest.mark.parametrize("errors", [
    (FloatingPointError,), (FloatingPointError, FloatingPointError), (ValueError,),
])
def test_child_retry(tmp_path, monkeypatch, errors):
    torch.set_num_threads(1)
    calls = tmp_path / "calls"

    def train(seed, **kwargs):
        with calls.open("a") as out:
            print(seed, file=out)
        n = len(calls.read_text().splitlines())
        if n <= len(errors):
            raise errors[n-1]("FloatingPointError in text is not a type")
        return {}, {}, {}

    monkeypatch.setattr(jobs.p3_model, "_train_predict_seed_once", train)
    monkeypatch.setattr(jobs, "check_ram", lambda: None)
    args = dict(seed=20261208, device="cpu", checkpoint_path=tmp_path / "model")
    if errors == (FloatingPointError,):
        receipt = jobs.fit_once("P3-RANK", args)[2]
        assert receipt == dict(numerical_retry_count=1, attempt_count=2)
    else:
        with pytest.raises(jobs.ChildNumericalError if len(errors) == 2 else RuntimeError):
            jobs.fit_once("P3-RANK", args)
    assert calls.read_text().splitlines() == ["20261208"] * (1 if errors == (ValueError,) else 2)
