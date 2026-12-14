import ast
import inspect
import sys

import pytest

import run_p4_unattended as runner


@pytest.mark.skipif(sys.platform != "linux", reason="controller uses inotify")
def test_pt_wait_follows_every_p4_report(tmp_path, monkeypatch):
    # Derive the sequence from the producer so new stages exercise the waiter.
    tree = ast.parse(inspect.getsource(runner.execute))
    calls = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == "report"),
                   key=lambda n: n.lineno)
    states = [ast.literal_eval(call.args[0]) for call in calls]
    assert "P4_P2_CROSSCHECK" in states and states[-1] == "P4_COMPLETE"
    path = tmp_path / "STATUS.json"
    runner.save(path, {"status": states[0]})
    read = runner.read
    seen = []

    def advance(path):
        current = read(path)
        seen.append(current["status"])
        if len(seen) < len(states):
            runner.save(path, {"status": states[len(seen)]})
        return current

    monkeypatch.setattr(runner, "read", advance)
    assert runner.wait_p2(path, "P4")["status"] == "P4_COMPLETE"
    assert seen == states
    runner.save(path, {"status": "P4_FAILED"})
    with pytest.raises(ValueError, match="P4 stopped"):
        runner.wait_p2(path, "P4")
