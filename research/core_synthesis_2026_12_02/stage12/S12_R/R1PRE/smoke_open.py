"""Use the same three smoke outputs; no other series. Run without -O."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from readouts import evaluate, verified
from score_new import inputs
from transfer import event_record, merge


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


batch = Path(sys.argv[1])
manifest = batch/"manifest.json"
data = json.loads(verified(manifest, sys.argv[2]))
assert [r["K"] for r in data["rows"].values()] == [1, 2, 3]
with tempfile.TemporaryDirectory() as d:
    tmp = Path(d)
    target = np.zeros(900010, np.int8)
    target[89999:90003] = 1
    target[90003:90010] = -1
    target[-12:] = 1
    assert event_record(target, len(target)) == {
        "events": [[90000, 90003], [899998, 900000]], "unscored": [[90003, 90010]]}
    # Exercise the frozen person and cut contract on mock shard metadata.
    plan, shards = {}, []
    for sid, row in data["rows"].items():
        shard = tmp/sid
        shard.mkdir()
        plan[sid] = row["input_sha"]
        np.savez(shard/(sid+".npz"), train_end=60*(row["T"]//600))
        meta = dict(row, train_end=60*(row["T"]//600), output_sha=digest(shard/(sid+".npz")))
        (shard/"manifest.json").write_text(json.dumps(dict(data, rows={sid: meta})))
        shards.append(shard)
    merge(plan, shards, tmp/"merged")
    try:
        merge(plan, shards+shards[:1], tmp/"duplicate")
    except ValueError as e:
        assert "person" in str(e)
    else:
        raise AssertionError("accepted duplicate person")
    events = tmp/"events.json"
    out = tmp/"output"
    labels = {"0": [], "1": [[1021, 1100]], "2": [[1400, 1402], [14522, 14523]]}
    events.write_text(json.dumps({s: dict(events=e, unscored=[]) for s, e in labels.items()}))
    cmd = [sys.executable, "-B", Path(__file__).with_name("readouts.py"), batch,
           digest(manifest), events, digest(events), out]
    bad = cmd.copy()
    bad[4] = "0"*64
    test = subprocess.run(bad, capture_output=True, text=True)
    assert test.returncode and "ValueError:" in test.stderr and not out.exists()
    subprocess.run(cmd, check=True)
    assert len((out/"series.csv").read_text().splitlines()) == 4
    # Left midpoint and 50% exactly, abutting windows, signal tail.
    with np.load(batch/"1.npz") as z:
        B, O = z["B"], z["O"]
        test = evaluate(B, O, 1021, {"B0": np.array([[1021, 0], [1261, 0]])},
                        [[1500, 1502], [8400, 8401]])
        assert [test["B0_"+k] for k in ("hit", "mid", "half", "U", "R")] == [1, 1, 1, 480, 1]
        picks = {k: z[k] for k in ("B0", "R1", "Q1", "R1UR", "Q1UR")}
        masked = evaluate(B, O, 1021, picks, [], [[1021, 8401]])
        for name in picks:
            assert masked[name+"_unscored"] == masked[name+"_U"]
            assert masked[name+"_fixed"] == masked[name+"_assigned"] == 0
        try:
            evaluate(B, O, 1021, picks, [[1021, 1022]], [[1021, 8401]])
        except ValueError as e:
            assert "overlaps" in str(e)
        else:
            raise AssertionError("accepted overlap")
        np.savez(tmp/"bad.npz", x=B, train_end=1021, label=[])
    try:
        inputs(tmp/"bad.npz")
    except ValueError as e:
        assert "only x" in str(e)
    else:
        raise AssertionError("accepted extra field")
print("smoke opening OK")
