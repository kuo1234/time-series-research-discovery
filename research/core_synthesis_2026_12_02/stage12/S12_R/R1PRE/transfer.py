"""MGH-only contracts. No network, no label files opened here."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def event_record(arousal, T):
    """Custodian: official target vector, original signal length; no stage annotations."""
    y = np.asarray(arousal).squeeze()
    if y.shape != (T,) or not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("invalid arousal vector")
    n = min(T, 900000)
    cut = 60*(n//600)

    def runs(value):
        mask = y[cut:n] == value
        return (cut+np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)).tolist()

    return dict(events=runs(1), unscored=runs(-1))


def merge(plan, shards, out):
    """Blind merge. JSON plan maps opaque person ID to frozen input NPZ SHA."""
    rows, hosts = {}, {}
    out.mkdir()
    for d in shards:
        raw = (d/"manifest.json").read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        m = json.loads(raw)
        if hosts and (m["code"] != code or m["weights"] != weights):
            raise ValueError("mixed source or weights")
        code, weights = m["code"], m["weights"]
        for sid, r in m.pop("rows").items():
            n = r["T"]
            if (sid in rows or not sid or Path(sid).name != sid or r["unit"] != sid
                    or plan.get(sid) != r["input_sha"] or not 0 < n <= 900000
                    or r["train_end"] != 60*(n//600)):
                raise ValueError("person/input/cut mismatch")
            name = sid+".npz"
            shutil.copyfile(d/name, out/name)
            if hashlib.sha256((out/name).read_bytes()).hexdigest() != r["output_sha"]:
                raise ValueError("output SHA")
            rows[sid] = dict(r, shard=h)
        hosts[h] = m
    if not rows or rows.keys() != plan.keys() or len({r["x_sha"] for r in rows.values()}) != len(rows):
        raise ValueError("incomplete cohort or duplicate x")
    manifest = out/"manifest.json"
    manifest.write_text(json.dumps(dict(code=code, weights=weights, shards=hosts, rows=rows),
                                   sort_keys=True, indent=2)+"\n")
    print(hashlib.sha256(manifest.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    merge(json.loads(args.plan.read_text()), args.shards, args.out)
