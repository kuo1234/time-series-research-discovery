"""Generate all model scores without using outcome columns. Run before score.py."""

import argparse
import json
import zipfile
from hashlib import sha256
from pathlib import Path

import numpy as np

from io_data import ARCHIVE, DELAY, day_files, digest, motions, read_day, roster
from model import ALL, Bank, features, partition, thresholds


def generate(out):
    root = out / "predictions"
    root.mkdir(parents=True, exist_ok=True)
    files = {}

    def save(name, **arrays):
        np.savez(root / (name + ".npz"), **arrays)
        files[name] = digest(root / (name + ".npz"))

    crops = 0
    with zipfile.ZipFile(ARCHIVE) as z:
        for idx, (key, n, _, hash_x) in enumerate(roster()):
            with z.open("TSB-AD-U/" + key + ".csv") as stream:
                x = np.loadtxt(stream, skiprows=1, delimiter=",", usecols=0, dtype="<f8")
            assert sha256(x.tobytes()).hexdigest() == hash_x
            if len(x) != n:
                assert n == 40000 and len(x) > n
                crops += 1
            assert np.isfinite(x[:n]).all()
            save(f"dev{idx}", **partition(features(x[:n])))
            if idx % 100 == 0:
                print("DEV", idx + 1, flush=True)
    assert crops == 17
    paths = day_files()
    base, _, ticks = motions(read_day(paths[0]))
    assert np.diff(ticks).min() > DELAY
    assert len(base) == 150
    bank = Bank(base[:100], 6, 0.05)
    q = thresholds(bank.predict(base)["score"][100:])
    for batch, path in enumerate(paths[1:], 2):
        x, idx, deadline = motions(read_day(path))
        assert np.diff(deadline).min() > DELAY
        save(f"day{batch}", **bank.predict(x), q=q, idx=idx, deadline=deadline, k=bank.k)
    path = out / "receipt.json"
    path.write_text(
        json.dumps(
            {"arms": ALL, "files": files, "day_hash": [digest(f) for f in paths]}, sort_keys=True
        )
        + "\n"
    )
    print(len(files), "prediction sets written", digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("out119"))
    generate(p.parse_args().out)
