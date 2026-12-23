"""Run with the four unmodified P1B_P2A files listed in SELF_REVIEW."""
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
import validate7 as old
from score import unit, write

e = old.e


def cases():
    t = np.arange(4800)
    r = t / 4799
    i = 0
    for kind, periods in [
        ("stable", (33, 35, 37, 40, 44, 48, 55, 79, 126, 183, 259, 347, 453, 520, 587)),
        ("speed", (37, 126, 347)),
    ]:
        for p, phase, a, sigma in itertools.product(periods, (.19, .73), (.25, 2.), (.03, .15, .4)):
            cycles = t/p if kind == "stable" else np.minimum(t, 2400)/p + np.maximum(t-2400, 0)/(1.3*p)
            u = 2*np.pi*(cycles + phase)
            noise = np.random.default_rng(831000+i).standard_normal(4800)
            yield (i, kind, p, phase, a, sigma), np.sin(u) + a*np.sin(2*u+.4) + sigma*noise
            i += 1
    for kind in ("walk", "AR0.5", "AR0.9", "AR0.99", "slow", "drift", "pink", "white"):
        for _ in range(20):
            x = np.random.default_rng(831000+i).standard_normal(4800)
            if kind == "walk":
                x = x.cumsum()
            elif kind.startswith("AR") or kind == "drift":
                rho = .8 if kind == "drift" else float(kind[2:])
                scale = np.sqrt(1-rho*rho)
                for j in range(1, len(x)):
                    x[j] = rho*x[j-1] + scale*x[j]
                if kind == "drift":
                    x += 3*r
            elif kind == "slow":
                x = r*r + .02*x
            elif kind == "pink":
                f = np.fft.rfft(x)
                f[0] = 0
                f[1:] /= np.sqrt(np.arange(1, len(f)))
                x = np.fft.irfft(f)
            yield (i, kind, "", "", "", ""), x
            i += 1


def curves(c, s):
    baseline, count = old.measure(c, s)
    z = np.zeros((1200, 896), np.float32)
    for start, block in zip(s//4, c-c.mean(0)):
        z[start:start+60] += block.repeat(4, axis=0)
    z = unit(z/count[:, None].astype("f"))
    out = {"original": baseline["full"] if baseline["active"] else 0}
    for label, b in [("full", z), ("left", z[:600]), ("right", z[600:])]:
        g = b @ b.T
        scores = [float(g.diagonal(h).mean()) for h in range(7, 151)]
        assert scores[baseline[label]//4-7] == baseline[label+"_sim"]
        out[label] = " ".join(map(str, scores))
    return out


def main():
    model = e.load()
    files = [__file__, "run.sh", "encode.py", "score.py", old.__file__, e.v.__file__, e.v.s4.__file__]
    code = {Path(f).name: e.sha(f) for f in files}
    s = old.starts(82193)
    rows = []
    for args, x in cases():
        row = dict(zip("i kind p phase harmonic sigma".split(), args))
        row["input_sha"] = hashlib.sha256(x.tobytes()).hexdigest()
        z = e.v.prefix_normalize(x, len(x))
        fp = hashlib.sha256(json.dumps(code, sort_keys=True).encode() + x.tobytes()
                            + z.tobytes() + s.tobytes()).hexdigest()
        path = Path(f"cols_{args[0]:03}.npz")
        meta = path.with_suffix(".json")
        if meta.exists():
            record = json.loads(meta.read_text())
            assert record["fingerprint"] == fp and record["sha"] == e.sha(path)
            with np.load(path) as data:
                assert np.array_equal(data["start"], s)
                c = data["col"]
        else:
            begin = time.monotonic()
            c = old.columns(model, z, s)
            np.savez(path, col=c, start=s)
            record = dict(fingerprint=fp, sha=e.sha(path), seconds=time.monotonic()-begin)
            tmp = meta.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(meta)
        rows.append({**row, **record, **curves(c, s)})
        print(args[0], args[1])
    assert len(rows) == len({r["input_sha"] for r in rows}) == 376
    write("curves.csv", rows)
    Path("index.json").write_text(json.dumps(dict(code=code, starts=s.tolist(), torch=torch.__version__,
        numpy=np.__version__, device=torch.cuda.get_device_name(), csv=e.sha("curves.csv")), indent=2)+"\n")


if __name__ == "__main__":
    main()
