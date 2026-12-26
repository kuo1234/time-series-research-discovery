"""Small synthetic development panel. Run once in a new private directory."""
import hashlib
import json
import os
from pathlib import Path

ROOT = 7622701


def design():
    for f in range(4):
        for b in range(4):
            yield f, b, ("D0", "D2", "D3", "D5")[(f + (0, 2, 1, 3)[b]) % 4]


def select(pool, n, boxes):
    """Consume sealed OUTSIDE01 lists without looking at scores or truth."""
    arms = {name: pool[name][:4] for name in ("RAW", "AGREE")}
    if len(arms["RAW"]) != len(arms["AGREE"]):
        raise ValueError("unequal proposal counts")
    for pts in arms.values():
        if len({p // 60 for p in pts}) != len(pts):
            raise ValueError("repeated cell")
        for p in pts:
            if (type(p) is not int or not 2 <= p < n-2 or not 2 <= p % 60 <= 57
                    or any(p-2 < r and l < p+3 for l, r in boxes)):
                raise ValueError("illegal five-point window")
    return arms, sorted(set(arms["RAW"] + arms["AGREE"]))


def decode(center, forward, reverse):
    letters = "ABCDE"
    if any(a not in tuple(letters + "N") for a in (forward, reverse)):
        raise ValueError("invalid receipt")
    if "N" in (forward, reverse) or letters.index(forward) != letters[::-1].index(reverse):
        return None
    return center - 2 + letters.index(forward)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate():
    import numpy as np
    import synth1 as S
    G = S.G
    assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert digest(S.__file__) == "42acf4a8b8fb5cbeafc0e95350469cb77bcb1dab1ad2e3c82e103dfd38f5acd7"
    assert digest(G.__file__) == "6097ad0cc2356be9c93c2a195c17ad3ff40c416f0aa1bfb5702c71612be4cf27"
    os.umask(0o077)
    out = Path("pilot16")
    out.mkdir()
    (out/"inputs").mkdir()
    S.BATCH["pilot"] = (ROOT, 4, "dev")
    rng = G.rng(ROOT, 255, 255, 255, 2)
    seen, truth = set(), {}
    for f, b, variant in design():
        variants, _, mothers = S.series("pilot", f, b)
        x, events = variants[variant]
        key = rng.bytes(12).hex()
        ids = {mothers[1], G.digest(x), G.digest(x, 6)}
        assert not seen.intersection(ids) and key not in truth and np.isfinite(x).all()
        seen.update(ids)
        mask = np.zeros(len(x), bool)
        for a, z, _ in events:
            assert 0 <= a < z <= len(x)
            mask[a:z] = True
        assert [tuple(e) for e in G.runs(mask)] == [(a, z) for a, z, _ in events]
        assert (variant == "D2") == (not events)
        truth[key] = dict(family=f, base=b, variant=variant, mother=mothers[1],
                          events=[[int(a), int(z), k] for a, z, k in events])
        np.save(out/"inputs"/(key+".npy"), x)
    assert len(truth) == 16
    (out/"truth.json").write_text(json.dumps(truth, sort_keys=True))
    files = {p.stem: digest(p) for p in sorted((out/"inputs").glob("*.npy"))}
    seal = dict(root=ROOT, code=digest(__file__), files=files, truth=digest(out/"truth.json"))
    (out/"inputs.json").write_text(json.dumps(seal, sort_keys=True))
    print("SEALED", len(files), digest(out/"inputs.json"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    generate()
