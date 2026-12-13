"""Tests for s3_method.OAEF: (1) exact parity with the exploration implementation (agents/S3_MAIN/ea.py) on CONF2 folds;
(2) label-free invariance: injecting labels / condition names into the item cannot change the score;
(3) normal-only fitting: fit() never sees non-normal items in outer_lobo (checked by contract in s3_eval)."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "agents/S3_MAIN"))
import s3_eval as E
import s3_method as SM
import ea as EAX


def main():
    items, labels = E.load_cache("conf2")
    bases = E.bases_of(items)
    held = bases[0]
    normal = [items[(b, c)] for b in bases if b != held for c in ("N0", "N1")]
    pairs = [("gt", "omni"), ("stitch", "omni"), ("gt", "dense"), ("gt", "max")]
    worst = 0.0
    for attr, fus in pairs:
        a = SM.OAEF("x", attribution=attr, fusion=fus)
        b = EAX.EA("y", ctx=attr, sharp=("num", "lvl"), fusion=fus)
        sa, sb = a.fit(normal), b.fit(normal)
        for (bb, c), it in items.items():
            if bb != held:
                continue
            d = np.max(np.abs(a.score(dict(it), sa) - b.score(dict(it), sb)))
            worst = max(worst, float(d))
    print("max |OAEF - EA| over held-base conditions:", worst)
    assert worst < 1e-9
    # label-free invariance
    m = SM.OAEF("x")
    st = m.fit(normal)
    for (bb, c), it in list(items.items())[:30]:
        s1 = m.score(dict(it), st)
        poisoned = dict(it, labels=labels[(bb, c)], condition=c, events=labels[(bb, c)]["events"])
        s2 = m.score(poisoned, st)
        assert np.array_equal(s1, s2)
    print("label-injection invariance OK")


if __name__ == "__main__":
    main()
