"""Independent REL1 bridge for authorized NEW inputs, never an old-U query driver."""
from hashlib import sha256
import numpy as np
from base16 import require


def parents(x):
    d = x["d"]
    return [[int(l), int(r), int(l+np.argmax(d[l:r]))] for l, r in x["boxes"]]


def handoff(x):
    """Private fingerprint. Check equality on the trusted host, never send it to a VLM."""
    q = sha256()
    for a in (np.asarray(x["d"], dtype="<f8"),
              np.asarray(parents(x), dtype="<i8").reshape(-1, 3)):
        q.update(str(a.shape).encode()+b"|"+a.tobytes())
    return q.hexdigest()


def join(x, d0, sealed, protocol):
    """Import unchanged #129 predictions, never change K. D0 duplicates are billed."""
    p = parents(x)
    baseline = set(d0) | {z[2] for z in p}
    require(len(d0) == len(set(d0)) and all(any(l <= t < r for l, r, _ in p) for t in d0),
            "invalid D0")
    plan = protocol.supply(x["d"], p)
    # The label-free renderer adds an availability flag that is not used to select.
    for row, received in zip(plan["pool"], sealed["plan"]["pool"], strict=True):
        require(type(received["sham_ok"]) is bool, "invalid marker flag")
        row["sham_ok"] = received["sham_ok"]
    votes = {int(i):v for i, v in sealed["votes"].items()}
    require(sealed["plan"] == plan, "REL1 candidate drift")
    proposals = protocol.predictions(plan, votes)
    require(proposals == {k:{int(i):p for i,p in v.items()} for k,v in sealed["arms"].items()},
            "REL1 decode drift")
    audit = {}
    for name, choices in proposals.items():
        require(all(p[i][0] <= pt < p[i][1] and pt != p[i][2] for i, pt in choices.items()),
                "REL1 coordinate")
        audit[name] = dict(extra=list(choices.values()), paid=len(choices),
                           overlap=len(set(choices.values()) & baseline))
    return dict(locked=sorted(baseline), arms=audit)
