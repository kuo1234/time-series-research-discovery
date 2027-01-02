"""Generate the registered blind family on small file fixtures.
Batch, checkpoint and optimize at the host. This implementation favors clarity.
"""
from path24 import need
from rank24 import evidence, fuse, predict, rerank, vector

P = ("free", "fixed", "scramble", "nocycle", "warp")
S = ("single", "shuffle", "flat", "no_vote")


def family(j14, bank):
    b = vector(j14)
    n = len(b)
    out, signals, logs = predict(b, bank)
    for name, q in signals.items():
        for mode in ("HEAD", "TAIL", "OPEN"):
            out[name+"_"+mode] = rerank(b, q, mode)[0]
        for tag, ctrl in (("SHIFT", "shift"), ("RANDOM", "random")):
            out[name+"_"+tag] = rerank(b, q, control=ctrl)[0]
    for branch, variants in (("PATH", P), ("STATE", S)):
        for mode in variants:
            q, _ = evidence(n, bank, branch, mode=mode)
            out[branch+"_"+mode.upper()] = rerank(b, q)[0]
    for policy in ("pooled", "sham"):
        parts = []
        for name in ("PATH", "STATE"):
            q, _ = evidence(n, bank, name, policy=policy)
            parts.append(q)
            out[name+"_"+policy.upper()] = rerank(b, q)[0]
        out["JOINT_"+policy.upper()] = rerank(b, fuse(parts, policy))[0]
    for w in (60, 240):
        for name in ("PATH", "STATE"):
            q, _ = evidence(n, bank, name, widths=(w,))
            out[name+"_"+str(w)] = rerank(b, q)[0]
    need(len(out) == 37, "arm roster")
    return out, logs
