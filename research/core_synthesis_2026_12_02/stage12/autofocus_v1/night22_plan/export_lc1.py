"""Host only. Export a PRIVATE file of blind proposals. Do not upload the output."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from legal import File, digest, need, shortlist, trace, accept_visual, choose


def unique(pairs):
    need(len(dict(pairs)) == len(pairs), "duplicate key")
    return dict(pairs)


def compute(meta, scores):
    need(set(meta) == {"key", "n", "starts", "O", "P0", "raw_digest", "d0_digest",
                       "parent_digest", "axis_digest", "score_digest", "lc1_digest"}, "blind keys")
    for name in ("parent_digest","axis_digest","score_digest","lc1_digest"):
        s = meta[name]
        need(type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s), name)
    f = File(meta["n"], tuple(sorted(meta["starts"])), tuple(meta["O"]), tuple(meta["P0"]))
    geo = f.seal(meta["key"], meta["raw_digest"], meta["d0_digest"])
    need(geo == meta["lc1_digest"], "geometry changed")
    need(set(scores) == {"z21","z15"}, "two blind maps")
    for v in scores.values():
        need(v.dtype == np.float64 and v.shape == (5, 61) and np.isfinite(v).all(), "map")
    need(digest([scores["z21"].tolist(), scores["z15"].tolist()]) == meta["score_digest"],
         "map changed")
    ledger, approved = [], {}
    for i, a in enumerate(f.starts):
        v, u = (scores[name][i].tolist() for name in ("z21","z15"))
        groups = shortlist(f, a, v, u)
        approved[a] = [g[0] for g in groups if accept_visual(g[0], v, u)]
        ledger.append(dict(a=a, k=len(f.part(a)),
                           slots=[[asdict(e) for e in group] for group in groups],
                           checks=[(asdict(e), bad, high) for e, bad, high in trace(f, a, v)]))
    out = dict(version="LC1", input_digest=digest(meta), windows=ledger,
               visual=choose(f, approved))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("private_output", type=Path)
    args = p.parse_args()
    meta = json.loads(args.manifest.read_text(encoding="utf-8"), object_pairs_hook=unique)
    with np.load(args.scores, allow_pickle=False) as z:
        need(len(z.files) == 2, "members")
        out = compute(meta, {k:z[k] for k in z.files})
    buf = json.dumps(out, sort_keys=True, allow_nan=False, separators=(",",":")).encode()
    with args.private_output.open("xb") as f:
        f.write(buf)
    print(sha256(buf).hexdigest())


if __name__ == "__main__":
    main()
