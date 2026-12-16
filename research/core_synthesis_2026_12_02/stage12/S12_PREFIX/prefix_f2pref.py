"""F2-PREF (follow-up arm): F2 with a prior from the OTHER half's PREFIX windows only.

The original F2 prior pools every window (prefix + test) of the other half's series
(N = pref tokens): an unlabelled whole-series prior from other sources.  F2-PREF only
uses windows that lie fully inside each other-half series' prefix, i.e. data that
would be available before any test point.  Same alpha = n/(n+100), shrinkage and
scoring as F2; N = pref, R = pref.

Pass A: every series of the 559 list -> encode N = pref prefix windows [0, first) only
        -> moments_pref/<key>.npz (count, position sum, X'X).
Pass B: every common-cohort series -> re-encode N = pref (all windows), assert the token
        SHA-256 equals the main run, F2-PREF with the other half's prefix prior
        -> scores_f2pref/<key>.npz.  Tokens are deleted after each series.
"""
import json
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import cells as K
import prefix as P
import visual as v
from evaluate import cohort
from period import load, sha

MOMP = P.HERE/"moments_pref"
OUTP = P.HERE/"scores_f2pref"


def prefix_prior(half, rows, directory=None):
    """Pooled prefix-window moments of every series of `half`; None until complete."""
    directory = MOMP if directory is None else directory
    ids = [r["id"] for r in rows if r["half"] == half]
    paths = [directory/(sha(i)[:24]+".npz") for i in ids]
    if not all(p.exists() for p in paths):
        return None
    count, pos, xx = 0, 0., 0.
    for p in paths:
        with np.load(p) as f:
            assert str(f["half"]) == half and bool(f["prefix_only"])
            count += int(f["count"])
            pos = pos + f["pos"]
            xx = xx + f["xx"]
    return K.prior_from_moments(count, pos, xx) + (ids, count)


def pass_a(model, row):
    sid, cut = row["id"], int(row["train_end"])
    x = load(sid)
    starts = np.arange(0, len(x)-K.W+1, K.STEP)
    first = int(np.searchsorted(starts+K.W, cut, side="right"))
    d = 896
    if first == 0:
        c, pos, xx = 0, np.zeros((225, d)), np.zeros((d, d))
    else:
        with tempfile.TemporaryDirectory(dir=P.HERE/"scratch") as scratch:
            z = v.prefix_normalize(x, cut)
            tok = P.encode(model, starts[:first], lambda s: v.render(z, K.W, s),
                           Path(scratch)/"p.npy")
            # only windows that end inside the prefix
            assert int(starts[first-1])+K.W <= cut
            c, pos, xx = K.token_moments(tok, 0, first, torch, P.DEVICE)
            pos, xx = pos.cpu().numpy(), xx.cpu().numpy()
    P.save(MOMP/(sha(sid)[:24]+".npz"), half=row["half"], count=c, pos=pos, xx=xx,
           prefix_only=True, first=first)


def pass_b(model, row, priors):
    sid, cut = row["id"], int(row["train_end"])
    key = sha(sid)[:24]
    x = load(sid)
    starts, first, refs = K.layout(len(x), cut, v.b0.reference_ids, v.b0.legal_reference_mask)
    with np.load(P.OUT/(key+".npz")) as f:
        digest = str(f["digest_p"])
    with tempfile.TemporaryDirectory(dir=P.HERE/"scratch") as scratch:
        tmp = Path(scratch)
        z = v.prefix_normalize(x, cut)
        tok = P.encode(model, starts, lambda s: v.render(z, K.W, s), tmp/"p.npy")
        assert P.digest(tok) == digest, sid
        prior = priors[P.other_half(row["half"])]
        feats, a = P.f2_pcw(tok, first, prior[:2], tmp/"f2p.npy")
        pts = P.test_points(feats, starts, first, refs["p"], len(x), cut)
    P.save(OUTP/(key+".npz"), **{"F2-PREF": pts, "alpha": np.float64(a)})


@torch.no_grad()
def main():
    rows = cohort()
    for d in (MOMP, OUTP, P.HERE/"scratch"):
        d.mkdir(exist_ok=True)
    args = SimpleNamespace(harness_dir=v.HARNESS, upstream_src=v.ROOT/"src",
                           expected_commit="0be0fc5", weights=v.ROOT/"model.pt")
    _, _, _, model, _, *_ = v.enc.load_encoder(args)
    os.chdir(P.HERE)
    order = sorted(rows, key=lambda r: int(r["T"]))
    for i, row in enumerate(order):
        if (MOMP/(sha(row["id"])[:24]+".npz")).exists():
            continue
        while v.enc.free_available_gib() < 6:
            time.sleep(30)
        pass_a(model, row)
        print(time.strftime("%FT%T"), "A", i+1, row["id"], flush=True)
    priors = {h: prefix_prior(h, rows) for h in ("dev", "validation")}
    for h, p in priors.items():
        assert p is not None
        assert set(p[2]) == {r["id"] for r in rows if r["half"] == h}
        assert not set(p[2]) & {r["id"] for r in rows if r["half"] != h}
    json.dump({h: dict(series=len(p[2]), prefix_windows=int(p[3])) for h, p in priors.items()},
              open(P.HERE/"priors_pref.json", "w"))
    for i, row in enumerate(order):
        key = sha(row["id"])[:24]
        with np.load(P.OUT/(key+".npz")) as f:
            if str(f["status"]) != "ok":
                continue
        if (OUTP/(key+".npz")).exists():
            continue
        while v.enc.free_available_gib() < 6:
            time.sleep(30)
        pass_b(model, row, priors)
        print(time.strftime("%FT%T"), "B", i+1, row["id"], flush=True)
    print("F2PREF_DONE", flush=True)


if __name__ == "__main__":
    main()
