"""Use SHORT unmodified, adapting only cohort, paths and machine limits."""
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_gpu as short
import run_cpu as cpu
import xlib as L
import run_part_v as v

L.DATA = Path.cwd()
V = Path("S12_FUSE/V")


def indexed(path):
    with path.open() as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def cohort():
    pool, meta = cpu.read_pool(short.HERE/"pool_E1.csv", short.HERE/"period_E1.csv")
    rows = {s: dict(**meta[s], group=r["group"], E=1) for s, r in pool.items()}
    for sid, r in indexed(V/"evaluation_metadata.csv").items():
        assert sid not in rows
        rows[sid] = dict(T=int(r["T"]), cut=int(r["train_end"]), stratum=r["stratum"],
                         group=r["group_id"], E=0)
    assert len(rows) == 559 and len({r["group"] for r in rows.values()}) == 226
    return rows


def shard(index):
    meta = indexed(V/"cost_metadata.csv")
    ids = sorted(meta)[62:]
    parts = [[],[]]
    sizes = [0,0]
    for sid in sorted(ids,key=lambda s:-int(meta[s]["T"])):
        j = sizes.index(min(sizes))
        parts[j].append(sid)
        sizes[j] += int(meta[sid]["T"])
    return parts[index]


def run(mode):
    import encode_s7_tokens as enc
    import s4_vit4ts as s4
    # Review 8 lab hosts use SHORT's 6 GiB floor and disk-backed PCW.
    policy = s4.runtime_policy_snapshot
    enc.MIN_AVAILABLE_GIB = 6
    s4.runtime_policy_snapshot = lambda **kw: dict(policy(**kw), min_available_gib=6)
    period = Path(os.environ.get("R2_ENV",Path.cwd().parent))/"S12_PERIOD"
    assert L.sha_file(period/"model.pt") == v.WEIGHTS_SHA == short.WEIGHTS
    original = enc.load_encoder

    def load(args):
        args.upstream_src, args.weights = period/"src", period/"model.pt"
        result = original(args)
        os.chdir(L.DATA)
        return result

    enc.load_encoder = load
    short.MEMORY_FRACTION = .9
    short.DISK_LIMIT = 350 * 2**30
    rows = cohort()
    pilot = sorted((s for s in rows if rows[s]["E"]), key=lambda s: (rows[s]["T"], s))[:3]
    e0 = sorted(s for s in rows if not rows[s]["E"])
    if mode == "cross":
        pilot = e0[:3]
        jobs = [("cross",pilot)]
    elif mode in ("lab","lab2"):
        ids = shard(int(mode=="lab2"))
        if mode=="lab2":
            checks = json.loads(Path("cross_checks.json").read_text())
            assert len(checks)==6 and max(r["max_abs"] for r in checks) <= .001
        jobs = [("full",ids)]
    else:
        jobs = [("pilot",pilot),("full",e0)]
    families = short.FAMILIES
    for tag, ids in jobs:
        subset = {s: rows[s] for s in ids}
        cpu.read_pool = lambda *_: (subset, subset)
        if mode in ("lab","lab2"):
            for family in families:
                arm = family[0]
                if mode=="lab" and arm=="G60":
                    subset[e0[61]] = rows[e0[61]]
                short.FAMILIES = (family,)
                short.run(SimpleNamespace(work=Path(tag), stats=Path(mode+arm+".csv"), smoke=False,
                                          fuse_series=None,period_series=None,summary=Path(mode+arm+".json")))
                Path(arm+".done").write_text("ok\n")
            return
        short.run(SimpleNamespace(work=Path(tag),stats=Path(tag+".csv"),smoke=False,
                                  fuse_series=None,period_series=None,summary=Path(tag+".json")))
        if tag in ("pilot","cross"):
            checks = []
            for s in pilot:
                for arm, _, _ in short.FAMILIES:
                    a, b = [cpu.gpu_branch(Path(p), s, L.key(s), arm, rows[s]["T"])[0]
                            for p in ("full/points" if tag=="cross" else "points", tag+"/points")]
                    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
                    error = float(np.nanmax(abs(a-b)))
                    checks.append(dict(id=s, arm=arm, T=len(a), max_abs=error,
                                       different=int(np.sum((a != b) & np.isfinite(a)))))
                    print(checks[-1])
                    assert error <= .001
            Path("cross_checks.json" if tag=="cross" else "checks.json").write_text(json.dumps(checks, indent=2)+"\n")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv)>1 else "original")
