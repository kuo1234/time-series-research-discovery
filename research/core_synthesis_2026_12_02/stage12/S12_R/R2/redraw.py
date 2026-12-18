"""Use SHORT unmodified, adapting only cohort, paths and machine limits."""
import csv
import json
import os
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


def run():
    import encode_s7_tokens as enc
    period = Path.cwd().parent/"S12_PERIOD"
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
    for tag, ids in [("pilot", pilot), ("full", [s for s in rows if not rows[s]["E"]])]:
        subset = {s: rows[s] for s in ids}
        cpu.read_pool = lambda *_: (subset, subset)
        short.run(SimpleNamespace(work=Path(tag), stats=Path(tag+".csv"), smoke=False,
                                  fuse_series=None, period_series=None, summary=Path(tag+".json")))
        if tag == "pilot":
            checks = []
            for s in pilot:
                for arm, _, _ in short.FAMILIES:
                    a, b = [cpu.gpu_branch(Path(p), s, L.key(s), arm, rows[s]["T"])[0]
                            for p in ("points", "pilot/points")]
                    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
                    error = float(np.nanmax(abs(a-b)))
                    checks.append(dict(id=s, arm=arm, T=len(a), max_abs=error,
                                       different=int(np.sum((a != b) & np.isfinite(a)))))
                    print(checks[-1])
                    assert error <= .001
            Path("checks.json").write_text(json.dumps(checks, indent=2)+"\n")


if __name__ == "__main__":
    run()
