"""Synthetic mechanistic probe only. No real input loader. Queries pre-specified by design."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
from seal15 import HERE, check, save, code
from boxes15 import prepare, query

OLD = HERE.parent/"night14_plan"
check(OLD/"gpu14.py", "d384a556846762a3afa6c1e3ef9ee90537bf563670fa961382a63101163808b6")
check(OLD/"deps14.py", "ebdf2f96f6cbb031492c766e076782360c38a551f2e58d8ae43bb4c0f22e25c9")
sys.path.insert(0, str(OLD))
from gpu14 import setup, PINS


def panel(seed, sign):
    rng = np.random.default_rng(seed)
    t = np.arange(5760)
    p = 48*60+int(rng.integers(0, 60))
    phase = rng.uniform(0, 2*np.pi)
    noise = rng.normal(0, rng.uniform(.0005, .006), len(t))
    amp = sign*rng.uniform(.24, .32)
    for period in (60, 83):
        b = .5+.065*np.sin(phase+2*np.pi*t/period)+.018*np.cos(8*np.pi*t/period)+noise
        single = t == p
        regular = (t-p) % 120 == 0
        drift = (t-p) % 83 == 0
        late = regular & (t >= 1920)
        step = abs(t-p) <= 40
        cases = dict(noise=(0., None), single=(single, single), regular=(regular, regular),
                     late=(late, late), period83=(drift, drift),
                     changed=(.5*regular+.5*single, regular),
                     pair=(single | (t == p+2), single | (t == p+2)),
                     seam=(.50*((t >= p) & (t < p+30)), None),
                     background=(.4*(abs(t-p)<30), None),
                     step=(.55*step, None), mixed=(.45*step+.55*single, single))
        for name,(delta, copies) in cases.items():
            z = b+amp*delta
            if z.min() < 0 or z.max() > 1:
                raise ValueError("range")
            yield period, name, z, p, copies


def probe(eng, encode, z, p):
    import torch
    st = np.arange(0, len(z)-59, 60)
    parts = []
    if len(st) % 8:
        raise ValueError("fixed batch")
    for i in range(0, len(st), 8):
        grid = st[i:i+8, None]+np.arange(60)
        pixels = eng.raster(torch.as_tensor(z[grid].astype("f"), device="cuda"))
        four = encode(pixels)[0]  # normalized patches: [8,15 rows,15 columns,896]
        u = torch.nn.functional.normalize(four.mean(1).reshape(8, -1), dim=-1)
        parts.append(u.half().cpu().numpy())
    bank = prepare(st, np.concatenate(parts), len(z))
    return st, query(st, bank, len(z), p, [])


def visibility(st, p, mask, decision):
    # Scorer only, after decision. Ground-truth support never enters retrieval.
    if mask is None or decision["reason"] != "matched":
        return None
    col = decision["col"]
    def seen(row, h):
        pos = int(st[row["j"]])+4*(col+h)
        if pos <= p < pos+4:
            raise ValueError("self match")
        return bool(mask[pos:pos+4].any())
    return {name:[seen(r, r["h"] if shift else 0) for r in decision["plan"]]
            for name,shift in (("CROSS", True), ("SAME", False))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("panel", choices=("smoke", "dev", "holdout"))
    a = ap.parse_args()
    os.umask(0o077)
    seeds = dict(smoke=[15000], dev=list(range(15001,15009)),
                 holdout=list(range(15101,15121)))[a.panel]
    a.out.mkdir(parents=True)
    print("FREEZE", save(a.out/"freeze.json", dict(code=code(), pins=PINS, seeds=seeds)), flush=True)
    import torch
    engine, encode = setup(a.engine, a.weights, "cuda")
    jobs = [(seed,s) for seed in seeds for s in (-1, 1)]
    images = 0
    with torch.inference_mode():
        for rev in (False, True):
            for seed, sign in (reversed(jobs) if rev else jobs):
                cases = list(panel(seed, sign))
                for period, name, z, p, copies in (reversed(cases) if rev else cases):
                    st, result = probe(engine, encode, z, p)
                    images += len(st)
                    obj = dict(seed=seed, sign=sign, period=period, case=name, result=result,
                               visible=visibility(st, p, copies, result))
                    path = a.out/f"{seed}_{sign}_{period}_{name}.json"
                    if rev:
                        from seal15 import encode as dump
                        if path.read_bytes() != dump(obj):
                            raise ValueError("reversed replay differs")
                    else:
                        save(path, obj)
    from seal15 import sha
    print("GPU", save(a.out/"sealed.json", dict(images=images, peak=torch.cuda.max_memory_allocated(),
          files={p.name:sha(p) for p in a.out.glob("*.json")})), "IMAGES_BOTH", images)


if __name__ == "__main__":
    main()
