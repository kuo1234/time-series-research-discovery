"""Independent G2 controls; never pass the synthetic fault mask into selection."""
from pathlib import Path
import hashlib
import sys
import time

from launch import SEEDS, gpu15, save, utc, sha
from audit import veto, ST, interval, rate
import boxes15
import numpy as np

SHIFTS = (0, -1, 1, -2, 2, -3, 3)
EDITS = ("self", "center", "offset")
PIVOT = 48


def select(v, groups, adjacent):
    """Read two four-column flanks. Retain unconstrained matches before abstention."""
    q = [v[PIVOT+delta, a:a+4] for delta, a in zip((-1, 1) if adjacent else (0, 0), (3, 8))]
    top, qualified, shifts = {}, {}, {}
    assert min(map(len, groups)) >= 4 and (np.linalg.norm(v, axis=2) > .5).all()
    for group in groups:
        sides = []
        for side, a in enumerate((3, 8)):
            js = np.array(group) + ((2*side-1) if adjacent else 0)
            sides.append([1.-np.einsum("ij,kij->k", q[side], v[js, a+h:a+h+4])/4 for h in SHIFTS])
        d = np.clip(np.asarray(sides).transpose(2, 0, 1), 0., 2.)
        best = d.max(1).argmin(1)
        cost = d[np.arange(len(group)), :, best]
        shifts.update({j: SHIFTS[h] for j, h in zip(group, best)})
        gap = np.diff(np.sort(d, axis=2)[:, :, :2], axis=2)
        agree = (d.argmin(2) == best[:, None]).all(1) & (gap > 1e-8).all((1, 2))
        valid = agree & (cost <= np.median(cost, axis=0)).all(1)
        order = np.argsort(cost.max(1), kind="stable")
        for dest, ix in ((top, order), (qualified, order[valid[order]])):
            dest.update({group[k]: shifts[group[k]] for k in ix[:2]})
    return dict(left=q[0].copy(), right=q[1].copy(), shifts=shifts, top=top,
                qualified=qualified if len(qualified) == 6 else {})


def compare(a, b):
    def distance(k):
        # Unit-vector identity avoids positive cancellation noise on identical vectors.
        return float(np.mean(np.square(a[k]-b[k]).sum(1))*.5)
    def same(k):
        both = a[k].keys() & b[k].keys()
        return len(both), sum(a[k][j] != b[k][j] for j in both)
    pool, flips = same("shifts")
    common, top_flips = same("top")
    overlap, legal_flips = same("qualified")
    return dict(left=distance("left"), right=distance("right"), donors=pool, flips=flips,
                common=common, top_flips=top_flips, overlap=overlap, legal_flips=legal_flips,
                before=bool(a["qualified"]), after=bool(b["qualified"]),
                both=bool(a["qualified"] and b["qualified"]), first_flip=next(iter(a["top"])) !=
                next(iter(b["top"])))


def digest(x):
    return hashlib.sha256(x.cpu().numpy().tobytes()).digest()


def bank(images, encode):
    import torch
    result = []
    for chunk in images.split(8):
        four = encode(chunk)[0]
        u = torch.nn.functional.normalize(four.mean(1).reshape(8, -1), dim=-1)
        result.append(u.half().cpu().numpy())
    return np.concatenate(result)


def synthetic(seed, sign):
    for bg in (60, 83):
        data = {name: (z, p) for period, name, z, p, _ in gpu15.panel(seed, sign) if period == bg}
        base, p = data["noise"]
        yield bg, base, p, data["single"][0][p]-base[p], data["regular"][0]


def raster(engine, z):
    import torch
    return engine.raster(torch.as_tensor(z.astype("f").reshape(-1, 60), device="cuda"))


def contamination(engine, encode, z, amp):
    groups = boxes15.candidates(ST, PIVOT, 5760, [])
    base = raster(engine, z)
    near = [PIVOT-1, PIVOT+1]
    adjacent_sha = digest(base[near])
    raw = bank(base, encode)
    refs = {}
    for name, col in (("original", 7), ("self", 7), ("center", 7), ("offset", 10)):
        if name != "original":
            changed = base.clone()
            alt = z.reshape(96, 60)[PIVOT].copy()
            if name != "self":
                alt[4*col+1] += amp
            strip = slice(16*col, 16*col+16)
            changed[PIVOT, :, strip] = raster(engine, alt)[0, :, strip]
            assert (digest(changed[PIVOT]) == digest(base[PIVOT])) == (name == "self")
            untouched = np.arange(240)//16 != col
            assert digest(changed[PIVOT, :, untouched]) == digest(base[PIVOT, :, untouched])
            assert digest(changed[near]) == adjacent_sha
            # Re-encode both complete batches containing the three query images in the same slots.
            current = raw.copy()
            current[40:56] = bank(changed[40:56], encode)
            assert np.array_equal(current[near], raw[near])
            if name == "self":
                assert np.array_equal(raw, current)
        else:
            current = raw
        v = boxes15.prepare(ST, current, 5760)
        for adjacent in (False, True):
            metrics = select(v, groups, adjacent)
            if name == "original":
                refs[adjacent] = metrics
                continue
            result = compare(refs[adjacent], metrics)
            if adjacent or name == "self":
                assert (result["left"] == result["right"] == result["flips"] == 0
                        and result["common"] == 6 and result["before"] == result["after"])
            yield dict(case=name, arm="adjacent" if adjacent else "masked", **result)


def impossible(engine, encode, z, p):
    images = raster(engine, z)
    v = boxes15.prepare(ST, bank(images, encode), len(z))
    original = digest(images)
    normal = boxes15.query(ST, v, len(z), p, [])
    # Alternate semantics on the same images: every third pulse is a fault.
    faults = (np.arange(len(z))-p) % 360 == 0
    assert faults[p] and faults.sum() > 1 and digest(images) == original
    other = boxes15.query(ST, v.copy(), len(z), p, [])
    assert normal == other and veto(normal) == veto(other)
    return dict(matched=normal["reason"] == "matched", dropped=veto(normal),
                flank_pairs=2*normal["flank_pairs"], central_pairs=60*bool(normal["plan"]))


def run(engine, weights, out):
    import torch
    out.mkdir()
    freeze = save(out/"freeze.json", dict(seeds=SEEDS["g2"], code=sha(Path(__file__))))
    eng, encode = gpu15.setup(engine, weights, "cuda")
    with torch.inference_mode():
        bills = {}
        for kind in ("contamination", "impossible"):
            started = utc()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            rows = []
            for seed in SEEDS["g2"]:
                for sign in (-1, 1):
                    for bg, z, p, amp, regular in synthetic(seed, sign):
                        if kind == "contamination":
                            rows.extend(dict(bg=bg, **r) for r in contamination(eng, encode, z, amp))
                        else:
                            rows.append(dict(bg=bg, **impossible(eng, encode, regular, p)))
            torch.cuda.synchronize()
            bills[kind] = dict(start=started, end=utc(), seconds=time.perf_counter()-t,
                               peak_bytes=torch.cuda.max_memory_allocated(), data=save(out/(kind+".json"), rows))
    print("G2", save(out/"sealed.json", dict(freeze=freeze, bills=bills)))


def summarize(kind, rows):
    for bg in (60, 83):
        ref = [x for x in rows if x["bg"] == bg]
        base = dict(panel="G2", bg=bg, n=40)
        if kind == "impossible":
            assert len(ref) == 40
            flags = [x["dropped"] for x in ref]
            m = sum(x["matched"] for x in ref)
            yield dict(base, arm="CROSS", reference="identical", policy="impossible", status="PASS",
                       matched=m, abstain=40-m, dropped=sum(flags), fault_dropped=sum(flags),
                       replay_diff=0, matched_rate=sum(flags)/m if m else "NA", **rate(flags))
            continue
        for name in EDITS:
            for arm in ("masked", "adjacent"):
                group = [x for x in ref if x["case"] == name and x["arm"] == arm]
                assert len(group) == 40
                totals = {k: sum(r[k] for r in group) for k in group[0] if k not in ("arm", "case", "bg")}
                changed = [r["left"]+r["right"] > 0 for r in group]
                yield dict(base, arm=arm, reference="original", policy=kind, case=name, status="PASS",
                           changed=sum(changed), abstain=40-totals["after"], **totals, **rate(changed))


if __name__ == "__main__":
    assert sys.argv[4:] == ["g2"]
    run(*map(Path, sys.argv[1:4]))
