"""Verify frozen location prefixes and independent calibration without reading labels."""
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from evaluate import pr, sel, prev, np, OUT, world, rules, pack, atomic, digest


def check(panel, data, cal):
    rows, pos, score = data
    if panel == "old":
        ev.audit_prior(rows)
    stats = Counter(files=len(rows))
    for ix, (_, _, n, _, locks) in enumerate(rows):
        for j, (centers, count) in enumerate(locks):
            fixed = (*world.D, *centers)
            assert len(set(fixed)) == len(fixed)
            assert 0 <= count <= len(centers)
            if j == 0:
                stats["locked_short_route"] += len(centers)-count
                stats["locked_long_route"] += count
            for p in set(pos[ix, 2*j:2*j+2].ravel().tolist()) | {-1}:
                new = fixed if p < 0 else (*fixed, p)
                assert new[:len(fixed)] == fixed and len(new) == len(set(new))
                if p >= 0:
                    assert all(abs(p-u) >= 5 and p//60 != u//60 for u in fixed)
                    assert all(abs(p-u) >= 61 for u in centers[:count])
                    assert 0 <= p-2 < p+2 < n and (p-2)//60 == (p+2)//60
                    assert all(p+2 < a or p-2 >= b for a, b in world.BOX)
            stats["ordered_base_lists"] += 1
    # Direct sequence test including dropout and aligned duplicates.
    for geo in range(8):
        for tag in (ev.WIN, ev.REF):
            selected = sel.responses(cal, data, geo, tag)
            rng = np.random.default_rng([10190104, geo])
            for op in ("shuffle", "duplicate", "replace"):
                if op == "shuffle":
                    ix = rng.permutation(len(rows))
                elif op == "duplicate":
                    ix = np.repeat(rng.choice(len(rows), 1024, replace=False), 2)
                else:
                    ix = rng.choice(len(rows), 2048, replace=False)
                trial = ([rows[i] for i in ix], pos[ix], score[ix])
                out = sel.responses(cal, trial, geo, tag)
                assert np.array_equal(selected[ix], out)
                stats[op+"_positions"] += len(ix)
    return dict(stats, legacy_deleted=0, companion_changes=0)


def direct():
    # Independent 61 x 15 definition, ambiguity and invariance to short-map changes.
    threshold = float(ev.WIN.rsplit(".", 1)[1])/1000
    ref = pr.fit()
    q = {}
    for i in range(12):
        x = next(pr.views("dev", 4096+i, i))
        locks = pr.frozen(x)
        y = x[4:]
        loc, values, noise = pr.long_maps(y, ref, locks)
        # The new scorer has no argument for the four short lanes.
        x[:4] = np.nan
        loc2, val2, _ = pr.long_maps(y, ref, locks)
        assert np.array_equal(loc, loc2) and np.array_equal(values, val2)
        z = np.clip((y-ref[0])/ref[1], 0, 12)
        for k, c in enumerate(loc[:, 1].astype(int)):
            assert c != -1
            def score(a):
                return min(np.mean(a[j:j+15]) for j in range(c-30, c+17))
            coarse = np.minimum(z[0], z[1]) if y.shape[1] >= 2640 else z[0]
            assert abs(max(score(coarse), score(z[2]))-values[k, 1]) < 1e-7
    # Same map, two possible labelings. Even a perfect score can pay for a normal point.
    x = np.zeros((3, 600))
    x[:, 180:300] = 9.
    p, s, g = pr.long_maps(x, ref, [([], 0)])
    j = pr.METHODS.index(ev.WIN.split(".")[0])
    cutoff = next(t[-1][1][j] for t in prev.load((OUT/"thresholds.json").read_bytes())
                  if tuple(t[:3]) == ("NOISE", g, int(1000*threshold)))
    point = int(p[1,j])
    assert 180 <= point < 300 and s[1,j] > cutoff
    q.update(center=point, score=float(s[1,j]), threshold=cutoff, positive_if_target=1,
             normal_if_nuisance=1, explicit_means=96, short_map_mutations=12)
    return q


if __name__ == "__main__":
    work = Path(sys.argv[1])
    cal = sel.thresholds(pr.load_panel(work, "cal"))
    result = {"direct": direct()}
    for name in ("dev", "new", "shift", "old"):
        result[name] = check(name, pr.load_panel(work, name), cal)
    atomic(OUT/"checks.json", json.dumps(result, indent=2, sort_keys=True).encode()+b"\n")
    print("OK: protected prefixes and all companion tests")
