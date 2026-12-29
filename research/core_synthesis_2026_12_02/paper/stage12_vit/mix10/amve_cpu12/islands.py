"""CPU12. One anonymous image, original anchors first, then long maps only."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
OLD = HERE.parent/"amve_cpu11"
sys.path.insert(0, str(OLD))
import vision as vi
from vision import np, rules, ten, REF, prev, pack, digest, atomic, uniform_filter1d as smooth

POS, B, E, WIDTH, BLOCK, RELEASE, AREA, PARENT, CLEAN, CUT = range(10)
FIELDS = 10


def valleys(y, ridge, span):
    # Two separate 19-column wings, centres at +/- 15. Keep one cut per run.
    fine = smooth(y, span)
    flank = np.minimum(ridge[:-30], ridge[30:])
    floor = fine[15:-15]
    low = (flank >= 2.8) & (floor < .50*flank) & (flank-floor >= 2.35)
    ids = np.flatnonzero(low)+15
    if not ids.size:
        return ids
    return np.array([g[fine[g].argmin()] for g in np.split(ids, np.flatnonzero(np.diff(ids)>1)+1)])


def scan(y, pts, k):
    n = y.shape[1]
    legal = ten.allowed(n, (pts, k))[1]
    z = np.clip((y-REF[0])/REF[1], 0, 12)
    coarse = np.minimum(z[0], z[1]) if n >= 2640 else z[0]
    bank = np.maximum(ten.sustained(coarse), ten.sustained(z[2]))[legal-30]
    noise = float(np.median(ten.texture(y)))
    light = y.mean(0)
    ridge = smooth(light, 19)
    gaps = [np.zeros(0, int), valleys(light, ridge, 3), valleys(light, ridge, 7)]
    raw = np.zeros((15, FIELDS))
    raw[:, POS] = -1
    cache = {}

    def span(c, cuts, l, r):
        # Cuts are boundaries, never new locations. Keep the 61-column support.
        j = cuts.searchsorted(c)
        if j:
            l = max(l, min(c-30, int(cuts[j-1])+1))
        if j < len(cuts):
            r = min(r, max(c+31, int(cuts[j])))
        return l, r

    def area(score, l, r):
        h = light[l+6:r-6].mean()
        flanks = []
        if l >= 31:
            flanks.append(light[max(0,l-125):l-7].mean())
        if r <= n-31:
            flanks.append(light[r+7:min(n,r+125)].mean())
        edge = h-np.mean(flanks) if flanks else h
        bonus = .8*np.log2(min(16, max(1, (r-l)/61)))
        a = .3*score+.4*edge+bonus
        # Exploratory cap on the width bonus and correction for visual gain.
        clean = (.3*score+.4*edge)/np.clip(noise, 1., 1.55)+min(bonus, 2.4)
        return edge, round(float(a), 8), round(float(clean), 8)

    def blocked(l, r):
        return any(l-4 <= p < r+4 for p in pts)

    for g, cuts in enumerate(gaps):
        if g and not cuts.size:
            raw[g*5:g*5+5] = raw[:5]
            continue
        avail = bank.copy()
        for j in range(5):
            idx = avail.argmax()
            if avail[idx] < 0:
                break
            c = int(legal[idx])
            if c not in cache:
                score = round(float(avail[idx]), 8)
                cutoff = max(1.1, .43*float(ridge[c]))
                l, r = c-30, c+31
                if ridge[c] >= cutoff:
                    left = np.flatnonzero(ridge[:c]<cutoff)
                    right = np.flatnonzero(ridge[c:]<cutoff)
                    l = min(l, int(left[-1]+1) if left.size else 0)
                    r = max(r, c+int(right[0]) if right.size else n)
                cache[c] = score, l, r, area(score, l, r)
            score, a, b, info = cache[c]
            l, r = span(c, cuts, a, b)
            change = (l,r) != (a,b)
            edge, value, clean = area(score,l,r) if change else info
            raw[5*g+j] = [c,score,edge,r-l,blocked(l,r),blocked(*span(c,gaps[1],a,b)),
                          value,info[1],clean,change]
            avail[(legal>=min(c-60,l)) & (legal<max(c+61,r))] = -1
    assert np.isin(raw[raw[:,POS]>=0,POS], legal).all()
    return int(np.searchsorted([1.15,1.45],noise)), raw


def extract(x, check=False):
    mu, s = rules.location(x)
    legacy = rules.route((x-mu)/s)
    pts = rules.choose(legacy)
    k = int(legacy[0].max()>=3.5)
    noise, raw = scan(x[4:], pts, k)
    header = [x.shape[1], noise, k, len(pts), *(pts+[-1]*(2-len(pts)))]
    if check:
        h, old = vi.candidate(x, True)
        assert h == header and np.array_equal(old[:5,0],raw[:5,POS])
        ok = raw[:5,POS]>=0
        assert np.array_equal(old[:5][ok][:,[1,6,7,9]],raw[:5][ok][:,[B,E,WIDTH,BLOCK]])
        assert np.array_equal(raw[:5,AREA][ok], np.round(.3*old[:5,1][ok]+.4*old[:5,6][ok]
                              +.8*np.log2(np.clip(old[:5,7][ok]/61,1,16)),8))
    return header, raw
