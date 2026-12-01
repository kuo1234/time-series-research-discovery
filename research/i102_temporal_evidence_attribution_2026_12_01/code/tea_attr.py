"""tea_attr.py -- Phase 1 attribution tables (PROTOCOL.md section 2, A-E) from the tea_run factorial.

usage: python tea_attr.py <factorial_dir> <p1_meta_dir> <out_dir>
Writes rows.csv.gz (one row per base x condition x arm x analysis x region x quantity) and summary CSVs.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STARTS = np.arange(0, 1201, 60)
WIN, T = 240, 1440
ARMS = ("LMP_OEWK", "LMP_M0", "BASE_P", "TILE_P", "JOINT_P")
BINS = (("H1", 8, 60), ("H2", 60, 120), ("H3", 120, 240), ("FAR", 240, 10 ** 9))
HALO = ("H1", "H2", "H3")
FAR_ALPHA = 0.01
COVER = np.zeros((len(STARTS), T), bool)
for _i, _s in enumerate(STARTS):
    COVER[_i, _s:_s + WIN] = True


def partner(cond):
    p = cond.split("|")
    return "N0" if p[0] == "S" else (f"W|{p[1]}" if p[0] == "WS" else None)


def stitch(v):
    out, cnt = np.zeros(T), np.zeros(T)
    for i, s in enumerate(STARTS):
        out[s:s + WIN] += v[i]
        cnt[s:s + WIN] += 1
    return out / cnt


def to_time(v):
    """[21,240] -> [21,T] with NaN where view i does not cover t"""
    out = np.full((len(STARTS), T), np.nan)
    for i, s in enumerate(STARTS):
        out[i, s:s + WIN] = v[i]
    return out


def spans(labels, cls):
    return [(e["start"], e["end"]) for e in labels["events"] if e["cls"] == cls]


def dist_to(span):
    t = np.arange(T)
    a, b = span
    return np.maximum(np.maximum(a - t, t - (b - 1)), 0)


def region_masks(labels):
    s = spans(labels, "strong")[0]
    d = dist_to(s)
    excl = np.zeros(T, bool)
    for a, b in spans(labels, "weak"):
        excl[max(0, a - 8):b + 8] = True
    m = {name: (d > lo) & (d <= hi) & ~excl for name, lo, hi in BINS}
    m["HALO"] = m["H1"] | m["H2"] | m["H3"]
    w = np.zeros(T, bool)
    for a, b in spans(labels, "weak"):
        w[a:b] = True
    m["WEAK"] = w
    e = np.array([(s[0] < st + WIN) and (s[1] > st) for st in STARTS])   # view intersects the strong span
    return m, e


class Base:
    def __init__(self, fdir, mdir, name):
        self.name = name
        self.z = np.load(Path(fdir) / f"{name}.npz")
        self.meta = json.loads((Path(mdir) / f"{name}.json").read_text())
        self.norm = {}

    def v(self, tag, rule, arm, cond):
        return self.z[f"{tag}|{rule}|{arm}|{cond}"].astype(np.float64)

    def s(self, tag, rule, arm, cond):
        return stitch(self.v(tag, rule, arm, cond))

    def scale(self, rule, arm):
        k = (rule, arm)
        if k not in self.norm:
            n0 = self.s("self", rule, arm, "N0")
            q1, med, q3 = np.quantile(n0, [0.25, 0.5, 0.75])
            self.norm[k] = (med, q3 - q1)
        return self.norm[k]


def lobo_tau(bases, rule, arm, held):
    from_others = [b.s("self", rule, arm, c) for b in bases if b.name != held for c in ("N0", "N1")]
    v = np.sort(np.concatenate(from_others))[::-1]
    return float(v[int(np.floor(FAR_ALPHA * len(v)))])


def analyse(bases):
    rows = []
    for b in bases:
        conds = [c for c in b.meta if partner(c)]
        for arm in ARMS:
            med, iqr = b.scale("OEWK", arm)
            tau = lobo_tau(bases, "OEWK", arm, b.name)
            for c in conds:
                p = partner(c)
                masks, E = region_masks(b.meta[c]["labels"])
                ident = dict(base=b.name, cond=c, kind=c.split("|")[0], strong=c.split("|")[-2], pos=c.split("|")[-1],
                             arm=arm)

                def put(analysis, region, quantity, value):
                    rows.append(dict(**ident, analysis=analysis, region=region, quantity=quantity, value=float(value)))

                s_cc, s_pp = b.s("self", "OEWK", arm, c), b.s("self", "OEWK", arm, p)
                s_cp, s_pc = b.s("xq", "OEWK", arm, c), b.s("xr", "OEWK", arm, c)
                tot, Q, R = (s_cc - s_pp) / iqr, (s_cp - s_pp) / iqr, (s_pc - s_pp) / iqr
                for reg in ("H1", "H2", "H3", "FAR", "HALO", "WEAK"):
                    m = masks[reg]
                    if not m.any():
                        continue
                    for qn, arr in (("tot", tot), ("Q", Q), ("R", R), ("I", tot - Q - R)):
                        put("A", reg, qn, arr[m].mean())
                    put("A", reg, "level_c", ((s_cc - med) / iqr)[m].mean())
                    put("A", reg, "level_p", ((s_pp - med) / iqr)[m].mean())
                # B: within-time contrast, reference fixed at partner (and, as a check, at c)
                for tag, (qa, qb) in (("B", (("xq", c), ("self", p))), ("Bc", (("self", c), ("xr", c)))):
                    dlt = to_time((b.v(qa[0], "OEWK", arm, qa[1]) - b.v(qb[0], "OEWK", arm, qb[1])) / iqr)
                    dE = np.where(E[:, None] & COVER, dlt, np.nan)
                    dN = np.where(~E[:, None] & COVER, dlt, np.nan)
                    with np.errstate(all="ignore"):
                        mE, mN = np.nanmean(dE, 0), np.nanmean(dN, 0)
                    both = np.isfinite(mE) & np.isfinite(mN)
                    for reg in ("H1", "H2", "H3", "HALO", "FAR", "WEAK"):
                        m = masks[reg]
                        if (m & both).any():
                            put(tag, reg, "C", (mE - mN)[m & both].mean())
                            put(tag, reg, "dE", mE[m & both].mean())
                            put(tag, reg, "dN", mN[m & both].mean())
                            put(tag, reg, "n_both", (m & both).sum())
                        if (m & np.isfinite(mN) & ~np.isfinite(mE)).any():
                            put(tag, reg, "dN_only", mN[m & np.isfinite(mN) & ~np.isfinite(mE)].mean())
                        if (m & np.isfinite(mE) & ~np.isfinite(mN)).any():
                            put(tag, reg, "dE_only", mE[m & np.isfinite(mE) & ~np.isfinite(mN)].mean())
                # B2: renderer-consistent difference-in-differences inside each self-scored series
                #     [mean_E v - mean_NE v](t) in c  minus the same contrast (same views, same t) in the partner.
                for rule in (("OEWK", "ALLJ") if arm != "LMP_M0" else ("OEWK",)):
                    _, iq = b.scale(rule, arm)
                    contrast = {}
                    for nm, cc in (("c", c), ("p", p)):
                        vt = to_time(b.v("self", rule, arm, cc) / iq)
                        with np.errstate(all="ignore"):
                            contrast[nm] = (np.nanmean(np.where(E[:, None] & COVER, vt, np.nan), 0)
                                            - np.nanmean(np.where(~E[:, None] & COVER, vt, np.nan), 0))
                    did = contrast["c"] - contrast["p"]
                    for reg in ("H1", "H2", "H3", "HALO", "WEAK"):
                        m = masks[reg] & np.isfinite(did)
                        if m.any():
                            put("B2", reg, f"DiD_{rule}", did[m].mean())
                            put("B2", reg, f"Cc_{rule}", contrast["c"][m].mean())
                            put("B2", reg, f"Cp_{rule}", contrast["p"][m].mean())
                # P: per-window profile of v_c - v_p by distance to the strong span, E vs NE views (normal pixels only)
                dvt = to_time((b.v("self", "OEWK", arm, c) - b.v("self", "OEWK", arm, p)) / iqr)
                dist = dist_to(spans(b.meta[c]["labels"], "strong")[0])
                okpix = masks["H1"] | masks["H2"] | masks["H3"] | masks["FAR"]
                for lo, hi in ((8, 32), (32, 64), (64, 128), (128, 240), (240, 10 ** 9)):
                    m = okpix & (dist > lo) & (dist <= hi)
                    for nm, sel in (("E", E), ("NE", ~E)):
                        x = dvt[sel][:, m]
                        x = x[np.isfinite(x)]
                        if x.size:
                            put("P", f"d{lo}-{hi}", f"dv_{nm}", x.mean())
                # C: matching rule (ALLJ) -- same tokens
                if arm != "LMP_M0":
                    _, iqrA = b.scale("ALLJ", arm)
                    totA = (b.s("self", "ALLJ", arm, c) - b.s("self", "ALLJ", arm, p)) / iqrA
                    for reg in ("H1", "H2", "H3", "HALO", "FAR", "WEAK"):
                        if masks[reg].any():
                            put("C", reg, "tot_ALLJ", totA[masks[reg]].mean())
                # D: readout of halo exceedances at the LOBO tau (raw scores)
                vc = to_time(b.v("self", "OEWK", arm, c))
                vp = to_time(b.v("self", "OEWK", arm, p))
                with np.errstate(all="ignore"):
                    ne_mean = np.nanmean(np.where(~E[:, None] & COVER, vc, np.nan), 0)
                    all_over = np.all(np.where(COVER, vc > tau, True), 0)
                    any_over = np.any(np.where(COVER, vc > tau, False), 0)
                exc_c, exc_p = s_cc > tau, s_pp > tau
                for reg in ("H1", "H2", "H3", "HALO", "FAR"):
                    m = masks[reg]
                    put("D", reg, "far_c", exc_c[m].mean())
                    put("D", reg, "far_p", exc_p[m].mean())
                    put("D", reg, "added", exc_c[m].mean() - exc_p[m].mean())
                    put("D", reg, "n_pts", m.sum())
                    x = m & exc_c
                    if x.any():
                        put("D", reg, "frac_all_views_over", all_over[x].mean())
                        has_ne = x & np.isfinite(ne_mean)
                        put("D", reg, "frac_has_NE_view", has_ne.sum() / x.sum())
                        if has_ne.any():
                            put("D", reg, "frac_NE_mean_below", (ne_mean[has_ne] <= tau).mean())
                    put("D", reg, "far_any_view", any_over[m].mean())
                # E: weak event hit / local contrast (WS only)
                if c.startswith("WS"):
                    (a, bb), = spans(b.meta[c]["labels"], "weak")
                    for nm, s_ in (("c", s_cc), ("p", s_pp), ("cp", s_cp), ("pc", s_pc)):
                        put("E", "WEAK", f"hit_{nm}", float(s_[max(0, a - 8):bb + 8].max() > tau))
                        put("E", "WEAK", f"peak_{nm}", (s_[max(0, a - 8):bb + 8].max() - med) / iqr)
                        ring = np.zeros(T, bool)
                        ring[max(0, a - 64):a - 16] = True
                        ring[bb + 16:bb + 64] = True
                        put("E", "WEAK", f"contrast_{nm}", (s_[max(0, a - 8):bb + 8].max() - np.median(s_[ring])) / iqr)
    return pd.DataFrame(rows)


def main():
    fdir, mdir, out = (Path(x) for x in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in fdir.glob("*.npz") if ".pending" not in p.name)
    bases = [Base(fdir, mdir, n) for n in names]
    df = analyse(bases)
    df.to_csv(out / "rows.csv.gz", index=False)
    print(len(df), "rows", len(bases), "bases")


if __name__ == "__main__":
    main()
