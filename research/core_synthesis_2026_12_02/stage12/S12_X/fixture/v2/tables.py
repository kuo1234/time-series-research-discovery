"""Archived pilot only; use evaluate.py for the formal frozen experiment.
  python tables.py           TABLES.md from results.json (standard library only)
  python tables.py --points  rebuild results.json from out/ (numpy), then TABLES.md
Thresholds come from the independent calibration role only (C for regime S,
CJ for regime J): the (floor((1-q)N)+1)-th largest pooled point in [P, T-P),
strictly greater; q=1 is the calibration maximum. Token-level thresholds are
the maximum calibration cycle score per (P, noise, method).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
LEVELS, GAP, ZONE = (.99, .999, 1.0), 8, 240
KEY = ("L12p_patch", "L12p_NN", "L12p_fixed", "L12p_roll", "L12p_perm",
       "L6p_patch", "L6p_NN", "L6p_fixed", "L6p_roll", "L6p_perm",
       "L12q_patch", "L12q_fixed", "L6q_patch", "L6q_fixed")
B0 = "L12p_patch"


def runs(mask):
    """Alert segments: exceedances merged across gaps of <= 8 points (S4 EP_GAP)."""
    import numpy as np
    ix = np.flatnonzero(mask)
    if not len(ix):
        return []
    cut = np.flatnonzero(np.diff(ix)-1 > GAP)
    return list(zip(ix[np.r_[0, cut+1]].tolist(), (ix[np.r_[cut, len(ix)-1]]+1).tolist()))


def rebuild():
    import numpy as np
    from design import series
    window, segments, thresholds = [], [], {}
    for path in sorted((HERE/"out").glob("P*_n*_manifest.json")):
        config = path.name[:-len("_manifest.json")]
        p, noise = int(config[1:4]), float(config.split("_n")[1])
        manifest = json.loads(path.read_text())
        rows = {r[0]: r for r in series(p, noise)}
        z = np.load(HERE/"out"/f"{config}.npz")
        keys = defaultdict(dict)
        for k in z.files:
            name, regime, method = k.split("|")
            keys[regime, method][name] = k
        for (regime, method), names in sorted(keys.items()):
            span = slice(p, 14*p-p)
            cal = np.concatenate([z[k][span] for n, k in names.items()
                                  if rows[n][1] == ("C" if regime == "S" else "CJ")])
            desc = np.sort(cal)[::-1]
            thr = {q: float(desc[int((1-q)*len(desc)+1e-9)]) for q in LEVELS}
            thresholds[f"{config}|{regime}|{method}"] = thr
            pool = {kind: np.concatenate([z[k][span] for n, k in names.items()
                                          if rows[n][1] == "E" and rows[n][2] == kind])
                    for kind in ("normal", "jitter")}
            for n, k in names.items():
                _, role, kind, cfg, s = rows[n]
                if role != "E":
                    continue
                # x SHA is machine-specific (last-bit float differences, see REPORT).
                assert n in manifest["series"]
                x = z[k][span]
                y = s.y[span]
                e = cfg["event_cycle"]
                if kind == "phasejump":
                    lo = hi = e*p-cfg["phase"]-p
                elif kind in ("swap", "rotation"):
                    lo, hi = s.event[0]-p, s.event[1]-p
                zone = np.zeros(len(x), bool)
                if e:
                    zone[max(0, lo-ZONE):hi+ZONE] = True
                row = dict(config=config, P=p, noise=noise, regime=regime, method=method,
                           series=n, kind=kind, seed=cfg["seed"], phase=cfg["phase"], e=e,
                           n_points=len(x))
                if kind == "swap":
                    peak = float(x[y].max())
                    row.update(peak=peak, **{f"auc_{c}": float(((v < peak).mean()+.5*(v == peak).mean()))
                                            for c, v in pool.items()})
                lv = {}
                for q in LEVELS:
                    exc = x > thr[q]
                    seg = runs(exc & ~zone)
                    d = dict(exc=float((exc & ~zone).mean()), segs=len(seg),
                             dur=[b-a for a, b in seg], free=int((~zone).sum()))
                    if e:
                        d["local"] = bool(exc[zone].any())
                    if kind == "swap":
                        hit = np.flatnonzero(exc & y)
                        d["hit"] = bool(len(hit))
                        d["lag"] = int(hit[0]-np.argmax(y)) if len(hit) else None
                    lv[str(q)] = d
                row["levels"] = lv
                window.append(row)
        seg = json.loads((HERE/"out"/f"{config}_segments.json").read_text())
        thr = defaultdict(float)
        for r in seg:
            if r["role"] == "C":
                thr[r["method"]] = max(thr[r["method"]], r["score"])
        for r in seg:
            if r["role"] == "E":
                segments.append(dict(r, config=config, P=p, noise=noise,
                                     threshold=thr[r["method"]], alarm=r["score"] > thr[r["method"]]))
    Path(HERE/"results.json").write_text(json.dumps(
        dict(window=window, segments=segments, thresholds=thresholds)))


def pct(v):
    return f"{100*mean(v):.2f}%" if v else "—"


def tables():
    data = json.loads((HERE/"results.json").read_text())
    W = data["window"]
    by = defaultdict(list)
    for r in W:
        by[r["regime"], r["method"], r["kind"]].append(r)
    methods = sorted({r["method"] for r in W}, key=lambda m: (m not in KEY, KEY.index(m) if m in KEY else 0, m))
    out = ["# S12-X fixture v2 tables (generated by tables.py)", "",
           "負例欄位：超標點占比（扣除事件局部區）、每萬點告警段數、平均／最長段長（點）。",
           "swap 命中為件數；AUC 為事件峰勝過同設定評估正常（或抖動）點的比例。",
           "Δ = 相對 B0（L12p_patch）在同門檻下救回／新漏。"]

    def burden(rows, q):
        d = [r["levels"][q] for r in rows]
        segs = sum(x["segs"] for x in d)
        free = sum(x["free"] for x in d)
        durs = [v for x in d for v in x["dur"]]
        return (pct([x["exc"] for x in d]), f"{1e4*segs/free:.2f}",
                f"{mean(durs):.0f}/{max(durs)}" if durs else "—")

    for regime in ("S", "J"):
        for q in ("0.99", "0.999", "1.0"):
            out += ["", f"## regime {regime}, 校準分位 {q}", "",
                    "method|正常 超標|正常 段/萬|正常 段長|抖動 超標|抖動 段/萬|抖動 段長|"
                    "整圈旋轉 超標|旋轉 局部告警|相位跳躍 超標|跳躍 局部告警|swap 命中|swap 區外段/萬|"
                    "AUC vs 正常|AUC vs 抖動|Δ 救回/新漏",
                    "|".join(["---"]*16)]
            for m in methods:
                g = {k: by[regime, m, k] for k in ("normal", "jitter", "rotation", "phasejump", "swap")}
                if not g["swap"]:
                    continue
                ref = {r["series"]: r["levels"][q]["hit"] for r in by[regime, B0, "swap"]}
                hits = [r["levels"][q]["hit"] for r in g["swap"]]
                gain = sum(h and not ref[r["series"]] for r, h in zip(g["swap"], hits))
                loss = sum(ref[r["series"]] and not h for r, h in zip(g["swap"], hits))
                sw = [r["levels"][q] for r in g["swap"]]
                out.append("|".join([m, *burden(g["normal"], q), *burden(g["jitter"], q),
                    pct([r["levels"][q]["exc"] for r in g["rotation"]]),
                    f"{sum(r['levels'][q]['local'] for r in g['rotation'])}/{len(g['rotation'])}",
                    pct([r["levels"][q]["exc"] for r in g["phasejump"]]),
                    f"{sum(r['levels'][q]['local'] for r in g['phasejump'])}/{len(g['phasejump'])}",
                    f"{sum(hits)}/{len(hits)}",
                    f"{1e4*sum(x['segs'] for x in sw)/sum(x['free'] for x in sw):.2f}",
                    f"{mean(r['auc_normal'] for r in g['swap']):.3f}",
                    f"{mean(r['auc_jitter'] for r in g['swap']):.3f}", f"+{gain}/−{loss}"]))
    for regime in ("S", "J"):
        out += ["", f"## swap 命中依因子（regime {regime}, 分位 0.99）", "",
                "method|" + "|".join(f"{f}={v}" for f, vs in (("P", (120, 240)), ("noise", (.03, .15, .3)),
                                                               ("e", (4, 6, 8))) for v in vs) + "|phase=0|phase≠0|seed 7000|seed 7001",
                "|".join(["---"]*15)]
        for m in methods:
            rows = by[regime, m, "swap"]
            if not rows:
                continue
            cells = []
            for test in ([lambda r, v=v: r["P"] == v for v in (120, 240)]
                         + [lambda r, v=v: abs(r["noise"]-v) < 1e-9 for v in (.03, .15, .3)]
                         + [lambda r, v=v: r["e"] == v for v in (4, 6, 8)]
                         + [lambda r: r["phase"] == 0, lambda r: r["phase"] != 0,
                            lambda r: r["seed"] == 7000, lambda r: r["seed"] == 7001]):
                sel = [r["levels"]["0.99"]["hit"] for r in rows if test(r)]
                cells.append(f"{sum(sel)}/{len(sel)}")
            out.append(m+"|"+"|".join(cells))
    out += ["", "## 抖動超標依設定（regime S, 分位 0.99）", "",
            "method|" + "|".join(f"P{p} σ{n}" for p in (120, 240) for n in (.03, .15, .3)), "|".join(["---"]*7)]
    for m in methods:
        rows = by["S", m, "jitter"]
        out.append(m+"|"+"|".join(pct([r["levels"]["0.99"]["exc"] for r in rows
                                         if r["P"] == p and abs(r["noise"]-n) < 1e-9])
                                    for p in (120, 240) for n in (.03, .15, .3)))
    S = data["segments"]
    win = {(r["series"], r["method"]): r["levels"]["0.99"]["hit"] for r in W
           if r["regime"] == "S" and r["kind"] == "swap"}
    pair = {"patch_any": "patch", "mean_NN": "NN", "mean_fixed": "fixed",
            "mean_roll": "roll", "mean_perm": "perm", "patch_same": "fixed"}
    sm = defaultdict(list)
    for r in S:
        sm[r["method"], r["kind"], r["variant"]].append(r)
    out += ["", "## token 排列對照（各段獨立編碼；門檻＝校準週期最大值）", "",
            "token 讀出|正常週期告警|抖動週期告警|BCDA 告警|BC 交換命中|AUC 交換 vs 正常週期|"
            "對應整窗讀出|整窗命中|token 中、整窗漏|token 漏、整窗中", "|".join(["---"]*10)]
    for m in sorted({r["method"] for r in S}):
        normal = sm[m, "normal", "orig"]
        swap = sm[m, "normal", "swapBC"]
        rot = sm[m, "normal", "rotBCDA"]
        ns = [r["score"] for r in normal]
        layer = m.split("_")[0]
        wm = layer + "_" + pair[m.split("_", 1)[1]]
        wh = [win.get((r["window_series"], wm)) for r in swap]
        out.append("|".join([m, pct([r["alarm"] for r in normal]),
            pct([r["alarm"] for r in sm[m, "jitter", "orig"]]),
            f"{sum(r['alarm'] for r in rot)}/{len(rot)}", f"{sum(r['alarm'] for r in swap)}/{len(swap)}",
            f"{mean(mean((v < r['score'])+.5*(v == r['score']) for v in ns) for r in swap):.3f}",
            wm, f"{sum(bool(h) for h in wh)}/{len(wh)}",
            str(sum(r["alarm"] and not h for r, h in zip(swap, wh))),
            str(sum(h and not r["alarm"] for r, h in zip(swap, wh)))]))
    (HERE/"TABLES.md").write_text("\n".join(out)+"\n")


if __name__ == "__main__":
    from evaluate import calculate, render
    if "--points" in sys.argv:
        calculate()
    render()
