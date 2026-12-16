"""Build series.csv, results.json and REPORT.md from the collected lab outputs (CPU).

Inputs in this folder: arms.json, check.json, priors.json (from lab, see collect.sh);
plus ../S12_PERIOD/series.csv (group, half, stratum) and ../S12_PROBES/P2.csv.
Refuses to run if the corner reproduction gate (check.json) failed.
"""
import csv
import json
import math

import reproduce_tables as T

HERE = T.HERE


def p2_group(v):
    if v is None:
        return ""
    return "0%" if v == 0 else "(0,10%]" if v <= .1 else ">10%"


def build_rows():
    arms = json.loads((HERE/"arms.json").read_text())
    period = {r["id"]: r for r in csv.DictReader((HERE.parent/"S12_PERIOD"/"series.csv").open())}
    p2 = {}
    for r in csv.DictReader((HERE.parent/"S12_PROBES"/"P2.csv").open()):
        if r["band"] == "0":
            v = float(r["normal"]) if r["normal"] not in ("", "nan") else None
            p2[r["id"]] = v if v is None or math.isfinite(v) else None
    assert set(arms) == set(period) and len(arms) == 559
    rows = []
    for sid in sorted(arms):
        a, p = arms[sid], period[sid]
        row = dict(id=sid, group_id=p["group_id"], half=p["half"], stratum=p["stratum"],
                   T=p["T"], train_end=p["train_end"], status=a["status"],
                   first=a.get("first", ""), alpha=a.get("alpha", ""),
                   p2_normal_outside=p2.get(sid, ""), p2_group=p2_group(p2.get(sid)))
        for arm in T.ARMS:
            for m in T.METRICS:
                v = a.get(arm, {}).get(m) if a["status"] == "ok" else None
                row[f"{arm}_{m}"] = "" if v is None else repr(float(v))
        rows.append(row)
    with (HERE/"series.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return T.load_rows()


def decide(res):
    allv = res["all"]
    out = {}
    out["main_sources"] = [f for f in "NCR" if allv[f"main {f}"]["VUS-PR"]["estimate"] <= -.05]
    fixes = {}
    for fix in ("F1", "F1L", "F2"):
        e = allv[f"{fix} − ppp"]["VUS-PR"]["estimate"]
        d, vl = (res[h][f"{fix} − ppp"]["VUS-PR"]["estimate"] for h in ("dev", "validation"))
        fixes[fix] = dict(delta=e, dev=d, validation=vl,
                          adopt=bool(e >= .10 and d * vl > 0 and (d > 0) == (e > 0)))
    out["fixes"] = fixes
    out["label"] = ("FIX_WORTH_ONLINE" if any(f["adopt"] for f in fixes.values())
                    else "NO_CHEAP_FIX")
    return out


def gate(check):
    """PX-A1 (616984e): ppp <= 1e-9 vs FIX240-PREF; fff bit-identical to P1 OFF (A6000).
    The fff vs FIX240 (S7 B0, other host) difference is disclosed as gate_deviation."""
    if not check["pass"]:
        raise SystemExit("PX-A1 corner gate failed — stop and report")
    return check["gate_deviation"]


def main():
    check = json.loads((HERE/"check.json").read_text())
    deviation = gate(check)
    rows = build_rows()
    res, p2 = T.tables(rows)
    dec = decide(res)
    priors = json.loads((HERE/"priors.json").read_text())
    counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "insufficient", "no_event")}
    out = dict(seed=T.SEED, replicates=T.REPS, counts=counts, check=check, priors=priors,
               gate_deviation=deviation,
               decisions=dec, comparisons=res, p2_groups=p2)
    (HERE/"results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False,
                                                allow_nan=False)+"\n")
    write_report(rows, res, p2, dec, check, counts)


def fmt(m):
    return T.fmt(m)


def write_report(rows, res, p2, dec, check, counts):
    a = res["all"]
    v = lambda c, s="all", m="VUS-PR": res[s][c][m]
    lines = ["# S12-PREFIX｜前綴代價 −.207 的 2×2×2 拆解與兩個免訓練修正", ""]
    lines += [f"預登記 `PREREG_S12_PREFIX.md`（c19f254），已曝光 DEV、探索性。共同名單 {counts['ok']} 條"
              f"（八格＋F1／F2 都可評分）；前綴合法參考不足 {counts['insufficient']}、測試段無事件 "
              f"{counts['no_event']}。組等權、組級 bootstrap 10,000 次、seed {T.SEED}。", ""]
    lines += ["## 核對（§2）", "",
              f"【事實】fff 對 S12-PERIOD FIX240：{check['fff']['n']} 條，VUS-PR 最大差 "
              f"{check['fff']['max']:.3g}（> 1e-9：{check['fff']['over_tol']} 條）；ppp 對 FIX240-PREF："
              f"{check['ppp']['n']} 條，最大差 {check['ppp']['max']:.3g}（> 1e-9：{check['ppp']['over_tol']} 條）。",
              ""]
    lines += ["## 主效應與交互作用（VUS-PR；pref − full）", "",
              "對比 | 條/組 | VUS-PR | AUC-PR | 1% 事件召回", "---|---|---|---|---"]
    for c in [f"main {f}" for f in "NCR"] + [f"interaction {x}" for x in ("N×C", "N×R", "C×R", "N×C×R")] \
            + ["gap ppp − fff"]:
        m = a[c]
        lines.append(f"{c} | {m['VUS-PR']['n']}/{m['VUS-PR']['groups']} | " +
                     " | ".join(fmt(m[k]) for k in T.METRICS))
    lines += ["", "主效應＝另外兩因子四種組合等權平均的 pref − full；二因子交互作用＝"
              "（第一因子在第二因子 pref 時的效應 − 在 full 時的效應），對第三因子平均；三因子＝"
              "N×C 在 R=pref 減 R=full。", ""]
    lines += ["## 三條路徑（每一步的差）", "", "路徑 | 步驟 | VUS-PR", "---|---|---"]
    for name, seq in T.PATHS.items():
        for x, y in zip(seq, seq[1:]):
            lines.append(f"{name} | {x}→{y} | {fmt(v(f'path {name}: {x}→{y}'))}")
    lines += ["", "## 八格與修正的絕對分數（組等權平均 VUS-PR）", "",
              "臂 | all | dev | validation | UCR | TSB-MULTI | TSB-SINGLE", "---|---|---|---|---|---|---"]
    for arm in T.ARMS:
        lines.append(f"{arm} | " + " | ".join(
            f"{res[s][f'level {arm}']['VUS-PR']['estimate']:.4f}"
            for s in ("all", "dev", "validation", "UCR", "TSB-MULTI", "TSB-SINGLE")))
    lines += ["", "格名依序為 N、C、R，f = full、p = pref。", "",
              "## 依測試段正常點超出前綴範圍的比例（S12-PROBES P2，0% 放寬）", "",
              "組 | 條/組 | N 主效應 | C 主效應 | R 主效應 | ppp − fff", "---|---|---|---|---|---"]
    for g, t in p2.items():
        m = t["main N"]["VUS-PR"]
        lines.append(f"{g} | {m['n']}/{m['groups']} | " + " | ".join(
            fmt(t[c]["VUS-PR"]) for c in ("main N", "main C", "main R", "gap ppp − fff")))
    lines += ["", "## 修正（基準 ppp）", "",
              "比較 | all | dev | validation | UCR | TSB-MULTI | TSB-SINGLE", "---|---|---|---|---|---|---"]
    for fix in ("F1", "F1L", "F2"):
        for base in ("ppp", "fff"):
            c = f"{fix} − {base}"
            lines.append(f"{c} | " + " | ".join(
                fmt(v(c, s)) for s in ("all", "dev", "validation", "UCR", "TSB-MULTI", "TSB-SINGLE")))
    lines += ["", "AUC-PR 與 1% 事件召回、兩半×分層的所有對比見 `results.json`；"
              "`reproduce_tables.py --check` 由 `series.csv` 重算全部表格。", ""]
    lines += ["## 兩半分報（VUS-PR）", "", "對比 | dev | validation", "---|---|---"]
    for c in [f"main {f}" for f in "NCR"] + ["gap ppp − fff", "F1 − ppp", "F1L − ppp", "F2 − ppp"]:
        lines.append(f"{c} | {fmt(v(c, 'dev'))} | {fmt(v(c, 'validation'))}")
    lines += ["", "## 判讀（§5，寫於結果之前的規則）", ""]
    src = dec["main_sources"]
    lines.append("【事實】平均效應 ≤ −.05 的因子：" + ("、".join(src) if src else "無") + "。")
    for fix, d in dec["fixes"].items():
        lines.append(f"【事實】{fix} − ppp = {d['delta']:+.4f}（dev {d['dev']:+.4f}、validation "
                     f"{d['validation']:+.4f}）→ {'達' if d['adopt'] else '未達'}「≥ +.10 且兩半同向」。")
    lines.append(f"判定：{dec['label']}。")
    lines += ["", "<!-- INTERPRETATION -->", "", (HERE/"METHOD.md").read_text()]
    (HERE/"REPORT.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
