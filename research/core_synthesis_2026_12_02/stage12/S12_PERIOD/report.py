import csv
import json

import numpy as np
import pandas as pd
from evaluate import ARMS, ROOT, SRC, b0, cohort, frozen, load

SEED = 202712161000
STRATA = ["UCR", "TSB-MULTI", "TSB-SINGLE"]
METRICS = ["VUS-PR", "AUC-PR", "recall"]
PAIRS = [("PERk", "FIX240"), ("PER1", "FIX240"),
         ("FIX240-PREF", "FIX240"), ("PERk-PREF", "FIX240-PREF")]


def frame():
    decisions = json.loads(frozen("switches.json"))
    meta = {r["id"]: r for r in csv.DictReader((SRC/"core/S7/inputs/dev_series_v1.csv").open())}
    rows = cohort()
    assert set(decisions) == {r["id"] for r in rows if int(r["reliable"])}
    for r in rows:
        sid = r["id"]
        m = meta[sid]
        r["stratum"] = ("UCR" if m["dataset"] == "UCR-Archive-2021" else
                        "TSB-MULTI" if int(m["event_count"]) >= 2 else "TSB-SINGLE")
        y = load(sid, "label")
        cut = int(r["train_end"])
        r["test_points"] = len(y)-cut
        r["test_events"] = len(b0._positive_intervals(y[cut:]))
        times = [t for t, _, _ in decisions.get(sid, [])]
        r["switches"] = len(times)
        r["event_switches"] = int(y[times].sum())
        r["normal_switches"] = len(times)-r["event_switches"]
    return pd.DataFrame(rows).set_index("id").replace("", np.nan).astype(
        {"PER1": float, "PERk": float, "reliable": int})


def describe(d):
    e = d[d.reliable == 1]
    return dict(n=len(d), groups=d.group_id.nunique(), reliable=len(e),
        windows={arm: dict(n=int(e[arm].count()), quantiles=e[arm].dropna().quantile(
            [0, .25, .5, .75, 1]).tolist()) for arm in ("PER1", "PERk")},
        switched=int((e.switches > 0).sum()), normal_series=int((e.normal_switches > 0).sum()),
        total=int(e.switches.sum()), normal=int(e.normal_switches.sum()),
        event=int(e.event_switches.sum()), points=int(e.test_points.sum()),
        per_10k=float(10000*e.switches.sum()/e.test_points.sum()))


def compare(d, left, right, metric):
    delta = (d[left+"_"+metric]-d[right+"_"+metric]).dropna()
    if delta.empty:
        return dict(n=0, groups=0, estimate=None, lo=None, hi=None)
    est, lo, hi, _ = b0.paired_group_bootstrap(delta.to_dict(), d.group_id.to_dict(),
                                              replicates=10000, seed=SEED)
    return dict(n=len(delta), groups=d.loc[delta.index].group_id.nunique(),
                estimate=est, lo=lo, hi=hi)


def decision(results):
    main = results["all"]["PERk − FIX240"]["VUS-PR"]
    strata = [results[s]["PERk − FIX240"]["VUS-PR"]["estimate"] for s in STRATA]
    win = main["estimate"] >= .01 and main["lo"] > 0 and min(strata) > -.02
    labels = ["PERIOD_ADVANTAGE" if win else "NO_PERIOD_ADVANTAGE"]
    if results["all"]["FIX240-PREF − FIX240"]["VUS-PR"]["estimate"] <= -.03:
        labels.append("PREFIX_PENALTY_LARGE")
    return labels


def fmt(m):
    if not m["n"]:
        return "—"
    return "{estimate:+.4f} [{lo:+.4f}, {hi:+.4f}]".format(**m)


def main():
    df = frame()
    for arm in ARMS:
        table = pd.DataFrame.from_dict(json.loads((ROOT/(arm+".json")).read_text()), orient="index")
        valid = df if arm.startswith("FIX") else df[df[arm.split("-")[0]].notna()]
        assert set(table.index) == set(valid.index)
        assert table.loc[table.status == "ok", METRICS].notna().all().all()
        df = df.join(table.add_prefix(arm+"_"))
    df.to_csv(ROOT/"series.csv")
    subsets = {"all": df, **{h: df[df.half == h] for h in ["dev", "validation"]}}
    for h, d in list(subsets.items()):
        for s in STRATA:
            subsets[s if h == "all" else h+"/"+s] = d[d.stratum == s]
    summary = {name: describe(d) for name, d in subsets.items()}
    counts = {name: {arm: d[arm+"_status"].value_counts().to_dict() for arm in ARMS}
              for name, d in subsets.items()}
    results = {name: {f"{a} − {b}": {m: compare(d, a, b, m) for m in METRICS}
                     for a, b in PAIRS} for name, d in subsets.items()}
    labels = decision(results)
    hashes = {n: (ROOT/(n+".sha256")).read_text().split()[0]
              for n in ["periods.csv", "switches.json"]}
    out = dict(seed=SEED, hashes=hashes, summary=summary, counts=counts,
               comparisons=results, decisions=labels)
    (ROOT/"results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    a = summary["all"]
    text = ["# S12-PERIOD｜PR #121 離線前置檢查", "",
            "【事實】預登記 aa35c19，已曝光 DEV。判定："+"、".join(labels)+"。",
            "主要 VUS-PR 配對差 "+fmt(results["all"]["PERk − FIX240"]["VUS-PR"])+
            "；固定窗前綴代價 "+fmt(results["all"]["FIX240-PREF − FIX240"]["VUS-PR"])+"。",
            "【推論】"+("週期窗前提有支持，仍需另驗切換效益。" if labels[0] == "PERIOD_ADVANTAGE"
                     else "未達週期窗優勢門檻，不建議按原假設投入自適應與鎖定窗比較。")+
            ("前綴落差需先處理。" if len(labels)>1 else ""), "",
            f"## 可用性與漂移\n\n【事實】可靠 {a['reliable']}/{a['n']}（{a['reliable']/a['n']:.2%}）。"]
    for arm, data in a["windows"].items():
        text.append(f"- {arm}：{data['n']} 條，W 最小／Q1／中位／Q3／最大 = "+
                    "／".join(f"{v:g}" for v in data["quantiles"]))
    for arm in ARMS[-2:]:
        c = counts["all"][arm]
        n = sum(c.values())
        text.append(f"- {arm}：參考不足 {c.get('insufficient',0)}/{n}（{c.get('insufficient',0)/n:.2%}）。")
    text += ["", "分層 | 可靠/總數 | "+" | ".join(ARMS)+" | 有切換/可靠 | 每萬點",
             "---|---|---|---|---|---|---|---|---"]
    for name, v in summary.items():
        text.append(f"{name} | {v['reliable']}/{v['n']} | "+
                    " | ".join(str(counts[name][arm].get("ok", 0)) for arm in ARMS)+
                    f" | {v['switched']}/{v['reliable']} | {v['per_10k']:.3f}")
    text += ["", "臂欄為可評分條數。測試無事件 "+str(int((df.test_events == 0).sum()))+" 條。",
             f"【事實】至少一次切換 {a['switched']/a['reliable']:.2%}；{a['points']} 點共 {a['total']} 次，"
             f"正常點 {a['normal']} 次（{a['normal_series']} 條）、事件內 {a['event']} 次。",
             "【推論】正常點切換不代表真正週期漂移，近期視窗仍可能包含事件或諧波。",
             "", "## 配對差（95% 組級 bootstrap 區間）", "",
             "樣本 | 比較 | 條/組 | VUS-PR | AUC-PR | 1% 事件召回", "---|---|---|---|---|---"]
    for name, table in results.items():
        for label, metrics in table.items():
            m = metrics["VUS-PR"]
            text.append(f"{name} | {label} | {m['n']}/{m['groups']} | "+
                        " | ".join(fmt(metrics[k]) for k in METRICS))
    text += ["", (ROOT/"METHOD.md").read_text(), "",
             *[f"- `{name}` SHA-256 `{digest}`" for name, digest in hashes.items()]]
    (ROOT/"REPORT.md").write_text("\n".join(text)+"\n")


if __name__ == "__main__":
    main()
