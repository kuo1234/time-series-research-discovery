"""A6: use the saved A5 blind plans and change only the end of T2."""
import json
import sys
from pathlib import Path
from time import process_time

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"A5"))
from round3 import ROOT, _read_h0_x30, guard, labels, replay, width
from round2_eval import metrics, estimate
from g0_ledger import _window_starts

METHODS = ("multi", "rank16", "raw16")


def peak_pool(x, pool, k):
    quota = int(.2*(len(pool)-k)+.5)
    if not quota:
        return pool.copy()
    grid = _window_starts(len(x), 240, 60)
    local = np.lib.stride_tricks.sliding_window_view(x,16).mean(axis=1)
    peaks = maximum_filter1d(local,225,origin=-112)[grid]
    means = np.lib.stride_tricks.sliding_window_view(x,240)[grid].mean(axis=1)
    contrast = rankdata(peaks)-rankdata(means)
    # Reject intersections with *all* original windows, even those later displaced.
    original = np.sort(pool)
    allowed = np.searchsorted(original,grid-239)==np.searchsorted(original,grid+240)
    added = []
    for i in np.argsort(-contrast,kind="stable"):
        if allowed[i] and contrast[i]>0:
            s = int(grid[i])
            if all(abs(s-t)>=120 for t in added):
                added.append(s)
                if len(added)==quota:
                    break
    result = pool[:len(pool)-len(added)]+added
    assert len(result)==len(pool) and result[:k]==pool[:k]
    assert np.all(np.diff(sorted(result))>=120)
    assert all(abs(s-t)>=240 for s in added for t in pool)
    return result


def select():
    base = HERE.parent/"round2"
    stores = {sid:key for key,(sid,_) in json.loads((base/"s7.json").read_text()).items()}
    plans = json.loads((HERE.parent/"A5/A5_plans.json").read_text())
    for row in plans:
        guard()
        info = {f:row[f] for f in ("series","T","group","family","crop","cohort")}
        name = info["series"]
        if info["cohort"]=="P5":
            x = _read_h0_x30(ROOT/"headroom_a1_full/scores",name,info["T"])
        else:
            x = np.load(base/"B0"/stores[name]/"B0.npy").astype(float)
        h = row["plans"]["H0"]
        pool = row["pools"]["old"]
        new = peak_pool(x,pool,len(h))
        other = replay(x,h,new,row["plans"]["NMS240"],info,True) if new!=pool else row
        choices = {"H0":h}
        counts = {}
        for src,data in (("old",row),("peak",other)):
            counts[src] = len(data["pairs"]["old"])
            for method in METHODS:
                plan = data["plans"]["old.last."+method]
                assert len(plan)==len(h) and plan[:-1]==h[:-1] and width(plan)==width(h)
                choices[src+"."+method] = plan
        yield dict(info,pools=dict(old=pool,peak=new),plans=choices,pair_counts=counts)


def evaluate(row):
    events = labels(row)
    pool = row["pools"]
    masks = {s:{i for i,(a,b) in enumerate(events) if a<s+240 and s<b}
             for s in set(pool["old"]+pool["peak"])}
    def hits(starts):
        return set().union(*(masks[s] for s in starts))
    old, peak = hits(pool["old"]), hits(pool["peak"])
    entered, displaced = peak-old, old-peak
    row.update(entered=sorted(entered),displaced=sorted(displaced),event_count=len(events),
               replaced=len(set(pool["peak"])-set(pool["old"])),outcomes={})
    h = row["plans"]["H0"]
    base = hits(h)
    row["H0_hits"] = sorted(base)
    for key,plan in row["plans"].items():
        selected = hits(plan)
        src = key.split(".")[0]
        gain, loss = selected-base, base-selected
        row["outcomes"][key] = dict(
            all=[len(events),len(base),len(gain),len(loss)], gained=sorted(gain), lost=sorted(loss),
            changed=int(plan!=h), points=width(plan), violations=int(width(plan)!=width(h)),
            pairs=row["pair_counts"].get(src,0),entered_selected=sorted(entered & selected),
            displaced_selected=sorted(displaced & selected),new_window=int(plan[-1] not in pool["old"]))


def summary(rows):
    totals = dict(replaced=sum(r["replaced"] for r in rows),changed_pools=sum(bool(r["replaced"]) for r in rows),
                  entered=sum(len(r["entered"]) for r in rows),displaced=sum(len(r["displaced"]) for r in rows))
    arms, vectors = {}, {}
    for key in rows[0]["plans"]:
        d,v = metrics(rows,key)
        for field in ("oracle","improvable","taken"):
            del d[field]
        d.update(entered=totals["entered"] if key.startswith("peak.") else 0,
                 displaced=totals["displaced"] if key.startswith("peak.") else 0,
                 new_window=sum(r["outcomes"][key]["new_window"] for r in rows))
        arms[key],vectors[key] = d,v
    for method in METHODS:
        name = "peak."+method
        control = "old."+method
        d = arms[name]
        d["vs_old_pool"] = estimate(vectors[name][g]-vectors[control][g] for g in vectors[name])
        d["plans_changed_vs_old"] = sum(r["plans"][name]!=r["plans"][control] for r in rows)
        for src in ("old","peak"):
            v = vectors[src+"."+method]
            arms[src+"."+method]["vs_multi"] = estimate(v[g]-vectors[src+".multi"][g] for g in v)
    return dict(totals,arms=arms)


def interval(d):
    return f"{d['pp']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"


def render(doc):
    text = ["# A6｜固定 T1 與 M，只替換 T2 末段","",
            "**結論：不擴池。** P5 的 rank16、raw16 各選入同一條 294_TODS 的同兩件新事件（索引 9、10），換池只提高 0.003、0.005 pp。排除 Stock 後仍是同兩件。S7 差集三種選法都未命中新進事件，反而擠掉原本選中的 3 件，換池差皆為 −0.255 pp，95% CI [−0.633, 0.000]。","",
            "**已曝光 DEV 上的比較。** rank16、raw16 是在 A5 已曝光的資料上選出；本次無獨立驗證，改選設定需另用未見資料確認。",
            "兩組 2 × 2 共用原池與峰值池、多尺度對照。相對原池，進池＝峰值池獨有事件，被擠出＝原池獨有事件；原池未改動，兩欄記 0。進池→k 是新進事件中最後命中的件數；舊獨有→k 顯示被擠出前原選法實際命中多少。換池差用同一選法配對。新增、流失與淨增均相對 H0。",""]
    for cohort,s in doc["summary"].items():
        a = s["arms"]
        h = a["H0"]
        text.extend([f"## {cohort}｜{h['series']} 條／{h['groups']} 組",
            f"\n{s['changed_pools']} 條共替換 {s['replaced']} 窗。H0 命中 {h['base']}/{h['events']}，聯集 {h['points']:,} 點。",
            "\n|池 × 選法|進池|被擠出|進池→k|舊獨有→k|新窗入 k 條數|改單|新增/流失/淨增|Δ pp [95% CI]|組/合計流失 %|聯集點|換池差 pp [95% CI]|",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"])
        for key,d in a.items():
            if key=="H0":
                continue
            diff = interval(d["vs_old_pool"]) if "vs_old_pool" in d else "—"
            text.append(f"|{key}|{d['entered']}|{d['displaced']}|{d['entered_selected']}|{d['displaced_selected']}|"
                        f"{d['new_window']}|{d['changed']}|{d['gained']}/{d['lost']}/{d['net']:+}|{interval(d)}|"
                        f"{d['group_loss']:.2f}/{d['pooled_loss']:.2f}|{d['points']:,}|{diff}|")
        zero = [m for m in METHODS if not a["peak."+m]["entered_selected"]]
        if zero:
            text.append("\n"+ "、".join(zero)+"：新進事件最後選入 k 為零，**不擴池**。")
        text.append("")
    text.extend(["## 方法與重播","",
        "- 原池及清單取 A5 無標記選單。P5 用 H0 x30，S7 序列差集用 B0。240 點窗、60 點步距與補末窗。全網格依原始點分數的 16 點最高局部均值百分位減 240 點均值百分位排序，取正差，平手取早起點。新窗與原池完整聯集不交，新窗間起點距離 ≥120。替換 round(0.2 × T2 窗數) 個末位，若不足保留原窗。",
        "- 僅嘗試末位等長單換；multi 用第二輪 4/16/60 點秩峰平移百分位中位數，rank16／raw16 各用逐點秩／原分數的最高 16 點局部均值。比較新增與消失區段，取最大嚴格正差，同分沿池內順序。逐條斷言 k、聯集點數相同。",
        "- 全數清單存好才讀標籤。唯一事件任意相交命中，先序列後組內再組間等權；零事件只算成本及動作。組配對 bootstrap 10,000 次，seed 104，百分位 95% CI。組流失先組內合計再平均有原命中組。S7 差集無 Stock。JSON rows 提供逐序列事件索引與清單，summary 含對同池 multi 配對差。",
        f"- lab2 `~/geo_pilot/s8_dira_1212/A6/`，依賴同層 A5 與 round2 資料。單執行緒、CPU 16–23、閒置排程。選單及評估 CPU 共 {doc['cpu_seconds']:.2f} 秒。"])
    return "\n".join(text)+"\n"


if __name__=="__main__":
    start = process_time()
    rows = list(select())
    assert len(rows)==933
    (HERE/"A6_plans.json").write_text(json.dumps(rows,separators=(",",":")))
    print("Plans saved",len(rows))
    for row in rows:
        evaluate(row)
    results = {}
    for cohort, size in (("P5",511),("S7diff",422)):
        subset = [r for r in rows if r["cohort"]==cohort]
        assert len(subset)==size
        results[cohort] = summary(subset)
        results[cohort+" noStock"] = summary([r for r in subset if r["family"]!="Stock"])
    doc = dict(rows=rows,summary=results,cpu_seconds=process_time()-start)
    (HERE/"DIRA_A6_REPORT.json").write_text(json.dumps(doc,separators=(",",":"),allow_nan=False))
    (HERE/"DIRA_A6_REPORT.md").write_text(render(doc))
    print("Done",doc["cpu_seconds"])
