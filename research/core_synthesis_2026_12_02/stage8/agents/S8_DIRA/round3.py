"""CPU replay on saved A5 inputs or on the completed Phase 1 final arm (A7)."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from time import process_time, sleep

HERE = Path(__file__).resolve().parent
CORE = Path.home()/"core2612"
S7 = CORE/"S7/out/S7_A3_G1_PILOT025_20261210"
PREP = S7/"a4_unlock_prep_4a71501"
sys.path.insert(0, str(HERE.parent/"S8_VLM"))


def guard():
    while True:
        available = next(int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines()
                         if x.startswith("MemAvailable:"))
        if available >= 6*1024**2:
            return
        print("RAM wait", available, "KiB")
        sleep(60)


def wait_final():
    done = PREP/"formal-run/formal_run_completion.json"
    result = PREP/"formal-output/s7_a4_result.json"
    print("Waiting for", done, result)
    while True:
        guard()
        if done.is_file() and result.is_file():
            try:
                if json.loads(done.read_text())["status"] == "completed":
                    final = json.loads(result.read_text())["final"]
                    print("Phase 1 complete:", final["combination"], final["final_arm_key"])
                    return {k:final[k] for k in ("combination","final_arm_key","selected")}
            except (json.JSONDecodeError, KeyError):
                pass
        sleep(60)


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("A5", "A7")
    final = wait_final() if mode == "A7" else None

import numpy as np
import pandas as pd
from round2_select import Peaks, ROOT, width, _read_h0_x30
from round2_eval import evaluate, metrics, estimate
from g0_ledger import select_fixed_candidates, event_spans


def replay(x, h, pool, nms, info, ablate):
    k = len(h)
    assert pool[:k] == h and np.isfinite(x).all() and x.shape == (info["T"],)
    peaks = Peaks(x)
    left = set().union(*(range(s,s+240) for s in h[:-1]))
    last = set(range(h[-1],h[-1]+240))-left
    pairs = []
    for j in range(k,len(pool)):
        new = set(range(pool[j],pool[j]+240))-left
        if len(new) != len(last):
            continue
        p = peaks.pair(k-1,j,new-last,last-new)
        if p["length"] and ablate:
            def peak(a, segments):
                return max(float(np.lib.stride_tricks.sliding_window_view(a[l:r],16).mean(axis=1).max())
                           for l,r in segments if r-l >= 16)
            for key, a in (("raw16",x),("rank16",peaks.rank)):
                p["scores"][key] = peak(a,p["N"])-peak(a,p["D"])
        pairs.append(p)
    methods = ["sum","raw16","rank16","s16","multi"] if ablate else ["sum","s16","multi"]
    plans = {"H0":h,"NMS240":nms}
    diagnostics = {}
    for method in methods:
        name = "old.last."+method
        usable = [p for p in pairs if method in p["scores"]]
        stats = Counter(usable=len(usable), ties=sum(p["scores"][method]==0 for p in usable),
                        saturated=0, rejected=0, max_zero=0, no_pair=int(not usable),
                        max_tie=0, offered=int(bool(usable)))
        if method in ("s16","multi"):
            for p in usable:
                if method == "s16":
                    stats["saturated"] += int(p["N_pct"][16]==p["D_pct"][16]==1)
                else:
                    scales = p["N_pct"].keys() & p["D_pct"].keys()
                    stats["saturated"] += int(all(np.median([p[side][s] for s in scales])==1
                                                  for side in ("N_pct","D_pct")))
        plan = h.copy()
        if usable:
            best = max(usable,key=lambda p:p["scores"][method])
            score = best["scores"][method]
            stats["max_tie"] = int(sum(p["scores"][method]==score for p in usable)>1)
            stats["max_zero"] = int(score==0)
            if score > 0:
                plan[-1] = pool[best["j"]]
            else:
                stats["rejected"] = 1
        assert width(plan)==width(h) and len(set(plan))==k
        plans[name] = plan
        diagnostics[name] = stats
    return dict(info, pools={"old":pool,"new":pool},pairs={"old":pairs},plans=plans,
                diagnostics=diagnostics)


def dev():
    previous = HERE.parent/"round2"
    stores = {sid.split("::")[1]:k for k,(sid,_) in json.loads((previous/"s7.json").read_text()).items()}
    for file, cohort in (("selection.json","P5"),("validation_plans.json","S7diff")):
        for r in json.loads((previous/file).read_text()):
            guard()
            name = r["series"]
            if cohort == "P5":
                x = _read_h0_x30(ROOT/"headroom_a1_full/scores", name, r["T"])
            else:
                x = np.load(previous/"B0"/stores[name.split("::")[1]]/"B0.npy").astype(float)
            info = {k:r[k] for k in ("series","group","T","family")}
            info.update(cohort=cohort,crop=r.get("crop",False))
            a = replay(x,r["plans"]["H0"],r["pools"]["old"],r["plans"]["NMS240"],info,True)
            for key in ("old.last.sum","old.last.multi"):
                assert a["plans"][key] == r["plans"][key]
            yield a


def official(arm):
    with (CORE/"S7/inputs/groups_v1.csv").open() as f:
        groups = {Path(r["series_id"]).stem:r for r in csv.DictReader(f)}
    paths = sorted((S7/"scores").glob("*/meta.json"))
    assert len(paths)==589
    for path in paths:
        guard()
        meta = json.loads(path.read_text())
        sid = meta["id"]
        g = groups[sid.split("::")[1]]
        entry = meta["point_scores"][arm]
        x = np.load(path.parent/entry["file"], allow_pickle=False).astype(float)
        def top(p,d=120):
            return [c.start for c in select_fixed_candidates(x,fraction_percent=p,nms_distance=d)]
        info = dict(series=sid,group=g["group_id"],family=g["family"],T=meta["series_length"],cohort="S7")
        yield replay(x,top(1),top(5),top(1,240),info,False)


def labels(r):
    name = r["series"]
    if r["cohort"]=="P5":
        y = np.load(ROOT/"core2612/S5_P4/store/labels"/(name+".npy"))
        if r["crop"]:
            y = y[:40000]
    else:
        dataset, stem = name.split("::")
        if dataset=="UCR2021":
            a,b = map(int,stem.split("_")[-2:])
            assert 0 <= a <= b <= r["T"]
            return [(a,b)] if a<b else []
        assert dataset=="TSBADU"
        base = CORE if r["cohort"]=="S7" else ROOT/"core2612"
        data = base/"S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U"
        y = pd.read_csv(data/(stem+".csv")).dropna()["Label"].to_numpy()==1
    assert len(y)==r["T"]
    return event_spans(y)


def score(r):
    evaluate(r, labels(r), [1,1])
    h = r["plans"]["H0"]
    for k,v in r["plans"].items():
        if k not in ("H0","NMS240"):
            loc = "unchanged" if v==h else "overlap" if any(abs(v[-1]-s)<240 for s in h) else "disjoint"
            r["outcomes"][k]["location"] = loc
    del r["pairs"],r["pool_change"],r["pools"]["new"]


def summarize(rows, details):
    arms, vectors = {}, {}
    for key in rows[0]["plans"]:
        d, v = metrics(rows,key)
        arms[key], vectors[key] = d,v
        if key not in ("H0","NMS240"):
            totals = Counter()
            for r in rows:
                totals.update(r["diagnostics"][key])
            d["diagnostics"] = totals
        if not details or not v:
            continue
        top = max(v,key=v.get)
        d["largest_group"] = top
        d["noTop"] = metrics([r for r in rows if r["group"]!=top],key)[0]
        d["center"] = metrics(rows,key,"center")[0]
        if key in ("H0","NMS240"):
            continue
        for loc in ("overlap","disjoint"):
            projected = [r if r["outcomes"][key]["location"]==loc else
                         dict(r,outcomes={key:r["outcomes"]["H0"]}) for r in rows]
            d[loc] = metrics(projected,key)[0]
        assert abs(d["overlap"]["pp"]+d["disjoint"]["pp"]-d["pp"])<1e-9
    for key,v in vectors.items():
        if key.startswith("old."):
            for ref,w in vectors.items():
                if ref.startswith("old.") and ref!=key:
                    arms[key]["vs_"+ref.split(".")[-1]] = estimate(v[g]-w[g] for g in v)
    return arms


def ci(d):
    return "—" if d["pp"] is None else f"{d['pp']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"


def percent(n,total):
    return f"{100*n/total:.2f}" if total else "—"


def render(data):
    text = [f"# {mode}｜固定閱讀量的末位單換", ""]
    if final:
        arm = final["final_arm_key"]
        text.append(f"Phase 1 最終組合：{final['combination']}，store key `{arm}`。"+
                    ("最終組合即 B0，直接使用 B0.npy。" if arm=="B0" else "使用此組合自己的點分數重建 T1、T2。")+
                    "全池重播，非外折成效。")
    else:
        text.append("P5 與 S7 差集均已曝光。若據此改選設定，須另找未參與選擇的資料確認。")
    text.extend(["", "固定 k、原 5% 池、240 點窗、步距 60、補末窗、起點 NMS ≥120。只換末位 T1，保留等聯集配對；差嚴格為正才換，同分依原排名。NMS240 另列實際成本。先保存全數清單，再評估。sum＝整段秩和；raw16／rank16＝原分數／逐點秩的最高 16 點均值；s16＝秩峰平移背景百分位；multi＝4/16/60 有效百分位中位數。背景排除 N、D，窗口不跨缺口。",
        "", "Δ 為相對同模型 H0 的唯一事件召回差 pp，先序列後組內，再組等權，配對組 bootstrap 10,000 次（seed 104）。零事件只計成本及動作。流失率為有 H0 命中組的組內流失比平均／合計流失比。中心取左中點。分解保留全體分母，僅按已選新窗是否碰原 T1 計貢獻。JSON rows 含逐條起點、異動及事件索引。"])
    for title,arms in data["summary"].items():
        text.extend(["",f"## {title}","", "|方法|條/組|配對|改單|Δ pp [95% CI]|新增/流失/淨|流失 % 組/合計|聯集點|非等長|",
                     "|---|---|---|---|---|---|---|---|---|"])
        for key,d in arms.items():
            text.append(f"|{key}|{d['series']}/{d['groups']}|{d['pairs']}|{d['changed']}|{ci(d)}|{d['gained']}/{d['lost']}/{d['net']:+}|{d['group_loss']:.2f}/{d['pooled_loss']:.2f}|{d['points']}|{d['violations']}|")
        text.extend(["","|方法|去最大組|組 ID|中心|不相交 Δ（改單；增/失）|相交 Δ（改單；增/失）|相對秩和|",
                     "|---|---|---|---|---|---|---|"])
        for key,d in arms.items():
            def loc(tag):
                if tag not in d:
                    return "—"
                s = d[tag]
                return f"{ci(s)} ({s['changed']}; {s['gained']}/{s['lost']})"
            if key!="H0":
                text.append(f"|{key}|{ci(d['noTop'])}|{d['largest_group']}|{ci(d['center'])}|{loc('disjoint')}|{loc('overlap')}|{ci(d['vs_sum']) if 'vs_sum' in d else '—'}|")
        text.extend(["","配對同分＝兩側證據相等；雙 1＝兩側百分位（multi 取中位數）都為 1。分母為可計非空配對。最大差並列按有可計配對的序列統計。拒絕＝最佳差 ≤ 0 的序列，不含無可計對。",
                     "","|方法|可計對|同分數/%|雙 1 數/%|最大差並列 %|拒絕（其中零差）|無可計對|",
                     "|---|---|---|---|---|---|---|"])
        for key,d in arms.items():
            if "diagnostics" in d:
                s = d["diagnostics"]
                both = f"{s['saturated']}/{percent(s['saturated'],s['usable'])}" if key.endswith(("s16","multi")) else "—"
                text.append(f"|{key}|{s['usable']}|{s['ties']}/{percent(s['ties'],s['usable'])}|{both}|{percent(s['max_tie'],s['offered'])}|{s['rejected']} ({s['max_zero']})|{s['no_pair']}|")
    for title,families in data["families"].items():
        methods = [k for k in next(iter(families.values())) if k.startswith("old.")]
        text.extend(["",f"## {title} 家族分層","","|家族|條/組|"+"|".join(methods)+"|","|"+"---|"*(2+len(methods))])
        for f,arms in families.items():
            h = arms["H0"]
            text.append(f"|{f}|{h['series']}/{h['groups']}|"+"|".join(ci(arms[m]) for m in methods)+"|")
    text.append(f"\n選單與評估 CPU 秒：{data['cpu_seconds']:.2f}。")
    return "\n".join(text)+"\n"


if __name__=="__main__":
    t = process_time()
    rows = []
    for row in (official(final["final_arm_key"]) if final else dev()):
        rows.append(row)
        if len(rows)%50==0:
            print("planned",len(rows))
    assert len(rows)==(589 if final else 933)
    path = HERE/f"{mode}_plans.json"
    guard()
    path.write_text(json.dumps(rows,separators=(",",":"),allow_nan=False))
    print("saved",path)
    for r in rows:
        guard()
        score(r)
    data = dict(final=final,rows=rows,summary={},families={})
    for name in sorted({r["cohort"] for r in rows}):
        guard()
        subset = [r for r in rows if r["cohort"]==name]
        data["summary"][name] = summarize(subset,True)
        data["summary"][name+" noStock"] = summarize([r for r in subset if r["family"]!="Stock"],True)
        data["families"][name] = {f:summarize([r for r in subset if r["family"]==f],False)
                                  for f in sorted({r["family"] for r in subset})}
    if not final:
        known = {r["group"] for r in rows if r["cohort"]=="P5"}
        data["summary"]["S7diff unseen"] = summarize([r for r in rows if r["group"] not in known],True)
    data["cpu_seconds"] = process_time()-t
    guard()
    stem = HERE/f"DIRA_{mode}_REPORT"
    stem.with_suffix(".json").write_text(json.dumps(data,separators=(",",":"),allow_nan=False))
    stem.with_suffix(".md").write_text(render(data))
    print("complete",stem,data["cpu_seconds"])
