"""Aggregate anonymous B/C panels and paired source draws."""
from collections import Counter, defaultdict
import csv
import numpy as np
import review_cases as rc
import verify_review as v
from stats16 import holm


def header(a,b,k,n,p="U350",status="EXPLORE",missing=0):
    return dict(version=v.VERSION,panel=p,arm=a,reference=b,mode="Bi",policy="K"+str(k),
                n=n,missing=missing,status=status)


def total(rows):
    z = Counter()
    for r in rows:
        z.update(r)
    return {k:int(x) for k,x in z.items()}


def summarize(out,p,cases):
    n = len(cases)
    marks = "paid normal new repeat_global repeated seen_marks seen_ids new_repeats changed swaps unchanged full partial blocked".split()
    for k in v.K:
        values,loss,dense = {},{},{}
        for a in v.ARMS:
            base = "B16" if a.startswith("B16_") else "CTX"
            h = header(a,base,k,n,p)
            z = values[a] = total(c["outside"][a,k] for c in cases)
            out["outside"].append(dict(h,**{t:x for t,x in z.items() if t not in marks}))
            out["marks"].append(dict(h,**{t:z[t] for t in marks}))
            out["bc_cost"].append(dict(h,window_points=61*z["windows"],new_forwards=0,
                                       searched=z["legal"]+z["novel"],ink_proposal=int(a not in ("B_TOKEN","B_NOINK")),
                                       ink_marks=int(a!="B_NOINK"),shared_ctx_ink=1,
                                       mean_search=(z["legal"]+z["novel"])/n,mean_paid=z["paid"]/n))
            for kind in ("alarm13","connected"):
                d = total(c["dense"][a,k,kind] for c in cases)
                dense[a,kind] = d["full"]
                out["dense"].append(dict(h,group=kind,**d))
            for ref in v.BASE if base=="B16" else ("CTX",):
                z = loss[a,ref] = total(c["comparison"][a,k,ref] for c in cases)
                out["bc_compare"].append(dict(h,reference=ref,**z))
            if a.endswith("_C16"):
                out["bc_ridge"].append(dict(h,**total(c["ridge"][a,k] for c in cases)))
        for m in v.INTERACTION:
            a,b,c,d = (values[t][m] for t in v.CELLS)
            out["interaction"].append(dict(header("B16_C16","CTX",k,n,p),metric=m,
                **dict(zip(v.CELLS,(a,b,c,d))),supply=b-a,local=c-a,joint=d-a,interaction=d-b-c+a))
        if p!="U350":
            continue
        if k==5:
            for test,(status,reason) in v.gates(values,loss,dense).items():
                out["bc_gate"].append(dict(header(test,"CTX",5,n,status=status),test=test,reason=reason))
        for a in v.BASE:
            rows = [c["capacity"][a,k] for c in cases]
            for keep in rc.SOLVES:
                counts = Counter(r[keep+"_status"].lower() for r in rows)
                opt = [r for r in rows if r[keep] is not None]
                h = header(a,"CTX",k,len(opt),status="EXPLORE" if opt else "INSUFFICIENT",missing=n-len(opt))
                out["capacity"].append(dict(h,keep=keep,exact=sum(r[keep] for r in opt) if opt else None,
                    optimal_gap=sum(r["gap_max"] for r in opt),optimal_ink=sum(r["ink_max"] for r in opt),
                    **{t:counts[t] for t in ("optimal","infeasible","time_limit","unresolved","no_service")},
                    **{t:sum(r[t] for r in rows) for t in ("slots","subsets","window_max","visible_max","gap_max","ink_max")}))


def strata(out,cases,ix):
    groups = defaultdict(list)
    for c,j in zip(cases,ix):
        a = c["outside"]["CTX",5]
        groups["all"].append(c)
        groups[f"source:{j+1:02}"].append(c)
        if a["outside_ten"]:
            groups["missed"].append(c)
        if a["targets"]:
            groups["targets"].append(c)
        if c["dense"]["CTX",5,"connected"]["groups"]:
            groups["dense"].append(c)
        for side in ("inside","outside"):
            row = c["funnel"].get((side,"all"))
            if row:
                c["funnel"][side,f"source:{j+1:02}"] = row
    for key in sorted(set().union(*(c["funnel"].keys() for c in cases))):
        rows = [(c["funnel"][key],j) for c,j in zip(cases,ix) if key in c["funnel"]]
        sources = len({j for _,j in rows})
        z = total(r for r,_ in rows)
        out["funnel"].append(dict(header("B16","CTX",5,len(rows),status="INSUFFICIENT" if sources<2 else "EXPLORE"),
            side=key[0],group=key[1],sources=sources,per_file=z["exact"]/350,conditional=z["exact"]/len(rows),
            drop_max=z["exact"]-max(r["exact"] for r,_ in rows),**z))
    source = {id(c):j for c,j in zip(cases,ix)}
    for group,rows in groups.items():
        sources = len({source[id(c)] for c in rows})
        for a in v.ARMS:
            z = total(r["outside"][a,5] for r in rows)
            out["bc_subgroups"].append(dict(header(a,"CTX",5,len(rows),status="INSUFFICIENT" if sources<2 else "EXPLORE"),
                    group=group,sources=sources,**{m:z[m] for m in (*v.METRICS,"paid","targets","pool_single","outside_ten")}))


def interval(x):
    good = x[np.isfinite(x)]
    if not len(good):
        return None,None
    return tuple(np.quantile(good,[.025,.975]))


def paired(out,cases,ix):
    counts = np.bincount(ix)
    g = len(counts)
    draws = np.random.default_rng(16).multinomial(g,[1/g]*g,size=10000)
    denom = draws@counts
    def sums(x):
        return np.bincount(ix,weights=x,minlength=g)
    def values(a,k,m):
        return np.array([c["outside"][a,k][m] for c in cases])
    family = {key:f for f,keys in v.FAMILIES.items() for key in keys}
    for k in v.K:
        for a,b in sorted(v.PAIRS):
            for m in v.METRICS:
                h = dict(header(a,b,k,len(ix)),metric=m)
                direction = -1 if m in ("normal","repeat_global","empty") else 1
                left,right = values(a,k,m),values(b,k,m)
                x = left-right
                y = sums(x)
                delta = x.mean()
                boot = (draws@y)/denom
                lo,hi = interval(boot)
                p = (1+np.count_nonzero(abs(boot-delta)>=abs(delta)))/10001
                omit = (x.sum()-y)/(len(ix)-counts)
                order = np.argsort(-direction*y,kind="stable")
                top = order[direction*y[order]>0][:2]
                trimmed = x[~np.isin(ix,top)]
                best = np.argmax(direction*x)
                equal = y/counts
                z = dict(h,family=family.get((a,b,m),"explore") if k==5 else "explore",
                         primary=int(k==5 and (a,b,m) in v.FAMILIES["primary"]),
                         direction=direction,delta=delta,total=x.sum(),lo=lo,hi=hi,p=p,holm=None,
                         equal=equal.mean(),trim=trimmed.mean() if len(trimmed) else None,
                         drop_file=(x.sum()-x[best])/(len(x)-1),leave_low=omit.min(),leave_high=omit.max(),
                         wins=sum(direction*x>0),losses=sum(direction*x<0),ties=sum(x==0),
                         source_win=sum(direction*y>0),source_loss=sum(direction*y<0),source_tie=sum(y==0))
                out["bc_paired"].append(z)
                for j in range(g):
                    out["bc_leave_out"].append(dict(h,source=f"S{j+1:02}",source_n=counts[j],n=len(ix)-counts[j],
                        total=int(y[j]),delta=omit[j],source_delta=equal[j],trimmed=int(j in top),
                        share=y[j]/x.sum() if x.sum() else None))
                for rank,i in enumerate(np.argsort(direction*x,kind="stable")[:10],1):
                    out["bc_tail"].append(dict(h,rank=rank,source=f"S{ix[i]+1:02}",value=left[i],
                                                baseline=right[i],delta=x[i]))
                for unit,obs,samples in (("absolute",left.mean(),draws@sums(left)/denom),
                                         ("equal",equal.mean(),draws@equal/g),
                                         ("total",x.sum(),draws@y)):
                    l,r = interval(samples)
                    out["bc_source_ci"].append(dict(h,unit=unit,delta=obs,lo=l,hi=r,na=0))
                field = ("windows" if m=="empty" else "paid" if m in ("normal","repeat_global","new")
                         else "outside_ten" if m=="escape_exact" else "targets" if m in ("single","visible_single") else None)
                if field:
                    den = values(a,k,field)
                    rc.require(np.array_equal(den,values(b,k,field)),"denominators")
                    w = draws@sums(den)
                    ratio = np.divide(draws@y,w,out=np.full(len(w),np.nan),where=w!=0)
                    l,r = interval(ratio)
                    out["bc_source_ci"].append(dict(h,unit="ratio_"+field,lo=l,hi=r,na=sum(w==0),
                        delta=x.sum()/den.sum() if den.sum() else None,status="EXPLORE" if den.sum() else "INSUFFICIENT"))
    for name in ("B","C"):
        rows = [r for r in out["bc_paired"] if r["family"]==name]
        for row,q in zip(rows,holm([r["p"] for r in rows])):
            row["holm"] = q


def tables(cases):
    groups = defaultdict(list)
    for c in cases:
        if c["clean"]:
            groups["CLEAN16"].append(c)
            continue
        groups["U350"].append(c)
        groups["U279" if c["outside_panel"] else "OTHER71"].append(c)
        if not c["pilot"]:
            groups["NO_PILOT320"].append(c)
    rc.require({k:len(rows) for k,rows in groups.items()}==v.PANELS,"panel sizes")
    out = defaultdict(list)
    for p,rows in groups.items():
        summarize(out,p,rows)
    real = groups["U350"]
    names,ix = np.unique([c["source"] for c in real],return_inverse=True)
    rc.require(len(names)==23,"sources")
    strata(out,real,ix)
    paired(out,real,ix)
    out["bc_audit"].append(dict(header("M2","CTX",5,350),**total(c["audit"] for c in real)))
    return out


def write_csv(root,out):
    for name,rows in out.items():
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (root/(name+".csv")).open("x",encoding="utf-8",newline="") as stream:
            w = csv.DictWriter(stream,fieldnames=keys,restval=0)
            w.writeheader()
            w.writerows(rows)


def write(root,out):
    write_csv(root,out)
    status = "\n".join(f'- {r["test"]}: {r["status"]} ({r["reason"]})' for r in out["bc_gate"])
    cells = {}
    for name in ("outside","marks"):
        for r in out[name]:
            if r["panel"]=="U350" and r["policy"]=="K5" and r["arm"] in v.CELLS:
                cells.setdefault(r["arm"],{}).update(r)
    grid = "\n".join(f'|{a}|{r["visible_single"]}|{r["single"]}|{r["new"]}|{r["normal"]}|{r["repeat_global"]}|{r["empty"]}|'
                     for a,r in cells.items())
    main = "\n".join(f'- {r["arm"]} − {r["reference"]}，{r["metric"]}：總差 {r["total"]}，'
                     f'檔均 {r["delta"]:.5f}，95% CI [{r["lo"]:.5f}, {r["hi"]:.5f}]，p={r["p"]:.5g}。'
                     for r in out["bc_paired"] if r["primary"])
    bounds = "\n".join(f'- {r["arm"]} / {r["keep"]}：{r["optimal"]} 檔最優，原位 {r["exact"]}，'
                       f'無解 {r["infeasible"]}，逾時 {r["time_limit"]}，未決 {r["unresolved"]}，無服務 {r["no_service"]}。'
                       for r in out["capacity"] if r["policy"]=="K5")
    (root/"bc_review.md").write_text(f"""# NIGHT16.1 B/C：U350 開發面板

|五窗|單點可見|單點原位|相異新增|正常標點|全域重複|空窗|
|---|---:|---:|---:|---:|---:|---:|
{grid}

{main}

## 逐關結果與未通過條件

{status}

## 五窗上限

{bounds}

## 口徑

判定只限 K5。主差 Holm 由總表合併 R 後判讀；B、C 各八項另校正。CONF 未執行。
可見與精確均扣除碰過 M2 或 PEAK 的整件。short 含 single。全域重複含舊件，repeated 只計額外點內重複。
舊池內外依 CTX 十窗切分；near 取最近單點，edge 指距邊 ≤2。能提案指有票窗可覆蓋。
依 ink 順序在名額用盡前遭擋列 gap，其後列 budget。聯合臂分別與 CTX、B16 逐件比較。
密集全中計 D0 加額外點；alarm13 不跨中間其他事件，connected 只看單點距離。
ridge 探索限同窗相鄰有事件的 ink 峰距 3–12，token 谷底 ≥.8 為 high。split 表示未同保兩峰。
容量為事後診斷，exact 只合計最優證明檔；各枚舉最大值可來自不同組合。缺件及無解分列。
來源整群 PCG64 seed 16 重抽 10,000 次。尾端方向按改善定義排序；來源占比為有號總差比。
成本 searched 為 CTX 合法與額外搜尋起點之和；固定 CTX 仍沿用 ink，B_NOINK 移除新提案及標點 ink。
""",encoding="utf-8")
