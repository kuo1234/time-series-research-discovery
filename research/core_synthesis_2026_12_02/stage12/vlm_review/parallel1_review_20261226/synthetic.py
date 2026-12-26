"""Independent support geometry and paired-view decoding for VLM parallel1.
No imports from the archive, signal generation, image access or model requests.
"""
from collections import Counter
import json
import numpy as np
import pandas as pd


def support(root, family, base, tag, size):
    """Rebuild only the intervention intervals from gen_synth.py and synth1.py."""
    f, b, T = int(family), int(base), int(size)
    n = 20 if tag[0] == "T" else 60
    rng = np.random.default_rng([root, f, b, 1, 0])
    rng.random(3)
    jitter = rng.integers(-4, 5, size=n)
    mode = (b + f + b//4) % 4
    width = [1, 5, 11, 19][mode]
    lengths = [(157, 197, 223, 163 + 2*i)[mode] for i in range(n)]
    if root == 7422403:
        lengths = [round(t * (.9 if i < n//2 else 1.1)) for i, t in enumerate(lengths)]
    at = np.r_[0, np.cumsum(lengths)]
    assert at[-1] + [0, 17, 59][(b+f) % 3] == T
    centers = at[:-1] + np.array(lengths)//2 + jitter
    mask = np.zeros(T, bool)

    def put(start, length=1):
        assert 0 <= start < start+length <= T
        mask[start:start+length] = True

    r = np.random.default_rng([root, f, b, 71])
    if tag == "T1":
        for i in (5, 13):
            put(at[i]+32)
    elif tag == "T2":
        for center in (centers[6], centers[14], centers[14]+32):
            put(center-width//2, width)
    elif tag == "T3":
        for center, lens in [(960, [2,4,8,15]), (2399, [16,17,31,60])]:
            k = lens[b%4]
            put(center-k//2, k)
    elif tag in ("T4", "T5"):
        for i, cycle in enumerate([3,7,11,15]):
            s = at[cycle]+(lengths[cycle]-54 if (b//2)%2 else 12)
            gap = [1,4,12,32][(i+b+f)%4]
            put(s, 5)
            put(s+5+gap, 5)
            if tag == "T5":
                put(s+5, gap)
    elif tag == "T6":
        k = [61,120,240][b%3]
        put(1080, k)
        put(1084+k)
        put(2880)
    elif tag == "T7":
        for i in (4,5,6):
            put(at[i]+33, 7)
        put(0)
        put(T-1)
    elif tag[0] == "D":
        for i, gap in enumerate([1,4,12,32,60,120]):
            x, y = [(1,1),(1,3),(3,3),(5,5),(7,20),(20,7)][(b+i)%6]
            start = 60*(at[10*i+4]//60 + r.integers(0,3))
            kind = (b+f+i)%3
            offset = 3 if kind == 0 and x+gap+y <= 54 else 0 if kind == 2 else 60-x-(gap+1)//2
            s = start+offset
            if tag in ("D0","D1"):
                put(s,x)
                put(s+x+gap,y)
                if tag == "D1":
                    put(s+x,gap)
        cycles = [[4,12,20,44,52][(b+i)%5] + r.integers(0,3) for i in range(4)]
        for i, k in [(0,1),(3,2+b%4)]:
            j = cycles[i]
            z = centers[j]+width//2+14+r.integers(0,max(1,lengths[j]//2-width//2-20-k))
            if tag == "D3":
                put(z,k)
        if tag == "D3":
            put(centers[cycles[1]]-width//2,width)
            z = centers[cycles[2]]-width//2
            put(z,width)
            put(z+12,width)
        if tag in ("D4","D5"):
            start = at[22]+r.integers(0,60)
            k = [300,600,900,1200][(f+b)%4]
            put(start,k)
            if tag == "D5":
                gap = [60,120,240][b%3]
                mid = start+(k-gap)//2
                mask[mid:mid+gap] = False
    else:
        assert tag == "T0"
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1,2)


def decode(stage, read):
    """Join by body, undo row rotations, and apply the registered veto priority."""
    cells, usage = {}, Counter()
    for step in ["q1", "retry", "center", "first", "micro"]:
        path = f"synthetic/receipts/p1/{stage}/{step}/"
        queue, answers = [[json.loads(line) for line in read(path+name+".jsonl.gz").splitlines()]
                          for name in ["queue","answers"]]
        ans = {row["body"]:row["answer"] for row in answers}
        assert len(ans) == len(answers) and set(ans) == {v["body"] for q in queue for v in q["views"]}
        for q in queue:
            key = (q["key"], q["W"], q["j"])
            if step == "q1":
                assert key not in cells
                cells[key] = dict(key=key[0], width=key[1], j=key[2], route="q1",
                                  policy=q.get("how","none"), asked=bool(q["views"]),
                                  section=False, micro=False, pos=-1, start=-1)
            c = cells[key]
            views = q["views"]
            if not views:
                continue
            assert len(views) == 2
            usage[key[0]] += 2
            a = [ans[v["body"]] for v in views]
            if step in ("q1","retry","center"):
                assert views[1]["order"] == views[0]["order"][1:] + views[0]["order"][0]
                val = [v["order"]["ABC".index(t)] if t in list("ABC") else t for t,v in zip(a,views)]
                c[step] = val[0] if val[0] == val[1] else "split"
                if step == "retry" and c[step] in ("Q","SAME"):
                    c.update(route="retry", policy=q["how"])
            elif step == "first" and a[0] == a[1] and a[0] in list("ABCDEFGHIJKL"):
                c.update(section=True, start=60*q["j"] + 5*"ABCDEFGHIJKL".index(a[0]))
            elif step == "micro":
                assert c["start"]+2 == q["seed"]
                if all(t in list("ABCDE") for t in a):
                    offsets = [v["slots"]["ABCDE".index(t)] for t,v in zip(a,views)]
                    if offsets[0] == offsets[1]:
                        c.update(micro=True, pos=q["seed"]-2+offsets[0])
    if stage != "fixcheck":
        assert max(usage.values()) <= 160
    for cell in cells.values():
        decision = cell.get(cell["route"])
        center = cell.get("center")
        up = decision == center == "Q"
        down = (decision == "SAME" and cell["policy"] != "fallback"
                and center in ("SAME","UNSURE","split"))
        cell["action"] = int(up)-int(down)
        cell["uncertain_cut"] = down and center != "SAME"
        assert not cell["section"] or up
    return pd.DataFrame(cells.values())


def compare_receipts(stage, route, raw):
    cols = ["key","width","route","asked","action","section","micro"]
    left = route[route.split == stage].groupby(cols).cells.sum()
    right = raw.groupby(cols).size()
    pd.testing.assert_series_equal(left, right, check_names=False)


def audit_synthetic(table, read, route, emit):
    fixed = decode("fixcheck", read)
    compare_receipts("fixcheck", route, fixed)
    fixed["case"] = fixed.key.str.split("-").str[-1]
    assert len(fixed) == 960
    emit("fixed", fixed.groupby(["case","action"]).size().reset_index(name="cases"))
    gates, counts, contrasts, profiles, frozen = [], [], [], [], []
    for stage, root, size in [("p1check",7422402,896), ("p1shift",7422403,448)]:
        raw = decode(stage, read)
        compare_receipts(stage, route, raw)
        gate = json.loads(read(f"synthetic/{stage}_gate.json"))["conditions"]
        t = table(f"synthetic/{stage}_files.csv.gz")
        base = t[t.arm == "BASE"].set_index("key", verify_integrity=True)
        assert len(base) == size
        left, right = [t[t.arm == k].drop(columns="arm").sort_values("key").reset_index(drop=True)
                       for k in ("peak_old","peak_micro")]
        pd.testing.assert_frame_equal(left, right)
        event_map, original = {}, {}
        boxes = read(f"synthetic/receipts/p1/{stage}/q1/boxes.jsonl.gz")
        for line in boxes.splitlines():
            entry = json.loads(line)
            k = entry["key"]
            info = base.loc[k]
            ev = support(root, info.family, info.base, info.variant, info["T"])
            assert len(ev) == info.events and (ev[:,1]-ev[:,0]).sum() == info["T"]-info.normal
            assert (ev[:,1]-ev[:,0] > 60).sum() == info.long_N
            bx = entry["boxes"]
            assert len(bx) == info.boxes
            hit = np.array([any(x <= b["peak"] < y for b in bx) for x,y in ev])
            covered = [any(x < b["interval"][1] and b["interval"][0] < y for b in bx) for x,y in ev]
            assert sum(covered) == len(ev)-info.FN and hit.sum() == info.short_P+info.long_P
            event_map[k] = (ev, info.variant)
            original[k] = bx
        frozen.append(frozen_boxes(stage, raw, event_map, original))
        calls = []
        for c in raw[raw.asked].itertuples():
            ev, tag = event_map[c.key]
            l = c.j*c.width
            overlaps = [(x,y) for x,y in ev if x < l+c.width and l < y]
            long = any(y-x > 60 for x,y in overlaps)
            old = bool(overlaps) and tag in ("D4","D5")
            sec_hit = any(x < c.start+5 and c.start < y for x,y in overlaps) and c.section
            pt_hit = any(x <= c.pos < y for x,y in overlaps) and c.micro
            calls.append(dict(stage=stage,variant=tag,kind="long" if long else "short" if overlaps else "normal",
                              width=c.width,cells=1,old=old,up=c.action==1,down=c.action==-1,
                              uncertain=c.uncertain_cut,section=c.section,section_hit=sec_hit,
                              micro=c.micro,micro_hit=pt_hit,micro_reachable=sec_hit and c.micro))
        calls = pd.DataFrame(calls)
        for name, mask in [("event", calls.kind != "normal"),("legacy_long",calls.old),("length_gt60",calls.kind=="long")]:
            n, lost = mask.sum(), calls[mask].down.sum()
            if name != "length_gt60":
                rule = ("event" if name=="event" else "long-event")+" cells lowered <= 5%"
                assert round(lost/n,4) == gate[rule]["value"]
            gates.append(dict(stage=stage,group=name,cells=n,lowered=lost,rate=lost/n))
        counts.append(calls.groupby(["stage","variant","kind","width"]).sum(numeric_only=True).reset_index())
        means = t.groupby(["family","base","variant","arm"]).mean(numeric_only=True)
        profiles.append(means.groupby("arm").agg(dict(vus="mean",FP="sum",FN="sum",short_P="sum",long_P="sum",
                                                    short_C="sum",long_C="sum")).reset_index().assign(stage=stage))
        vu = means.vus.unstack()
        for ref in ["BASE","NUM","SCORE","PERM","gate_same","gate_off","no_retry","up_only","down_only","up1","up3"]:
            vals = (vu.FULL-vu[ref]).dropna()
            assert len(vals) == size*12//14
            rng = np.random.default_rng(4218402)
            sim = np.zeros(10000)
            for _, group in vals.groupby(level=0):
                blocks = group.groupby(level=1).mean().to_numpy()
                sim += rng.choice(blocks, (10000,len(blocks))).mean(axis=1)/4
            low, high = np.quantile(sim,[.025,.975])
            worst = min(vals[vals.index.get_level_values(0) != f].mean() for f in range(4))
            if ref in ["BASE","NUM","SCORE","PERM"]:
                record = gate["VUS-PR above "+ref]["value"]
                np.testing.assert_allclose([vals.mean(),low,high,worst],
                    np.array([record[k] for k in ["diff","lo","hi","worst_without_family"]])/100,
                    atol=.00005001, rtol=0)
            contrasts.append(dict(stage=stage,ref=ref,delta=vals.mean(),low=low,high=high,min_leave=worst))
    emit("frozen_boxes", pd.concat(frozen))
    emit("safety", gates)
    emit("cells", pd.concat(counts))
    emit("synthetic", pd.concat(profiles))
    emit("synthetic_rank", contrasts)


def frozen_boxes(stage, raw, events, boxes):
    """Exploration only. No ordering reconstructed from anonymous event identifiers."""
    rows = []
    for key, group in raw.groupby("key"):
        ev, variant = events[key]
        hits = lambda points: {i for i,(l,h) in enumerate(ev) if any(l<=p<h for p in points)}
        short = {i for i,(l,h) in enumerate(ev) if h-l<=60}
        single = {i for i,(l,h) in enumerate(ev) if h-l==1}
        main = [b["peak"] for b in boxes[key]]
        before = hits(main)
        choices = [(r.pos,r.start+2) for r in group.itertuples() if r.micro]
        for mode in ["raw","first_in_box","near2","near4","near12","near4_common","near4_center","near4_mirror","append4"]:
            adopted, moves = [], 0
            for b in boxes[key]:
                l,h = b["interval"]
                p = b["peak"]
                radius = {"near2":2,"near4":4,"near12":12,"near4_common":4,"near4_center":4,"near4_mirror":4,"append4":4}.get(mode)
                pool = [(x,c) for x,c in choices if l<=x<h and (radius is None or abs(x-p)<=radius)]
                # Matched controls on a common feasible subset, including the original decoded point.
                if mode in ("near4_center","near4_mirror","near4_common"):
                    pool = [(x,c) for x,c in pool if all(l<=z<h and abs(z-p)<=4 for z in (c,2*c-x))]
                if not pool or mode=="raw":
                    adopted.append(p)
                    continue
                x,c = pool[0]
                if mode=="near4_center":
                    x = c
                elif mode=="near4_mirror":
                    x = 2*c-x
                if mode=="append4" and x != p:
                    adopted.append(p)
                adopted.append(x)
                moves += x != p
            assert len(set(adopted)) == len(adopted)
            after = hits(adopted)
            both = sum(i in after and i+1 in after and i+1 in short and ev[i+1][0]-ev[i][1]<240 for i in short)
            rows.append(dict(stage=stage,variant=variant,mode=mode,peaks=len(adopted),moves=moves,
                             short=len(after & short),single=len(after & single),long=len(after-short),
                             gain_short=len((after-before)&short),lost_short=len((before-after)&short),
                             gain_long=len((after-before)-short),lost_long=len((before-after)-short),
                             normal=sum(not hits([p]) for p in adopted),pair=both))
    return pd.DataFrame(rows).groupby(["stage","variant","mode"]).sum().reset_index()
