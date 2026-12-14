"""Offline replication from frozen label intervals, manifest and formal OOF metrics."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAN = HERE.parents[2] / "stage4/data_manifests"
RUN = HERE.parent / "S7_RUN"
LABEL = json.loads((HERE / "label_metadata.json").read_text())
SEED, B = 202712142355, 10000
FIELDS = "T train_end event_count event_points event_len_min event_len_median event_len_mean event_len_p90 event_len_max".split()
METRICS = ["VUS-PR", "AUC-PR"]
CONTROLS = ["P2", "B0", "P4-SERIES", "P4-LEN"]
PAIRS = [(m,c) for m in METRICS for c in CONTROLS if (m,c)!=("AUC-PR","P4-LEN")]


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def identify(family, n, events):
    if family == "SMD":
        matches = []
        for machine, (size, runs) in LABEL[family].items():
            # First positive occurs strictly inside window, hence an original onset.
            for start, _ in runs:
                offset = start - events[0][0]
                if 0 <= offset <= size - n:
                    clipped = [[max(a-offset, 0), min(b-offset, n)] for a, b in runs
                               if b > offset and a < offset+n]
                    if clipped == events:
                        matches.append([machine, offset])
        if len(matches) == 1:
            return matches[0][0], dict(exact_windows=matches)
        assert not matches and events == LABEL[family]["machine-3-11"][1][:2]
        return None, dict(exact_windows=[], partial="machine-3-11")
    if family == "Exathlon":
        y = np.ravel(events) - events[0][0]
        fits = []
        for trace, runs in LABEL[family].items():
            if len(runs) < len(events):
                continue
            x = np.ravel(runs[:len(events)]) - runs[0][0]
            slope = (x @ y) / (x @ x)
            fits.append((float(max(abs(y - slope*x))), trace, float(slope)))
        fits.sort()
        assert fits[0][0] < 2 and fits[1][0] > 30
        return fits[0][1], dict(max_error_trace_rate=fits[:2])
    # Counterfactual only: Lie -> 1; deleting rows can shorten each segment.
    candidates, intact = [], []
    for session, (size, runs) in LABEL[family].items():
        if not runs:
            continue
        (a,b),(c,d) = runs
        targets = [[a,b-a,c-b,d-c,size-d]] if len(events)==2 else [
            [a,b-a,c-b+size-d], [a+c-b,d-c,size-d], [a,b-a+d-c,size-d]]
        obs = np.diff([0, *np.ravel(events), n])
        if any(np.all(obs <= t) for t in targets):
            candidates.append(session)
            if len(events)==1 and obs[1] in [b-a,d-c]:
                intact.append(session)
    return None, dict(lie_deletion_candidates=candidates, same_single_duration=intact)


def evaluate(link):
    parent = {g:g for g in groups.values()}

    def find(g):
        while g != parent[g]:
            g = parent[g]
        return g

    for ids in link.values():
        for i in ids:
            a,b = sorted([find(groups[ids[0]]),find(groups[i])])
            parent[b] = a
    members = defaultdict(list)
    for i,g in groups.items():
        members[find(g)].append(i)
    values = np.array([np.mean([delta[i] for i in members[g]],axis=0) for g in sorted(members)])
    count = len(values)
    indices = np.random.default_rng(SEED).integers(count,size=(B,count))
    mean = values.mean(axis=0)
    lo,hi = np.quantile(np.array([values[ix].mean(axis=1) for ix in np.split(indices,100)])
                        .reshape(B,len(PAIRS)),[.025,.975],axis=0)
    return dict(n_groups=count, merged={g:sorted(set(groups[i] for i in ids))
                for g,ids in members.items() if len(set(groups[i] for i in ids))>1},
                scores={m:{c:[mean[k],lo[k],hi[k]] for k,(metric,c) in enumerate(PAIRS)
                           if metric==m} for m in METRICS})


phase = {p:json.loads((RUN / f"phase{p}_formal/s7_p{p}_oof_evaluation.json").read_text())
         ["per_id_metrics"] for p in [2,3,4]}
scores = phase[4]
for c in ["P2","B0"]:
    assert phase[2][c] == phase[3][c] == scores[c]
fold = {r["id"]:(r["group_id"],int(r["fold"])) for r in rows(RUN/"phase1_formal/s7_a4_oof.csv")}
groups = {i:g for i,(g,_) in fold.items()}
assert len(groups)==586 and len(set(groups.values()))==286 and all(set(s)==set(groups) for s in scores.values())
delta = {i:np.array([scores["P4-ROUTE"][i][m]-scores[c][i][m] for m,c in PAIRS]) for i in groups}
old = {r["source_file"]:r["group_id"] for r in rows(MAN/"groups_v1.csv")}
batch = defaultdict(list)
for r in rows(MAN/"dev_series_v1.csv"):
    if r["family"] in ["OPPORTUNITY","Exathlon","SMD"]:
        f = r["source_file"]
        assert r["id"]=="TSBADU::"+f[:-4]
        key = (r["family"],int(f.split("_1st_")[1][:-4]),*(r[k] for k in FIELDS))
        batch[key].append(r)

records, table = [], []
for (family,first,*summary),rs in sorted(batch.items()):
    active = [r for r in rs if r["id"] in groups]
    n,events = LABEL["DEV"][active[0]["source_file"]]
    assert n==int(summary[0]) and first==events[0][0] and len(events)==int(summary[2])
    assert sum(b-a for a,b in events)==int(summary[3])
    source,evidence = identify(family,n,events)
    parts = defaultdict(list)
    for r in rs:
        i,f = r["id"],r["source_file"]
        outer = fold[i][1] if i in groups else None
        if outer is not None:
            assert groups[i]==old[f] and LABEL["DEV"][f]==[n,events]
        else:
            assert r["tuning_member"]=="True"
        parts[outer or 0].append(f[:3])
        if family=="OPPORTUNITY":
            verdict = "【推論】同源可疑，錄製未定" if len(active)>1 else "【推論】錄製未定"
        elif family=="Exathlon":
            verdict = "【推論】trace 高度吻合"
        else:
            verdict = "【事實】唯一標籤窗；【推論】同機" if source else "【推論】部分相符，非完整命中"
        records.append(dict(id=i,source_file=f,family=family,group_id=old[f],fold=outer,
                            summary=dict(zip(FIELDS,summary)),first=first,events=events if outer else None,
                            recording_candidate=source or evidence.get("partial"),
                            subject=None if family=="OPPORTUNITY" else "N/A",
                            session=("test" if family=="SMD" else source),channel=None,
                            evidence=evidence if outer else "僅摘要相同；未取標籤",
                            verdict=verdict if outer else "【推論】僅依同摘要 OOF 外推，未計分"))
    desc = "；".join(f"F{k}: {','.join(parts[k])}" for k in sorted(parts) if k)
    if family=="OPPORTUNITY":
        desc2 = "未定；Lie 候選 "+str(len(evidence["lie_deletion_candidates"]))
        if evidence["same_single_duration"]:
            desc2 += "，等長 "+",".join(evidence["same_single_duration"])
    elif family=="Exathlon":
        best,second = evidence["max_error_trace_rate"]
        desc2 = f"{source}；{best[0]:.2f} / {second[0]:.2f} 點"
    else:
        desc2 = f"{source}，起點 +{evidence['exact_windows'][0][1]}" if source else "machine-3-11？缺末事件"
    table.append(f"|{family}|{n} / {first} / {len(active)}|{desc}|{desc2}|")

assert len(records)==99 and len(LABEL["DEV"])==90
results = {}
for mode in ["SMD","SMD+Ex","SMD+Ex+OP代理"]:
    link = defaultdict(list)
    for r in records:
        if not r["fold"]:
            continue
        fam = r["family"]
        if fam=="SMD" and r["evidence"]["exact_windows"] or fam=="Exathlon" and "Ex" in mode:
            link[r["recording_candidate"]].append(r["id"])
        elif fam=="OPPORTUNITY" and "OP" in mode:
            link[str(r["events"])].append(r["id"])
    results[mode] = evaluate(link)

output = dict(seed=SEED,B=B,n=586,order=["delta","lo95","hi95"],records=records,results=results)
(HERE/"SOURCE_AUDIT.json").write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n")
lines = []
for mode,res in results.items():
    for m,s in res["scores"].items():
        cells = [f"{d:+.4f} [{l:+.4f}, {h:+.4f}]" for d,l,h in s.values()]
        if m=="AUC-PR":
            cells.append("未提供")
        lines.append(f"|{mode}|{res['n_groups']}|{m}|"+"|".join(cells)+"|")
report = (HERE/"report_template.md").read_text()
(HERE/"SOURCE_AUDIT_REPORT.md").write_text(report.replace("{{batches}}","\n".join(table))
                                         .replace("{{scores}}","\n".join(lines)))
