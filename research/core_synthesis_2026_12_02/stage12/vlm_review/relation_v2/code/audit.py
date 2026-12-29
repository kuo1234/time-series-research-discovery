"""After sealing only. PRIVATE scores and oracle witnesses, never inputs to a selector."""
import csv
import os
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from blind import cover, valid
from legacy import band, digest, events, load, require, score, write
from prepare import ROSTER
from effects import per_file


def exact(ids, lengths, parents, h, choices, locked, targets, safe):
    """One mark per fixed HEIGHT frame. Preserve every HEIGHT parent-long edge.
    Match mandatory events first, then augment optional ones. No extra frames.
    """
    _,p0,base = score(ids,lengths,parents,{})
    _,_,ref = score(ids,lengths,parents,h)
    forced = dict(ref-base)
    positions = {}
    for i in sorted(h):
        p = parents[i][2]
        legal = {x for x in choices[i] if (i not in forced or ids[x]==forced[i])
                 and (not safe or cover(len(ids),h[i],[p,x]))}
        require(h[i] in legal, "reference infeasible")
        positions[i] = sorted(legal)
    graph = {}
    for i,xs in positions.items():
        for x in xs:
            e = ids[x]
            if e and e not in p0:
                graph.setdefault(e,{})[i] = x
    owner = {}

    def assign(e, seen):
        for i in graph.get(e,{}):
            if i in seen:
                continue
            seen.add(i)
            if i not in owner or assign(owner[i],seen):
                owner[i] = e
                return True
        return False

    detail = dict(positions=positions,forced=forced,locked=sorted(locked),targets=sorted(targets))
    for e in sorted(locked-p0):
        if not assign(e,set()):
            return dict(detail,status="infeasible",blocked=e)
    for e in sorted(targets-locked-p0):
        assign(e,set())
    witness = dict(h)
    for i,e in owner.items():
        witness[i] = graph[e][i]
    valid(len(ids),parents,witness,len(h))
    _,hit,guard = score(ids,lengths,parents,witness)
    require(locked <= hit and ref <= guard, "oracle violated protection")
    require(hit & targets == (set(owner.values())|p0) & targets, "oracle mismatch")
    return dict(detail,status="optimal",achieved=sorted(hit & targets),witness=witness)


def inspect_gap(ids, lengths, parents, arms, hits):
    def singles(a):
        return {e for e in hits[a] if lengths[e]==1}
    a = singles("ADD1")-singles("HEIGHT")
    m = singles("EXTRA_MICRO")-singles("EXTRA_SEC_MAX")
    require(m <= a, "historical overlap mismatch")
    diff = a-m
    h = arms["HEIGHT"]
    common = arms["EXTRA_MICRO"]
    choices = {i:{arm[i] for arm in arms.values() if i in arm} for i in h}
    detail = []
    for e in sorted(diff):
        i, = [i for i,x in arms["ADD1"].items() if ids[x]==e]
        already = e in hits["EXTRA_MICRO"]
        require(already == (i in common) and
                already == (e in hits["EXTRA_SEC_MAX"]), "singleton identity mismatch")
        detail.append(dict(event=e, parent=i, already=already,
                           safe=cover(len(ids),h[i],[parents[i][2],arms["ADD1"][i]]),
                           hits=[name for name,v in hits.items() if e in v]))
    bounds = {}
    # Protect previous successes as actual events. Long edges from HEIGHT always locked.
    already = diff & singles("EXTRA_MICRO")
    for goal, targets in (("diff",diff),("miss",diff-already)):
        # The recovery-only objective must not exchange prior hits for "rescues".
        keep = m | (already if goal=="miss" else set())
        for tag, locked in (("20",keep), ("20_plus_HEIGHT",keep|{e for e in hits["HEIGHT"]
                                                                if lengths[e]<=60})):
            for safe in (False,True):
                bounds[f"{goal}_{tag}_{'cert' if safe else 'actual'}"] = exact(
                    ids,lengths,parents,h,choices,locked,targets,safe)
    return dict(add=sorted(a),micro=sorted(m),diff=detail,bounds=bounds)


def evaluate(case, y, stage):
    require(y.ndim==1 and len(y)==case["n"], "label shape")
    ids,lengths = events(y)
    parents = case["parents"]
    arms = {a:{int(i):x for i,x in v.items()} for a,v in case["arms"].items()}
    main = "HEIGHT" if stage=="H" else "true_000"
    scores, hits, guards = {}, {}, {}
    for a,xs in ({"P0":{}} | arms).items():
        if a != "P0":
            ref = "EXTRA_SEC_MAX" if a.startswith("EXTRA_") else main
            valid(len(y),parents,xs,len(arms[ref]))
            if stage=="H":
                require(xs.keys()==arms[ref].keys(),"frame keys")
        c,hit,g = score(ids,lengths,parents,xs)
        require(c["extra"] == c["normal"]+c["repeat"]+c["new"], "credit")
        hits[a], guards[a] = hit,g
        scores[a] = dict(hit=sorted(hit),long_edges=sorted(g),
                         counts={k:int(c[k]) for k in
                         "extra single two60 long new normal repeat repeat_primary repeat_extra repair second".split()})
    for a in arms:
        ref = "EXTRA_SEC_MAX" if a.startswith("EXTRA_") else main
        gain, loss = hits[a]-hits[ref], hits[ref]-hits[a]
        scores[a].update(reference=ref,gain=sorted(gain),loss=sorted(loss),
                         lost_edges=sorted(guards[ref]-guards[a]))
        require(hits["P0"] <= hits[a] and guards["P0"] <= guards[a],"P0")
        if a.endswith("_L61"):
            require(guards[ref] <= guards[a],"long certificate")
    result = dict(key=case["key"],mode=case["mode"],scores=scores,
                  bands={e:band(n) for e,n in lengths.items()})
    if stage=="H":
        result["gap"] = inspect_gap(ids,lengths,parents,arms,hits)
    else:
        result["factorial"] = per_file({a:scores[a] for a in arms})
    return result


def run(blind, pin, directory, index, index_pin):
    doc = load(blind,pin)
    h = doc["stage"]=="H"
    if h:
        require(digest(index)==index_pin==ROSTER,"roster hash")
        with index.open() as f:
            table = {r["key"]:r["label_sha256"] for r in csv.DictReader(f)}
    else:
        table = load(index,index_pin)
    cases = doc["cases"]
    keys = {r["key"] for r in cases}
    require(len(cases)==2*len(keys) and {(r["mode"],r["key"]) for r in cases}
            == {(s,k) for k in keys for s in ("Bi","CAP240")}, "panel roster")
    require(keys <= table.keys() if h else keys==table.keys(),"label roster")
    output = []
    for case in cases:
        key = case["key"]
        if h:
            y = np.load(directory/(key+".npy"),allow_pickle=False)
            require(sha256(y.astype(np.int8).tobytes()).hexdigest()==table[key],"label bytes")
        else:
            path = directory/table[key]["file"]
            require(digest(path)==table[key]["sha256"],"label pin")
            y = np.load(path,allow_pickle=False)
        output.append(evaluate(case,y,doc["stage"]))
    if h:
        for item,count in (("add",35),("micro",20)):
            ids = [{(c["key"],e) for c in output if c["mode"]==s for e in c["gap"][item]}
                   for s in ("Bi","CAP240")]
            require(ids[0]==ids[1] and len(ids[0])==count,"singleton regression "+item)
    return dict(stage=doc["stage"],prediction=pin,label_index=index_pin,cases=output)


if __name__=="__main__":
    os.umask(0o077)
    pred,pin,truth,index,idxpin,out = sys.argv[1:]
    print("PRIVATE SCORE",write(Path(out),run(Path(pred),pin,Path(truth),Path(index),idxpin)))
