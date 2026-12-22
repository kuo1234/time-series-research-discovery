"""vlm_parallel_v2 history diagnostics (RUN.md section 2): replay the sealed v1 confirmation set, CPU only.

    V1=<v1 work dir> OUT=<v2 history dir>  $PY -B history_replay.py

Post hoc. Reads sealed N0, predictions, queue and truth of v1; asks no model and changes nothing in v1.
3 thresholds (q0, q2, qG) x 2 peak rules (Amax, Anchor) on the unchanged v1 H_R. Refuses to report
anything until the published v1 numbers are reproduced. Public tables carry counts only.
"""
import csv, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

V1, OUT = Path(os.environ["V1"]), Path(os.environ["OUT"])
sys.path.insert(0, str(V1 / "code"))
import vp_common as C, propose as pr, veval as ev

S = "confirm"
QS, PS = ("q0", "q2", "qG"), ("Amax", "Anchor")
BINS = ("one", "two60", "long")
BASE = dict(N0=dict(FP=4488, outside=193568, FN=299, short_E=453), R=dict(FP=4423, outside=187263, FN=289, short_E=452),
            q0=dict(FP=4349, outside=179387, FN=303, short_E=453))


def width_bin(w):
    return "one" if w == 1 else "two60" if w <= 60 else "long"


def pick(a, segs, old, rule):
    """One point per segment. Anchor: surviving original peak with the highest A (earliest on ties), else Amax."""
    out, surv = [], []
    for s, e in segs:
        inside = [p for p in old if s <= p < e]
        surv.append(inside)
        out.append(min(inside, key=lambda t: (-a[t], t)) if rule == "Anchor" and inside else s + int(np.argmax(a[s:e])))
    return out, surv


def measure(truth, T, segs, peaks):
    y = np.zeros(T, bool); m = np.zeros(T, bool)
    for s, e in truth: y[s:e] = True
    for s, e in segs: m[s:e] = True
    cov = [bool(m[s:e].any()) for s, e in truth]
    ex = [any(s <= p < e for p in peaks) for s, e in truth]
    c = Counter(alerts=len(segs), FP=sum(not y[s:e].any() for s, e in segs), outside=int((m & ~y).sum()),
                FN=cov.count(False), events=len(truth), missed_all=int(bool(truth) and not any(cov)))
    for (s, e), i, j in zip(truth, cov, ex):
        b = width_bin(e - s)
        for n in (b, "short") if b != "long" else (b,):
            c[n + "_N"] += 1; c[n + "_C"] += i; c[n + "_E"] += j
    return c, cov, ex


def lineage(old, new):
    c = Counter()
    links = [[i for i, (a, b) in enumerate(old) if a < e and s < b] for s, e in new]
    back = [sum(i in l for l in links) for i in range(len(old))]
    for (s, e), l in zip(new, links):
        c["new_born"] += not l; c["merged"] += len(l) > 1
        c["extended"] += bool(l) and (s < min(old[i][0] for i in l) or e > max(old[i][1] for i in l))
        c["shortened"] += bool(l) and (s > min(old[i][0] for i in l) or e < max(old[i][1] for i in l))
        c["same"] += len(l) == 1 and (s, e) == tuple(old[l[0]])
    c["vanished"] = back.count(0); c["split"] = sum(b > 1 for b in back)
    return c, links


def main():
    seal = ev.side_unchanged(S)
    man = {r["key"]: r for r in csv.DictReader(open(V1 / "private/synth" / S / "manifest.csv")) if r["type"] == "T"}
    truth = defaultdict(list)
    for r in csv.DictReader(open(V1 / "private/synth" / S / "events_T.csv")):
        truth[r["key"]].append((int(r["start"]), int(r["end"])))
    tot, line, rows = defaultdict(Counter), defaultdict(Counter), []
    for k in sorted(man):
        z = C.load_npz(V1 / "private/pred" / S / f"{k}.npz"); n = C.load_npz(V1 / "private/n0" / S / f"{k}.npz")
        a, T, v, tr = n["a"], len(n["a"]), man[k]["variant"], sorted(truth[k])
        e = z["e__R"]; up, dn = int((e == 1).sum()), int((e == -1).sum())
        act = "both" if up and dn else "up_only" if up else "down_only" if dn else "none"
        for d in C.DIRECTIONS:
            H = z["H__R__" + d]
            for al in ("0.1", "0.01", "0.001"):
                sfx = f"{d}__{al}"
                old, op = [tuple(x) for x in n["seg__" + sfx].tolist()], n["peak__" + sfx].tolist()
                c0, cov0, ex0 = measure(tr, T, old, op)
                q = dict(q0=float(n["thr__" + sfx]), q2=float(z["thr__R__" + sfx]))
                q["qG"] = max(q["q0"], q["q2"]) if act == "down_only" else q["q2"]
                groups = [("ALL", "ALL"), ("variant", v), ("actions", act), ("variant_group", "T0" if v == "T0" else "T1-T7")]
                for g in groups: tot[(d, al, "N0", "N0") + g].update(c0)
                for qn in QS:
                    sg, pk = C.runs_at(H, a, q[qn]); sg = [tuple(x) for x in sg.tolist()]
                    if qn == "q2": assert sg == [tuple(x) for x in z["seg__R__" + sfx].tolist()] and pk.tolist() == z["peak__R__" + sfx].tolist()
                    lin, links = lineage(old, sg)
                    on = H > q[qn]; was = n["H__" + d] > q["q0"]; same = H == n["H__" + d]
                    lin.update(on_same_H=int((on & ~was & same).sum()), off_same_H=int((~on & was & same).sum()),
                               on_changed_H=int((on & ~was & ~same).sum()), off_changed_H=int((~on & was & ~same).sum()))
                    for g in groups: line[(d, al, qn) + g].update(lin)
                    for rule in PS:
                        p, surv = pick(a, sg, op, rule)
                        c, cov, ex = measure(tr, T, sg, p)
                        c["old_peaks"] = len(op); c["old_peaks_inside"] = sum(map(len, surv)); c["old_peaks_chosen"] = len(set(op) & set(p))
                        extra = [t for s_ in surv for t in s_ if t not in set(p)]
                        _, _, exs = measure(tr, T, sg, p + extra)
                        c["survivor_extra_points"] = len(extra); c["survivor_extra_events"] = sum(exs) - sum(ex)
                        for j, (s, en) in enumerate(tr):
                            b = width_bin(en - s)
                            if ex0[j] != ex[j]:
                                c[f"{b}_{'lost' if ex0[j] else 'gained'}"] += 1
                                i = next((i for i, (x, y) in enumerate(sg) if x < en and s < y), None)
                                info = dict(cause="alarm_gone") if i is None else {}
                                if ex0[j] and i is not None:
                                    own = next(t for t in op if s <= t < en); inside = sg[i][0] <= own < sg[i][1]
                                    r = p[i]; src = next((x for x in links[i] if old[x][0] <= r < old[x][1]), None)
                                    ownseg = next(x for x, (x0, x1) in enumerate(old) if x0 <= own < x1)
                                    info = dict(cause="old_peak_outside_new_mask" if not inside else "taken_by_other_old_segment" if src not in (None, ownseg)
                                                else "taken_by_newly_alarmed_point" if src is None else "taken_within_own_segment",
                                                joined_old_segments=len(links[i]), chosen_is_original_peak=int(r in op),
                                                A_tie=int(a[r] == a[own]))
                                rows.append(dict(direction=d, alpha=al, threshold=qn, peaks=rule, unit=f"{man[k]['family']}:{man[k]['base']}",
                                                 variant=v, event=j, width=en - s, change="lost" if ex0[j] else "gained", actions=act, **info))
                        for g in groups: tot[(d, al, qn, rule) + g].update(c)
    G = ("ALL", "ALL")
    for name, cell in (("N0", ("N0", "N0")), ("R", ("q2", "Amax")), ("q0", ("q0", "Amax"))):
        got = tot[("Bi", "0.1") + cell + G]
        assert all(got[c] == x for c, x in BASE[name].items()), (name, {c: got[c] for c in BASE[name]})
    r = tot[("Bi", "0.1", "q2", "Amax") + G]
    assert [r["one_lost"] + r["two60_lost"], r["one_gained"] + r["two60_gained"]] == [5, 4]
    assert [tot[("Bi", "0.1") + c + ("variant", "T0")]["FP"] for c in (("N0", "N0"), ("q2", "Amax"))] == [851, 890]
    cols = ["alerts", "FP", "outside", "FN", "missed_all", "events"] + [f"{b}_{x}" for b in ("one", "two60", "short", "long") for x in "NCE"] + \
           [f"{b}_{x}" for b in BINS for x in ("lost", "gained")] + ["old_peaks", "old_peaks_inside", "old_peaks_chosen", "survivor_extra_points", "survivor_extra_events"]
    lc = "same extended shortened merged split vanished new_born on_same_H off_same_H on_changed_H off_changed_H".split()

    def save(name, fields, data):
        with open(OUT / "public" / name, "x", newline="") as f:
            w = csv.DictWriter(f, fields, restval="", lineterminator="\n"); w.writeheader(); w.writerows(data)
    save("replay.csv", ["direction", "alpha", "threshold", "peaks", "level", "group"] + cols,
         [dict(zip(("direction", "alpha", "threshold", "peaks", "level", "group"), k), **{c: x[c] for c in cols}) for k, x in tot.items()])
    save("segments.csv", ["direction", "alpha", "threshold", "level", "group"] + lc,
         [dict(zip(("direction", "alpha", "threshold", "level", "group"), k), **{c: x[c] for c in lc}) for k, x in line.items()])
    save("lost.csv", "direction alpha threshold peaks unit variant event width change actions cause joined_old_segments chosen_is_original_peak A_tie".split(), rows)

    # candidate funnel for T4/T5, target = a true peak the anchor did not hit, both peaks inside one N0 segment
    sent = set()
    with open(V1 / "private/queue" / S / "P.jsonl") as f:
        for l in f:
            q = json.loads(l); sent.add((q["key"], q["alarm_id"]))
    fun = defaultdict(Counter)
    steps = ("in_segment", "local_max", "within_96", "spacing", "top3", "sent")
    for k, pairs in ev.t45_changes(S).items():
        n = C.load_npz(V1 / "private/n0" / S / f"{k}.npz"); a, seg, pk = n["a"], n["seg__Bi__0.1"].tolist(), n["peak__Bi__0.1"].tolist()
        for c1, c2 in pairs:
            hit = [i for i, (s, e) in enumerate(seg) if s < c1[1] and c1[0] < e and s < c2[1] and c2[0] < e]
            f = fun[man[k]["variant"], c2[0] - c1[1]]; f["pairs"] += 1
            if not hit: continue
            i = hit[0]; s, e = seg[i]; p = pk[i]; lm = pr.local_maxima(a, s, e); cand = pr.p_candidates(a, s, e, p)
            one = any(c[0] <= p < c[1] for c in (c1, c2)); f["anchor_on_a_peak"] += one
            ok = [[True, bool(m := [t for t in lm if c[0] <= t < c[1]]), any(abs(t - p) <= 96 for t in m), any(2 <= abs(t - p) <= 96 for t in m),
                   any(t in cand for t in m), any(t in cand for t in m) and (k, i) in sent] for c in (c1, c2) if not c[0] <= p < c[1]]
            for j, st in enumerate(steps):
                x = any(all(o[:j + 1]) for o in ok); f[st] += x; f["both_possible_" + st] += x and one
    fc = ["pairs", "anchor_on_a_peak"] + list(steps) + ["both_possible_" + s for s in steps]
    save("funnel.csv", ["variant", "gap"] + fc, [dict(variant=v, gap=g, **{c: x[c] for c in fc}) for (v, g), x in sorted(fun.items())])
    (OUT / "public/receipt.json").write_text(json.dumps(dict(utc=C.utc(), stage="v1 confirm", v1_prediction_seal=seal["seal_sha256"], status="REPRODUCED",
        baseline=BASE, code_sha256=C.sha_file(__file__), outputs={p.name: C.sha_file(p) for p in sorted((OUT / "public").glob("*.csv"))}), indent=1) + "\n")

    print("cell          FP outside   FN | one 2-60 long short E | lost/gained short | T0 FP outside | extra pts(+events)")
    for c in [("N0", "N0")] + [(q, p) for q in QS for p in PS]:
        x, t = tot[("Bi", "0.1") + c + G], tot[("Bi", "0.1") + c + ("variant", "T0")]
        print(*c, x["FP"], x["outside"], x["FN"], "|", x["one_E"], x["two60_E"], x["long_E"], x["short_E"], "|", x["one_lost"] + x["two60_lost"], x["one_gained"] + x["two60_gained"],
              "|", t["FP"], t["outside"], "|", x["survivor_extra_points"], x["survivor_extra_events"], "| C", x["one_C"], x["two60_C"], x["long_C"], "miss", x["missed_all"])
    print("actions", {a: (tot[("Bi", "0.1", "qG", "Anchor", "actions", a)]["FP"], tot[("Bi", "0.1", "N0", "N0", "actions", a)]["FP"]) for a in ("down_only", "up_only", "both", "none")})
    for q in QS: print(q, dict(line[("Bi", "0.1", q) + G]))
    for x in rows:
        if x["direction"] == "Bi" and x["alpha"] == "0.1" and x["threshold"] in ("q2", "qG") and x["change"] == "lost": print({c: x[c] for c in x if c not in ("direction", "alpha")})
    for (v, g), x in sorted(fun.items()): print(v, g, {c: x[c] for c in fc[:8]}, "both", x["both_possible_top3"], x["both_possible_sent"])


main()
