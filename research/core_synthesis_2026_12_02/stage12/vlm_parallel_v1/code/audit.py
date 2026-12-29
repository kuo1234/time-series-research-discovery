"""Does the model look at the image?  PROMPTS.md section 4.2 (per split and task, at most 16 sent questions).

    python audit.py select --stage dev            # SHA256("audit|task|question_id|62101") ascending, <=16 per task
    python audit.py render --stage dev            # R: B1/B2 swapped (audit_swap); P: cyclic IDs re-drawn
                                                  #    (audit_cycle; one ID -> the same image, i.e. a replay)
    python ask_local.py --stage dev --task R --variant audit_swap  --qids private/audit/dev/R_qids.txt
    python ask_local.py --stage dev --task R --variant audit_repeat --qids private/audit/dev/R_qids.txt
    python ask_local.py --stage dev --task P --variant audit_cycle --qids private/audit/dev/P_qids.txt
    python ask_local.py --stage dev --task P --variant audit_repeat --qids private/audit/dev/P_qids.txt
    python audit.py consistency --stage dev       # -> private/audit/<stage>/consistency.csv + summary.json

Restored comparisons only (R: e and b1/b2 swapped back; P: action and coordinate); never used to vote or to
fill a main answer.  "Sent" = the main question has a finished first flow in the answer log.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import parse as P

SALT = 62101
MAX = 16
TASKS = ("R", "P")
ALT = {"R": "audit_swap", "P": "audit_cycle"}


def root():
    return Path(os.environ["VWORK"])


def audit_rank(task, qid):
    return hashlib.sha256(f"audit|{task}|{qid}|{SALT}".encode("ascii")).hexdigest()


def select(stage, vw=None):
    vw = Path(vw or root())
    d = vw / "private" / "audit" / stage
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in TASKS:
        rows = P.index_rows(P.load_jsonl(vw / "private" / "answers" / stage / f"{t}.jsonl"))
        sent = sorted({r["question_id"] for r in rows if r["variant"] == "main"})
        pick = sorted(sent, key=lambda q: (audit_rank(t, q), q))[:MAX]
        p = d / f"{t}_qids.txt"
        if p.exists() and p.read_text().split() != pick:
            raise RuntimeError(f"audit selection changed for {t}; refusing to overwrite")
        p.write_text("".join(q + "\n" for q in pick))
        out[t] = pick
        print("AUDIT_SELECT", t, len(pick), "of", len(sent))
    return out


def render(stage, workers):
    import render as RD
    d = root() / "private" / "audit" / stage
    for t in TASKS:
        q = set((d / f"{t}_qids.txt").read_text().split())
        if q:
            rows = RD.render_queue(stage, t, ALT[t], workers, q)
            print("AUDIT_RENDER", t, ALT[t], len(rows))


def _norm(row, task):
    """Restored decision of one index row: R -> (e, b1, b2, extra) in main order (index rows are already
    swapped back for audit_swap); P -> (action, add_t, choice kind, recovery) with IDs resolved to coordinates."""
    if row is None:
        return None
    if task == "R":
        return dict(e=int(row["e"]), triple=(row["b1"], row["b2"], row["extra"]))
    m = json.loads(row["id_map"]) if isinstance(row["id_map"], str) else row["id_map"]
    c = row["choice"]
    ct = m.get(c, c) if c else None
    return dict(add_t=row["add_t"], choice_t=ct, recovery=row["recovery"])


def consistency(stage, vw=None):
    vw = Path(vw or root())
    d = vw / "private" / "audit" / stage
    rows, summ = [], {}
    for t in TASKS:
        qf = d / f"{t}_qids.txt"
        if not qf.exists():
            continue
        q = qf.read_text().split()
        idx = {(r["question_id"], r["variant"]): r
               for r in P.index_rows(P.load_jsonl(vw / "private" / "answers" / stage / f"{t}.jsonl"))}
        for kind in (ALT[t], "audit_repeat"):
            for qid in q:
                m, v = idx.get((qid, "main")), idx.get((qid, kind))
                a, b = _norm(m, t), _norm(v, t)
                r = dict(task=t, question_id=qid, kind=kind, main_status=m["status"] if m else "missing",
                         alt_status=v["status"] if v else "missing",
                         same_image=int(bool(m and v and m["image_sha256"] == v["image_sha256"])))
                if t == "R":
                    r.update(main_e=a["e"] if a else "", alt_e=b["e"] if b else "",
                             same_e=int(bool(a and b and a["e"] == b["e"])),
                             sign_flip=int(bool(a and b and a["e"] * b["e"] == -1)),
                             same_fields=int(bool(a and b and a["triple"] == b["triple"])))
                else:
                    r.update(main_add=a["add_t"] if a else "", alt_add=b["add_t"] if b else "",
                             same_action=int(bool(a and b and (a["add_t"] is None) == (b["add_t"] is None))),
                             same_coord=int(bool(a and b and a["add_t"] == b["add_t"])),
                             same_choice=int(bool(a and b and (a["choice_t"], a["recovery"]) ==
                                                  (b["choice_t"], b["recovery"]))))
                r.update(main_abstain=int(r["main_status"] == "abstain_valid"),
                         alt_abstain=int(r["alt_status"] == "abstain_valid"),
                         error=int(r["main_status"] not in ("ok", "abstain_valid") or
                                   r["alt_status"] not in ("ok", "abstain_valid")))
                rows.append(r)
            sub = [r for r in rows if r["task"] == t and r["kind"] == kind]
            both = [r for r in sub if r["main_status"] != "missing" and r["alt_status"] != "missing"]
            key = "same_e" if t == "R" else "same_coord"
            summ[f"{t}/{kind}"] = dict(n=len(sub), compared=len(both),
                                       agree=sum(r[key] for r in both),
                                       agree_rate=(sum(r[key] for r in both) / len(both)) if both else None,
                                       sign_flip=sum(r.get("sign_flip", 0) for r in both),
                                       abstain_main=sum(r["main_abstain"] for r in both),
                                       abstain_alt=sum(r["alt_abstain"] for r in both),
                                       errors=sum(r["error"] for r in both),
                                       same_image=sum(r["same_image"] for r in both))
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(d / "consistency.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k, "")) for k in cols})
    (d / "summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True) + "\n")
    print("AUDIT_CONSISTENCY", json.dumps(summ, sort_keys=True))
    return rows, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("select", "render", "consistency"))
    ap.add_argument("--stage", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.stage == "U":
        raise SystemExit("no audit re-asks on U (PROMPTS section 4.3)")
    {"select": lambda: select(a.stage), "render": lambda: render(a.stage, a.workers),
     "consistency": lambda: consistency(a.stage)}[a.mode]()


if __name__ == "__main__":
    main()
