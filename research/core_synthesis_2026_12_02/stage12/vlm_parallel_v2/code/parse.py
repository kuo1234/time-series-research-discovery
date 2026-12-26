"""Prompt texts, JSON schemas and the strict reply parser for the local VLM (PROMPTS.md sections 1 and 3).

Pure helpers (no network, no labels).  Also builds `answers_index.csv` from the attempt logs:

    python parse.py index --stage dev        # -> private/answers/<stage>/answers_index.csv

Task kinds: R-type = R, FR, smokeR (b1/b2/extra); P-type = P, FP, smokeP (choice/recovery).
Status: ok | invalid | abstain_valid | no_http | timeout | other (FORMATS.md [VM]).
"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts"
PROMPT_VERSION = "vlm1-prompts-v1"
SALT = 62101
R_TASKS = ("R", "FR", "smokeR")
P_TASKS = ("P", "FP", "smokeP")
R_FIELDS = ("b1", "b2", "extra")
P_FIELDS = ("choice", "recovery")
P_IDS = ("b1", "b2", "b3")


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode("utf-8")).hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def kind(task):
    if task in R_TASKS:
        return "R"
    if task in P_TASKS:
        return "P"
    raise ValueError("unknown task " + repr(task))


def _read(name):
    b = (PROMPTS / name).read_bytes()
    t = b.decode("utf-8")
    assert t.endswith("\n") and not t.endswith("\n\n") and "\r" not in t, name
    return t


def system_text():
    return _read("system.txt")


def user_text(task, ids=()):
    """R: the R block verbatim.  P: the P block with {ids} -> 'b1, b2' (shown IDs in ID order)."""
    if kind(task) == "R":
        return _read("R.txt")
    ids = list(ids)
    if not ids or any(i not in P_IDS for i in ids) or ids != sorted(ids) or len(set(ids)) != len(ids):
        raise ValueError("bad P ids " + repr(ids))
    t = _read("P.txt")
    assert t.count("{ids}") == 1
    return t.replace("{ids}", ", ".join(ids))


def schema(task, ids=()):
    """R: protocol schema as is.  P: template with choice enum = shown IDs + none, unsure."""
    s = json.loads(_read("schema_R.json" if kind(task) == "R" else "schema_P_template.json"))
    if kind(task) == "P":
        ids = list(ids)
        if not ids or any(i not in P_IDS for i in ids):
            raise ValueError("bad P ids " + repr(ids))
        s["properties"]["choice"]["enum"] = ids + ["none", "unsure"]
    return s


def prompt_files_sha():
    return {n: sha((PROMPTS / n).read_bytes())
            for n in ("system.txt", "R.txt", "P.txt", "schema_R.json", "schema_P_template.json")}


# ------------------------------------------------------------------ strict parser
class _Dup(ValueError):
    pass


def _no_dup(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Dup("duplicate key")
    return dict(pairs)


def parse_text(text, task, ids=()):
    """Exactly one complete JSON object (surrounding whitespace allowed), no duplicate keys, no trailing
    text, exactly the schema's keys, every value in its enum.  Returns (obj or None, status, detail)."""
    if text is None or not text.strip():
        return None, "invalid", "EMPTY"
    s = text.strip()
    dec = json.JSONDecoder(object_pairs_hook=_no_dup)
    try:
        obj, end = dec.raw_decode(s)
    except _Dup:
        return None, "invalid", "DUPLICATE_KEY"
    except ValueError:
        return None, "invalid", "NOT_JSON"
    if s[end:].strip():
        return None, "invalid", "TRAILING_TEXT"
    if not isinstance(obj, dict):
        return None, "invalid", "NOT_OBJECT"
    sc = schema(task, ids)
    props = sc["properties"]
    if set(obj) != set(sc["required"]) or set(obj) != set(props):
        return None, "invalid", "KEYS"
    for k, v in obj.items():
        if not isinstance(v, str) or v not in props[k]["enum"]:
            return None, "invalid", "UNKNOWN_CODE:" + k
    if any(v == "unsure" for v in obj.values()):
        return obj, "abstain_valid", "UNSURE"
    return obj, "ok", ""


def r_e(obj):
    """R evidence: only (match,match,no) -> -1 and (mismatch,mismatch,yes) -> +1; anything else 0."""
    if obj is None:
        return 0
    t = (obj["b1"], obj["b2"], obj["extra"])
    return -1 if t == ("match", "match", "no") else 1 if t == ("mismatch", "mismatch", "yes") else 0


def r_consistent(obj):
    """Flag for the 'inconsistent combination' share: both decisive tuples and all-unsure are consistent;
    match/match with extra=yes, mismatch/mismatch with extra=no, and split b1/b2 with a definite extra are not."""
    if obj is None:
        return None
    b1, b2, x = obj["b1"], obj["b2"], obj["extra"]
    if (b1, b2) == ("match", "match"):
        return x != "yes"
    if (b1, b2) == ("mismatch", "mismatch"):
        return x != "no"
    return True


def p_add(obj, id_map):
    """P action: coordinate t added iff choice is a shown ID and recovery == yes; else None (keep anchor only)."""
    if obj is None:
        return None
    c = obj["choice"]
    if c in id_map and obj["recovery"] == "yes":
        return int(id_map[c])
    return None


def swap_back_r(obj):
    return None if obj is None else {"b1": obj["b2"], "b2": obj["b1"], "extra": obj["extra"]}


# ------------------------------------------------------------------ attempt records -> primary decision
def primary(records):
    """records: all attempts for one cache key in attempt order.  The first flow = attempt 1, plus attempt 2
    only when attempt 1 got no HTTP response.  Returns the deciding record or None if the flow is unfinished."""
    recs = sorted(records, key=lambda r: r["attempt"])
    if not recs:
        return None
    r1 = recs[0]
    if r1["attempt"] != 1:
        raise ValueError("missing attempt 1")
    if r1["http_status"] is not None or r1["status"] not in ("no_http", "timeout"):
        return r1
    if len(recs) < 2:
        return None
    return recs[1]


def load_jsonl(p):
    out = []
    if not Path(p).exists():
        return out
    with open(p, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                out.append(json.loads(ln))
    return out


INDEX_COLS = ("task", "question_id", "variant", "cache_key", "attempts", "final_attempt", "status", "detail",
              "http_status", "b1", "b2", "extra", "e", "consistent", "choice", "recovery", "add_t", "id_map",
              "image_sha256")


def index_rows(records):
    by = {}
    for r in records:
        by.setdefault(r["cache_key"], []).append(r)
    rows = []
    for ck, recs in by.items():
        d = primary(recs)
        if d is None:
            continue
        task = d["task"]
        obj = d.get("parsed")
        id_map = d["request"].get("id_map") or {}
        row = dict(task=task, question_id=d["question_id"], variant=d["variant"], cache_key=ck,
                   attempts=len(recs), final_attempt=d["attempt"], status=d["status"], detail=d.get("detail", ""),
                   http_status=d["http_status"], id_map=canon(id_map), image_sha256=d["request"]["image_sha256"])
        if kind(task) == "R":
            o = swap_back_r(obj) if d["variant"] == "audit_swap" else obj
            row.update({k: (o or {}).get(k, "") for k in R_FIELDS})
            row.update(e=r_e(o), consistent=r_consistent(o))
        else:
            row.update(choice=(obj or {}).get("choice", ""), recovery=(obj or {}).get("recovery", ""),
                       add_t=p_add(obj, id_map))
        rows.append(row)
    keys = [(r["question_id"], r["variant"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("two cache keys for one (question_id, variant): mixed settings")
    return sorted(rows, key=lambda r: (r["task"], r["variant"], r["question_id"]))


def write_index(stage, vwork=None):
    vwork = Path(vwork or os.environ["VWORK"])
    d = vwork / "private" / "answers" / stage
    rows = []
    for p in sorted(d.glob("*.jsonl")):
        if p.stem not in R_TASKS + P_TASKS:      # runs.jsonl, quarantine.jsonl
            continue
        recs = load_jsonl(p)
        tasks = {r["task"] for r in recs}
        if tasks and tasks != {p.stem}:
            raise ValueError(f"{p.name}: mixed tasks {sorted(tasks)}")
        rows += index_rows(recs)
    tmp = d / "answers_index.csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, INDEX_COLS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k, "")) for k in INDEX_COLS})
    os.replace(tmp, d / "answers_index.csv")
    return len(rows)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "index" and sys.argv[2] == "--stage":
        print("INDEX_ROWS", write_index(sys.argv[3]))
    else:
        sys.exit(__doc__)
