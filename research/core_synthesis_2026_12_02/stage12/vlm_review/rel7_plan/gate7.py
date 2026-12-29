"""Private, label-free REL7 exchange prototype. Python 3.10+, standard library.
Receipts must already be joined to a verified private image/request roster.
Never pass synthetic truth, source, panel or an oracle to decide().
"""
import json
from itertools import product
from dataclasses import dataclass
from legal import Edit, File, choose, need, reasons, track

WORDS = ("DEPARTURE", "USUAL", "UNSURE")
SCHEMA = {"type": "object", "properties": {"state": {"type": "string", "enum": list(WORDS)}},
          "required": ["state"], "additionalProperties": False}
PROMPT = (
    "Inspect the curve at the single pointer in the visible strip. "
    "Use the rest of this curve as context. A sharp but recurring pattern can be usual. "
    "DEPARTURE means this location visibly departs from that context. "
    "USUAL means the local trace clearly fits it. "
    "Use UNSURE if ambiguous, hidden or insufficient context. "
    'Return only {"state":"DEPARTURE"}, {"state":"USUAL"} or {"state":"UNSURE"}.'
)
MODES = ("E7", "P_ONLY", "D_ONLY", "BOTH_POS", "VIS", "E7_VIS", "O")
DIRECTIONS = ("forward", "reverse")
ENDPOINTS = ("p", "d")
KEYS = tuple(product(ENDPOINTS, DIRECTIONS))


@dataclass(frozen=True)
class Reply:
    text: str
    finish: str
    ok: bool


def parse(reply):
    if not isinstance(reply, Reply) or reply.ok is not True or reply.finish != "stop":
        return "INVALID"
    if type(reply.text) is not str or len(reply.text) > 1024:
        return "INVALID"

    def unique(pairs):
        need(len(pairs) == 1 and pairs[0][0] == "state", "invalid keys")
        return dict(pairs)
    try:
        obj = json.loads(reply.text, object_pairs_hook=unique)
        if type(obj) is dict and obj["state"] in WORDS:
            return obj["state"]
    except (ValueError, RecursionError):
        pass
    return "INVALID"


def views(e):
    """Private crop indices. Keep plotted ticks/text upright on reversal."""
    need(type(e) is Edit, "edit")
    for role, direction in KEYS:
        j = getattr(e, role)-e.a
        need(0 <= j <= 60, "outside crop")
        yield (role, direction), (j if direction == "forward" else 60-j)


def vote(receipts, mode="E7", visual=False):
    need(mode in MODES and type(visual) is bool, "arm or score")
    need(type(receipts) is dict and set(receipts) == set(KEYS), "incomplete roster")
    state = {k: parse(receipts[k]) for k in KEYS}
    p = all(state["p", t] == "DEPARTURE" for t in DIRECTIONS)
    d = all(state["d", t] == "USUAL" for t in DIRECTIONS)
    # BOTH_POS is a diagnostic for approving p when d is also a departure.
    dpos = all(state["d", t] == "DEPARTURE" for t in DIRECTIONS)
    return {"O": False, "VIS": visual, "E7_VIS": p and d and visual, "E7": p and d,
            "P_ONLY": p, "D_ONLY": d, "BOTH_POS": p and dpos}[mode]


def decide(f: File, slots, z21, z15, receipts, mode="E7"):
    """slots[a] is the original V-ordered list of frozen, fixed-d edits.
    Raises on roster/geometry errors. Caller must record technical failure and keep O.
    receipts[(a, rank)] uses zero-based rank. A failed call is an explicit Reply.
    """
    need(mode in MODES and isinstance(f, File), "file/arm")
    for mapping in (slots, z21, z15):
        need(type(mapping) is dict and set(mapping) == set(f.starts), "window roster")
    roster = {(a, i) for a in f.starts for i in range(len(slots[a]))}
    need(type(receipts) is dict and set(receipts) == roster, "slot roster")
    approved = {a: [] for a in f.starts}
    for a in f.starts:
        v, u = track(z21[a]), track(z15[a])
        row = slots[a]
        need(len(row) <= 2, "too many slots")
        for i,e in enumerate(row):
            need(type(e) is Edit and e.a == a and not reasons(f,e), "illegal")
            others = [x for x in f.part(a) if x != e.d]
            need(others and e.r == min(others, key=lambda x: (abs(x-e.p),x)), "retained")
            need(v[e.p-a] > v[e.d-a], "Z21")
            need(all(abs(e.p-t.p) >= 3 for t in row[:i]), "slot spacing")
            # The trusted host checks the exact V order and frozen donor against REL6.
            visual = u[e.p-a] > u[e.d-a]
            if vote(receipts[a,i], mode, visual):
                approved[a].append(e)
    return choose(f, approved, limit=1, far=True)


def schedule():
    """New call counts only. T1 groups preserve a common background across 4 states."""
    yield "T0_E", 120*2*2*2
    yield "B7", 60*2*2*3
    yield "C7", 120*2*2
    yield "Z7", 60*2*5*2
    yield "T1_E", 60*4*2*2
    yield "T1_ERASE", 60*4*2*2
    yield "REAL_E", (255+343+410)*2*2


if __name__ == "__main__":
    for job, n in schedule():
        print(job,n)
    print("maximum",sum(dict(schedule()).values()))
