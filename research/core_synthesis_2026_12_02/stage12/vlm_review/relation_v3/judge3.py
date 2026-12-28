"""REL3 host policy. Decode and restore physical roles before testing consensus."""
import json

VIEWS = ("F0", "F1", "R0", "R1")
ROLES = ("CONT", "FRESH", "REPEAT", "U")
PAIR = ("LINK", "BREAK", "U")


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate key")
    return dict(items)


def restore(payload, view, flip):
    """flip is a private randomized label bit. Reversal changes pixels, not identity."""
    if type(flip) is not int or flip not in (0, 1) or view not in VIEWS:
        raise ValueError("manifest")
    if not isinstance(payload, str):
        raise ValueError("no answer")
    x = json.loads(payload, object_pairs_hook=unique)
    if type(x) is not dict or set(x) != {"A", "B", "pair", "pick"}:
        raise ValueError("schema")
    if x["A"] not in ROLES or x["B"] not in ROLES or x["pair"] not in PAIR or x["pick"] not in ("A","B","TIE","U"):
        raise ValueError("enum")
    a, b = ("B", "A") if flip ^ int(view[1]) else ("A", "B")
    choice = {a: "stay", b: "other", "U": "U", "TIE": "TIE"}[x["pick"]]
    return x[a], x[b], x["pair"], choice


def decide(receipts, flip):
    """Each value is (finish_reason, raw_text). Technical failures keep the slot."""
    if type(flip) is not int or flip not in (0, 1) or set(receipts)-set(VIEWS):
        raise ValueError("manifest")
    if set(receipts) != set(VIEWS):
        return "stay", "missing"
    votes = []
    for view in VIEWS:
        reason, text = receipts[view]
        if reason != "stop":
            return "stay", "unfinished"
        try:
            votes.append(restore(text, view, flip))
        except (TypeError, ValueError, RecursionError):
            return "stay", "invalid"
    if len(set(votes)) != 1:
        return "stay", "conflict"
    a, b, pair, pick = votes[0]
    if pick in ("U", "TIE") or "U" in (a, b, pair):
        return "stay", "abstain"
    if pick == "other" and b == "FRESH" and a in ("CONT", "REPEAT") and pair == "BREAK":
        return "other", "switch"
    if pick == "stay" and a == "FRESH" and b in ("CONT", "REPEAT") and pair == "BREAK":
        return "stay", "support"
    return "stay", "insufficient"


def render_order(view, flip):
    """Roles to annotate as A, B, then panels from left to right in the inset row."""
    if view not in VIEWS or type(flip) is not int or flip not in (0, 1):
        raise ValueError("view")
    roles = ("stay", "other")
    if flip ^ int(view[1]):
        roles = roles[::-1]
    return dict(A=roles[0], B=roles[1], reverse=view[0] == "R", panels=("A", "B"))
