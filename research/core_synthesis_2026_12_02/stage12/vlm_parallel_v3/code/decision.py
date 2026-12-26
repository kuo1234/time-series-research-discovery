"""VLM v3 reference decoder for one pair of views. No data or model access.

For L3 the returned integer is a zero-based *slot* in the five displayed
observations. Convert through the sealed slot table, never via a model number.
A caller must preserve both raw statuses even when the action is a fallback.
"""
import json
from pathlib import Path

SCHEMAS = json.loads((Path(__file__).parent / "prompts/schemas.json").read_text(encoding="utf-8"))


def _unique(pairs):
    result = {}
    for k, value in pairs:
        if k in result:
            raise ValueError("duplicate key")
        result[k] = value
    return result


def parse(task, text):
    """Use None for all transport failures. Preserve their cause in the caller."""
    allowed = SCHEMAS[task]["properties"]["answer"]["enum"]
    if text is None:
        return "transport", None
    if not isinstance(text, str):
        return "invalid", None
    try:
        data = json.loads(text, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return "invalid", None
    if not isinstance(data, dict) or set(data) != {"answer"} or data["answer"] not in allowed:
        return "invalid", None
    label = data["answer"]
    return ("abstain" if label == "UNSURE" else "ok"), label


def _check(order, alphabet):
    if not isinstance(order, str) or sorted(order) != sorted(alphabet):
        raise ValueError("invalid sealed display order")


def decide(task, first, second, order=""):
    """Return (reason, action), with fallback 0 for R3/G3 and None for L3.

    order: R3 original physical rows ('Q12' in an arbitrary order); L3
    original slot letters left to right. G3 uses no order string.
    """
    if task == "R3":
        _check(order, "Q12")
    elif task == "L3":
        _check(order, "ABCDE")
    elif task != "G3" or order != "":
        raise ValueError("bad task or order")
    default = None if task == "L3" else 0
    sa, a = parse(task, first)
    sb, b = parse(task, second)
    if sa != "ok" or sb != "ok":
        return f"{sa}/{sb}", default
    if task == "R3":
        def relation(label, layout):
            if label in ("ALL", "DIFFERENT"):
                return label
            return "".join(sorted(layout["ABC".index(letter)] for letter in label))

        left = relation(a, order)
        right = relation(b, order[1:] + order[:1])
        if left != right:
            return "disagree", 0
        return left, {"ALL": -1, "12": 1}.get(left, 0)
    if task == "L3":
        shifted = order[2:] + order[:2]
        i = None if a == "NONE" else order.index(a)
        j = None if b == "NONE" else shifted.index(b)
        if i != j:
            return "disagree", None
        return ("none", None) if i is None else ("slot", i)
    reverse = {"LEFT": "RIGHT", "RIGHT": "LEFT"}.get(b, b)
    if a != reverse:
        return "disagree", 0
    return a, int(a == "TWO")
