"""Private paired replay adapter. No endpoints, prompts, images, identities or answer text emitted."""
from collections import defaultdict, Counter
from schema6 import history, restore_h, require, ticket

ARMS = ("OFF", "ON", "OFF_REPEAT")


def fingerprint(base_body, image_digest, runtime):
    """Canonical base body must include every sampling field and original messages."""
    require(not set(base_body).intersection({"guided_json", "response_format",
            "structured_outputs","extra_body"}), "pass full flattened baseline without schema")
    require(type(image_digest) is str and len(image_digest)==64 and
            all(x in "0123456789abcdef" for x in image_digest), "image SHA")
    require(all(k in runtime for k in ("model","processor","template","server","hardware",
                                       "precision","kv","backend")), "runtime")
    return ticket("H6", base_body, image_digest, runtime)


def ids(row, fence=True):
    if row["status"] != 200:
        return "technical", ()
    try:
        return restore_h(row["text"], row["finish"], row["start"], row["reverse"], fence)
    except (ValueError, RecursionError, TypeError):
        return "invalid", ()


def join(records, schedule):
    """schedule[qid]=(private_pair_id, start, reverse, base_fingerprint).
    Host independently validates raw request digests and the three physical dispatches.
    """
    require(len(schedule) > 0, "empty schedule")
    wanted = {(q, a) for q in schedule for a in ARMS}
    seen = set()
    pairs = defaultdict(dict)
    for row in records:
        q, arm = row["qid"], row["arm"]
        require((q, arm) in wanted, "unknown or duplicate")
        wanted.remove((q, arm))
        pair, start, rev, fp = schedule[q]
        require(type(rev) is bool and rev is row["reverse"] and type(start) is int and
                type(row["start"]) is int and start >= 0 and start == row["start"] and
                row["fingerprint"] == fp, "body, runtime or axis")
        expected = history() if arm == "ON" else None
        require(row["schema"] == expected and row["cached"] is False, "wrong treatment")
        require(row["receipt"] and row["receipt"] not in seen, "reused dispatch")
        seen.add(row["receipt"])
        require(rev not in pairs[pair, arm], "duplicate direction")
        pairs[pair, arm][rev] = (ids(row), ids(row, fence=False))
    require(not wanted, "absent receipt")
    out = {}
    for (pair, arm), views in pairs.items():
        require(set(views) == {False, True}, "missing direction")
        a, b = [views[rev][0] for rev in (False, True)]
        valid = all(v[0] in ("points","none","uncertain") for v in (a, b))
        out[pair, arm] = dict(valid=valid, kinds=(a[0], b[0]), forward=a[1], reverse=b[1],
                              direct=all(v[1][0] in ("points","none","uncertain")
                                         for v in views.values()),
                              common=tuple(i for i in a[1] if valid and i in b[1]))
    return out


def transitions(out, compare="ON"):
    """Disjoint format transitions, plus semantic disagreement on common-valid pairs."""
    require(compare in ("ON", "OFF_REPEAT"), "arm")
    counts = Counter()
    for pair, arm in out:
        if arm != "OFF":
            continue
        a, b = out[pair, arm], out[pair, compare]
        counts[f"valid_{int(a['valid'])}{int(b['valid'])}"] += 1
        if a["valid"] and b["valid"]:
            counts["changed"] += int(any(a[k] != b[k] for k in ("kinds","forward","reverse")))
            counts["changed_common"] += int(a["common"] != b["common"])
    return dict(counts)
