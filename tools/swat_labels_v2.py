"""Conservative SWaT raw-label parsing and window accounting."""

import numpy as np

WINDOW = 224


def map_labels(raw_tokens, policy):
    """Map tokens to int8 labels: normal=0, attack=1, unknown=-1."""
    if policy not in ("main", "conservative"):
        raise ValueError("policy must be 'main' or 'conservative'")
    out = []
    for raw in raw_tokens:
        token = raw.strip()
        folded = token.casefold()
        if folded == "normal":
            out.append(0)
        elif folded == "attack" or token == "A ttack":
            out.append(1 if folded == "attack" or policy == "main" else -1)
        else:
            raise ValueError(f"unknown label token: {token!r}")
    return np.asarray(out, dtype=np.int8)


def component_events(labels, ts):
    """Return contiguous non-normal components; unknowns censor their component."""
    labels = np.asarray(labels)
    ts = np.asarray(ts)
    if labels.ndim != 1 or ts.ndim != 1 or len(labels) != len(ts):
        raise ValueError("labels and timestamps must be equal-length vectors")
    events = []
    start = None
    for i, label in enumerate(labels):
        split = start is not None and (label == 0 or ts[i] != ts[i - 1] + 1)
        if split:
            events.append((start, i))
            start = None
        if label != 0 and start is None:
            start = i
    if start is not None:
        events.append((start, len(labels)))
    return [
        {"id": i, "start": a, "end": b,
         "timestamp_start": int(ts[a]), "timestamp_end_exclusive": int(ts[b - 1]) + 1,
         "censored": bool(np.any(labels[a:b] == -1))}
        for i, (a, b) in enumerate(events)
    ]


def _coverage(labels, ts, events, starts, fixed_union):
    valid_events = [e for e in events if not e["censored"]]
    direct_unknown = context = valid_normal = valid_attack = ambiguous = 0
    eligible = set()
    valid_union = np.zeros(len(labels), dtype=bool)
    for s in starts:
        s = int(s)
        e = s + WINDOW
        touched_unknown = bool(np.any(labels[s:e] == -1))
        censored_context = any(max(s, c["start"]) < min(e, c["end"]) for c in events if c["censored"])
        if touched_unknown:
            direct_unknown += 1
        if censored_context and not touched_unknown:
            context += 1
        if touched_unknown or censored_context:
            continue
        valid_union[s:e] = True
        intersects = False
        is_attack = False
        for event in valid_events:
            inter = max(0, min(e, event["end"]) - max(s, event["start"]))
            if inter:
                intersects = True
            union_len = WINDOW + (event["end"] - event["start"]) - inter
            if inter / union_len >= .1:
                eligible.add(event["id"])
                is_attack = True
        if is_attack:
            valid_attack += 1
        elif intersects:
            ambiguous += 1
        else:
            valid_normal += 1
    def point_counts(union):
        return {"points": int(union.sum()), "normal": int(np.sum(union & (labels == 0))),
                "attack": int(np.sum(union & (labels == 1))),
                "unknown": int(np.sum(union & (labels == -1)))}

    fixed = point_counts(fixed_union)
    valid = point_counts(valid_union)
    result = {"window_count": len(starts), "valid_normal_windows": valid_normal,
            "valid_attack_windows": valid_attack, "iou_ambiguous_windows": ambiguous,
            "rejected_unknown_windows": direct_unknown, "rejected_context_windows": context,
            "eligible_event_ids": sorted(eligible), "eligible_event_count": len(eligible),
            "zero_intersection_normal_windows": valid_normal,
            "fixed_union_points": fixed["points"], "fixed_union_normal_points": fixed["normal"],
            "fixed_union_attack_points": fixed["attack"], "fixed_union_unknown_points": fixed["unknown"],
            "valid_union_points": valid["points"], "valid_union_normal_points": valid["normal"],
            "valid_union_attack_points": valid["attack"], "valid_union_unknown_points": valid["unknown"]}
    result["coverage_sufficient"] = len(eligible) >= 3 and valid_normal > 0
    return result


def summarize_policy(labels, ts, fullgrid, sampled_by_blocks):
    labels = np.asarray(labels, dtype=np.int8)
    ts = np.asarray(ts)
    if labels.ndim != 1 or ts.ndim != 1 or len(labels) != len(ts):
        raise ValueError("labels and timestamps must be equal-length vectors")
    events = component_events(labels, ts)
    censored = [e for e in events if e["censored"]]
    fullgrid = [int(s) for s in fullgrid]
    if sampled_by_blocks and isinstance(sampled_by_blocks[0], dict):
        block_full = [[int(s) for s in b.get("all_starts", [])] for b in sampled_by_blocks]
        blocks = [[int(s) for s in b["sampled_starts"]] for b in sampled_by_blocks]
    else:
        blocks = [[int(s) for s in block] for block in sampled_by_blocks]
        block_full = None
    sampled = [s for block in blocks for s in block]
    for s in fullgrid + sampled:
        if s < 0 or s + WINDOW > len(labels):
            raise ValueError("window start outside label vector")
    sampled_union = np.zeros(len(labels), dtype=bool)
    for s in sampled:
        sampled_union[s:s + WINDOW] = True
    full_union = np.zeros(len(labels), dtype=bool)
    for s in fullgrid:
        full_union[s:s + WINDOW] = True
    halves = []
    for i in range(0, len(blocks), 2):
        starts = [s for block in blocks[i:i + 2] for s in block]
        half_union = np.zeros(len(labels), dtype=bool)
        for s in starts:
            half_union[s:s + WINDOW] = True
        halves.append(_coverage(labels, ts, events, starts, half_union))
    valid_events = [e for e in events if not e["censored"]]
    result = {"events": events,
            "event_counts": {"potential": len(events), "valid": len(valid_events),
                             "censored": len(censored),
                             "potential_ids": [e["id"] for e in events],
                             "valid_ids": [e["id"] for e in valid_events],
                             "censored_ids": [e["id"] for e in censored]},
            "event_denominator": len(valid_events),
            "horizon_point_counts": {"total": len(labels), "normal": int(np.sum(labels == 0)),
                                     "attack": int(np.sum(labels == 1)),
                                     "unknown": int(np.sum(labels == -1))},
            "censored_event_ids": [e["id"] for e in censored],
            "censored_event_spans": [{"id": e["id"], "start": e["start"], "end": e["end"],
                                       "timestamp_start": e["timestamp_start"],
                                       "timestamp_end_exclusive": e["timestamp_end_exclusive"]}
                                      for e in censored],
            "full": _coverage(labels, ts, events, fullgrid, full_union),
            "sampled": _coverage(labels, ts, events, sampled, sampled_union), "halves": halves,
            "sampled_half_horizon_denominators": ([sum(len(b) for b in block_full[i:i + 2])
                                                      for i in range(0, len(block_full), 2)]
                                                     if block_full is not None else None),
            "sampled_half_selected_window_denominators": [sum(len(b) for b in blocks[i:i + 2])
                                                           for i in range(0, len(blocks), 2)]}
    result["coverage_sufficient"] = (result["full"]["coverage_sufficient"] and
                                      result["sampled"]["coverage_sufficient"] and
                                      bool(halves) and all(h["coverage_sufficient"] for h in halves))
    return result


def alias_ranges(raw_tokens, ts):
    """Describe consecutive exact alias runs without retaining unrelated raw text."""
    ts = np.asarray(ts)
    if len(raw_tokens) != len(ts):
        raise ValueError("tokens and timestamps must have equal length")
    is_alias = [token.strip() == "A ttack" for token in raw_tokens]

    def neighbor(i, before):
        if i < 0 or i >= len(ts):
            return "BOUNDARY"
        if before and i + 1 < len(ts) and ts[i + 1] != ts[i] + 1:
            return "GAP"
        if not before and i > 0 and ts[i] != ts[i - 1] + 1:
            return "GAP"
        t = raw_tokens[i].strip()
        if t.casefold() == "normal":
            return "normal"
        if t.casefold() == "attack":
            return "attack"
        if t == "A ttack":
            return "alias"
        return "UNKNOWN"

    out = []
    i = 0
    while i < len(ts):
        if not is_alias[i]:
            i += 1
            continue
        a = i
        i += 1
        while i < len(ts) and is_alias[i] and ts[i] == ts[i - 1] + 1:
            i += 1
        out.append({"start": a, "end": i, "timestamp_start": int(ts[a]),
                    "timestamp_end_exclusive": int(ts[i - 1]) + 1,
                    "before": neighbor(a - 1, True), "after": neighbor(i, False)})
    return out
