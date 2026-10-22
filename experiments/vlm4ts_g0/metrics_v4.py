"""CPU-only accounting for fixed-budget VLM4TS candidate experiments.

All intervals use half-open [start, end) coordinates. A candidate credits an
event only when its scored interval overlaps the event and its full input
support is contained by the event's eligible core (relation events) or test
segment (univariate events). This conservative rule prevents boundary support
from being presented as an event hit.
"""
from collections import defaultdict


def _overlap(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def account(candidates_by_method, events, test_segment, normal_segments=(), slots=16,
            native_intervals=(), univariate_min_overlap=56):
    """Return auditable event, sham, false-proposal, boundary and native metrics.

    Candidate rows need start/end and optionally support_start/support_end,
    slot, sham. Events need id/start/end/kind (relation|univariate), optionally
    eligible_start/eligible_end. Candidate lists are precomputed; this function
    never ranks or selects candidates.
    """
    seg = {"start": test_segment[0], "end": test_segment[1]}
    methods = list(candidates_by_method)
    clipped_native = []
    native_original = []
    for row in native_intervals:
        orig = dict(row)
        native_original.append(orig)
        clipped = dict(row)
        clipped["original_start"], clipped["original_end"] = row["start"], row["end"]
        clipped["start"] = max(seg["start"], row["start"])
        clipped["end"] = min(seg["end"], row["end"])
        if clipped["start"] < clipped["end"]:
            clipped_native.append(clipped)

    ev_hits = {m: {} for m in methods}
    event_rows = []
    for event in events:
        core = (seg if event["kind"] == "univariate" else
                {"start": event.get("eligible_start", event["start"]),
                 "end": event.get("eligible_end", event["end"])})
        credited = {}
        for method in methods:
            rows = candidates_by_method[method][:slots]
            hits = [c for c in rows if
                    (min(c["end"],event["end"])-max(c["start"],event["start"]) >= univariate_min_overlap
                     if event["kind"] == "univariate" else _overlap(c,event)) and
                    c.get("support_start", c["start"]) >= core["start"] and
                    c.get("support_end", c["end"]) <= core["end"]]
            credited[method] = bool(hits)
            ev_hits[method][event["id"]] = bool(hits)
        event_rows.append({"event_id": event["id"], "kind": event["kind"],
                           "hits": credited,
                           "gained_vs_B0": {m: credited[m] and not credited.get("B0", False) for m in methods},
                           "lost_vs_B0": {m: credited.get("B0", False) and not credited[m] for m in methods}})

    sham = {m: sum(bool(c.get("sham", False)) for c in candidates_by_method[m][:slots]) for m in methods}
    eligible_points = sum(max(0, min(seg["end"], b) - max(seg["start"], a)) for a, b in normal_segments)
    false = {}
    for m in methods:
        n = 0
        for c in candidates_by_method[m][:slots]:
            if not any(_overlap(c, e) for e in events) and any(c["start"]>=a and c["end"]<=b for a,b in normal_segments):
                n += 1
        false[m] = 1000 * n / eligible_points if eligible_points else None
    boundary = {m: [dict(c) for c in candidates_by_method[m][:slots]
                    if any(_overlap(c, e) and
                           (c.get("support_start", c["start"]) < e.get("eligible_start", e["start"]) or
                            c.get("support_end", c["end"]) > e.get("eligible_end", e["end"]))
                           for e in events)] for m in methods}
    return {"events": event_rows, "sham_overlaps": sham,
            "normal_false_proposals_per_1000": false,
            "eligible_normal_points": eligible_points,
            "uncredited_boundary_candidates": boundary,
            "native_intervals_original": native_original,
            "native_intervals_clipped": clipped_native}
