"""Deterministic, data-only construction of the frozen SWaT P2 case set."""

WINDOW = 224
STRIDE = 56
PER_HALF = 12


def _overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


def _midnight_distance(a, b):
    delta = abs(a - b) % 86400
    return min(delta, 86400 - delta)


def _event_ok(event):
    return not event.get("censored_main", event.get("censored", False)) and not event.get(
        "censored_conservative", event.get("censored", False)
    ) and not any(event.get(k, False) for k in (
        "uncertain_component_main", "uncertain_component_conservative",
        "touches_uncertain_main", "touches_uncertain_conservative",
        "uncertain_main", "uncertain_conservative"
    )
    )


def select_cases(events, ts, grid_starts, half_bounds):
    """Return 48 primary windows or an explicit DESIGN_NOT_FEASIBLE result.

    Events use P1d ``start``/``end`` sample offsets and event ``id``. Half
    bounds are ``(start, end)`` half-open sample offsets. All starts must be
    complete members of the supplied P1c grid.
    """
    ts = list(map(int, ts))
    starts = sorted(set(map(int, grid_starts)))
    events = sorted(events, key=lambda e: (e["start"], e["id"]))
    halves = [tuple(map(int, b)) for b in half_bounds]
    if len(halves) != 2:
        raise ValueError("half_bounds must contain exactly two halves")
    valid_events = [e for e in events if _event_ok(e)]
    uncertain = [e for e in events if not _event_ok(e)]
    candidates = []
    denominators = []
    for hidx, (lo, hi) in enumerate(halves):
        half_starts = [s for s in starts if lo <= s and s + WINDOW <= hi
                       and s + WINDOW <= len(ts)
                       and all(ts[i] == ts[i - 1] + 1 for i in range(s + 1, s + WINDOW))]
        local = []
        for ev in valid_events:
            a, b = int(ev["start"]), int(ev["end"])
            if not (lo <= a < b <= hi):
                continue
            choices = []
            for s in half_starts:
                inter = _overlap(s, s + WINDOW, a, b)
                if inter / min(WINDOW, b - a) < .5:
                    continue
                # Uncertain components and any other attack event make a
                # window ambiguous, even when the target itself is valid.
                if any(_overlap(s, s + WINDOW, u["start"], u["end"]) for u in uncertain):
                    continue
                if any(o["id"] != ev["id"] and _overlap(s, s + WINDOW, o["start"], o["end"])
                       for o in events):
                    continue
                choices.append((abs((s + (WINDOW - 1) / 2) - ((a + b - 1) / 2)), s, inter))
            if choices:
                _, s, inter = min(choices)
                local.append({"event": ev, "start": s, "intersection": inter})
        local.sort(key=lambda x: (x["event"]["start"], x["event"]["id"]))
        normal_count = ambiguous_count = uncertain_count = local_positive_count = 0
        for s in half_starts:
            uhit = any(_overlap(s, s + WINDOW, e["start"], e["end"]) for e in uncertain)
            hits = [(e, _overlap(s, s + WINDOW, e["start"], e["end"]))
                    for e in valid_events]
            hits = [(e, x) for e, x in hits if x]
            if uhit:
                uncertain_count += 1
            elif not hits:
                normal_count += 1
            elif len(hits) == 1 and hits[0][1] / min(WINDOW, hits[0][0]["end"] - hits[0][0]["start"]) >= .5:
                local_positive_count += 1
            else:
                ambiguous_count += 1
        denominators.append({"half": hidx, "raw_points": hi - lo,
            "event_count": sum(lo <= e["start"] < hi for e in events),
            "valid_event_count": sum(lo <= e["start"] < hi for e in valid_events),
            "censored_or_uncertain_event_count": sum(lo <= e["start"] < hi for e in uncertain),
            "local_eligible_event_count": len(local), "full_grid_window_count": len(half_starts),
            "original_iou_eligible_event_count": sum(
                any(_overlap(s, s + WINDOW, e["start"], e["end"]) /
                    (WINDOW + (e["end"] - e["start"]) - _overlap(s, s + WINDOW, e["start"], e["end"])) >= .1
                    for s in half_starts) for e in valid_events if lo <= e["start"] < hi),
            "zero_attack_normal_window_count": normal_count,
            "unique_local_positive_window_count": local_positive_count,
            "partial_or_multiattack_ambiguous_window_count": ambiguous_count,
            "uncertain_excluded_window_count": uncertain_count,
            "normal_window_count": normal_count,
            "ambiguous_window_count": ambiguous_count + uncertain_count,
            "local_positive_event_ids": [x["event"]["id"] for x in local]})
        candidates.append(local)

    if any(len(pool) < PER_HALF for pool in candidates):
        return {"status": "DESIGN_NOT_FEASIBLE", "cases": [], "denominators": denominators,
                "reason": "fewer than 12 locally eligible events in a chronological half",
                "control_count": 0, "requested_primary_count": 48}

    selected = []
    for hidx, pool in enumerate(candidates):
        chosen_indices = [j * (len(pool) - 1) // (PER_HALF - 1) for j in range(PER_HALF)]
        positive = []
        for idx in chosen_indices:
            item = pool[idx]
            ev, s = item["event"], item["start"]
            # Never quietly replace a chronological selection if windows clash.
            if any(_overlap(s, s + WINDOW, p["start"], p["start"] + WINDOW) for p in selected + positive):
                return {"status": "DESIGN_NOT_FEASIBLE", "cases": [], "denominators": denominators,
                        "reason": "chronological primary positive windows overlap", "control_count": 0,
                        "requested_primary_count": 48}
            positive.append({"event": ev, "start": s, "intersection": item["intersection"], "half": hidx})
        selected.extend(positive)

    cases = []
    for idx, p in enumerate(selected):
        ev, s = p["event"], p["start"]
        dur = int(ev["end"] - ev["start"])
        inter = p["intersection"]
        cases.append({"case_id": f"P{idx + 1:02d}", "kind": "positive", "half": p["half"],
            "event_id": ev["id"], "matched_positive_id": None, "start": s, "end": s + WINDOW,
            "time_start": ts[s], "time_end_exclusive": ts[s + WINDOW - 1] + 1,
            "time_offset_seconds": ts[s] - ts[0], "duration_seconds": dur,
            "overlap_points": inter, "overlap_ratio_min": inter / min(WINDOW, dur),
            "old_iou": inter / (WINDOW + dur - inter), "operating_mode": "NOT_VERIFIED"})

    normals = []
    for hi, (lo, end) in enumerate(halves):
        normals.extend(s for s in starts if lo <= s and s + WINDOW <= end and s + WINDOW <= len(ts)
            and all(ts[i] == ts[i - 1] + 1 for i in range(s + 1, s + WINDOW))
            and not any(_overlap(s, s + WINDOW, e["start"], e["end"]) for e in events)
            and not any(_overlap(s, s + WINDOW, e["start"], e["end"]) for e in uncertain))
    available = {s for s in normals if not any(
        _overlap(s, s + WINDOW, p["start"], p["start"] + WINDOW) for p in selected)}
    for pidx, p in enumerate(selected):
        target_epoch = ts[p["start"]] + (WINDOW - 1) / 2
        target_offset = ts[p["start"]]
        eligible = [s for s in available if halves[p["half"]][0] <= s < halves[p["half"]][1]]
        if not eligible:
            return {"status": "DESIGN_NOT_FEASIBLE", "cases": [], "denominators": denominators,
                    "reason": "insufficient disjoint normal windows", "control_count": 0,
                    "requested_primary_count": 48}
        s = min(eligible, key=lambda x: (_midnight_distance(ts[x] + (WINDOW - 1) / 2, target_epoch),
                                         abs(ts[x] - target_offset), x))
        circular_seconds = _midnight_distance(ts[s] + (WINDOW - 1) / 2, target_epoch)
        absolute_seconds = abs(ts[s] - target_offset)
        available = {x for x in available if not _overlap(x, x + WINDOW, s, s + WINDOW)}
        cases.append({"case_id": f"N{pidx + 1:02d}", "kind": "negative", "half": p["half"],
            "event_id": None, "matched_positive_id": f"P{pidx + 1:02d}", "start": s, "end": s + WINDOW,
            "time_start": ts[s], "time_end_exclusive": ts[s + WINDOW - 1] + 1,
            "time_offset_seconds": ts[s] - ts[0], "duration_seconds": WINDOW,
            "overlap_points": 0, "overlap_ratio_min": 0.0, "old_iou": 0.0,
            "circular_time_of_day_distance_seconds": circular_seconds,
            "absolute_time_distance_seconds": absolute_seconds,
            "operating_mode": "NOT_VERIFIED"})
    cases.sort(key=lambda x: (x["half"], x["start"], x["case_id"]))
    return {"status": "DESIGN_FEASIBLE", "cases": cases, "denominators": denominators,
            "control_count": 0, "requested_primary_count": 48,
            "selection_method": "chronological_floor_indices_and_circular_time_of_day_matching"}
