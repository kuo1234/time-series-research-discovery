"""Replay REAL length slices by original annotation identity, using archived scores."""
import ast
import hashlib
import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from e1_stats import ev, real_macro, real_pair
from e1_tables import ABLATION, BENCHES, FUSION, JBU, check_pairs

SERIES = "Twitter_volume_UPS"
BUFFER = 16
BUCKETS = {"ap_short_le4": (1, 4), "ap_mid_5_64": (5, 64), "ap_long_gt64": (65, np.inf)}
KEYS = ["series", "bench", "arm"]


def read(path):
    return json.loads(path.read_text())


def verify(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path


def fragments(mask):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False)).tolist()
    return list(zip(edges[::2], edges[1::2]))


def group_events(timestamps, events):
    # Compare on the scored rows only. Repeated timestamps at distinct row positions count separately.
    return [fragments((start <= timestamps) & (timestamps <= stop)) for start, stop in events]


def length_masks(groups, prefix):
    excluded = np.zeros(prefix, bool)
    positives = {name: np.zeros(prefix, bool) for name in BUCKETS}
    for group in groups:
        # The fragments of any one annotation are disjoint by construction.
        length = sum(stop - start for start, stop in group)
        for start, stop in group:
            excluded[max(0, start - BUFFER):min(prefix, stop + BUFFER)] = True
            for name, (lo, hi) in BUCKETS.items():
                if lo <= length <= hi:
                    positives[name][start:stop] = True
    return {name: (pos, pos | ~excluded) for name, pos in positives.items()}


def masked_ap(masks, score):
    return {name: ev.ap_tieaware(pos[sel], score[sel]) for name, (pos, sel) in masks.items()}


def legacy_spans(timestamps, events, prefix):
    spans = []
    for a, b in events:
        start = int(timestamps.searchsorted(a, "left"))
        stop = int(timestamps.searchsorted(b, "right"))
        if start < prefix:
            spans.append((start, min(prefix, max(start + 1, stop))))
    return spans


def load_scores(root, series, info, digest):
    path = root / "scores" / f"{series}.npz"
    verify(path, digest)
    with np.load(path, allow_pickle=False) as data:
        scores = dict(data)
        assert len(scores) == len(data.files), path
    assert all(sc.shape == (info["Tc"],) and np.isfinite(sc).all() for sc in scores.values()), path
    return scores


def p0_reference(root, p0):
    history = pd.read_csv(root / "real_eval/real_eval.csv.gz")
    fusion = pd.read_csv(p0 / "fuse_real_eval/real_eval.csv.gz")
    main = pd.concat([fusion, history[~history.arm.isin(fusion.arm)]], ignore_index=True)
    jbu = pd.read_csv(root / "real_eval_D/real_eval.csv.gz")
    corrected = pd.read_csv(p0 / "integrity/real_corrected_series.csv")
    corrected = corrected[corrected.label_mapping == "exact_timestamp_mapping"]
    return pd.concat([main[main.series != SERIES], jbu[jbu.series != SERIES], corrected], ignore_index=True)


def paired(frame, pairs, study):
    check_pairs(frame, pairs, ["series", "bench"])
    for arm, ref in pairs:
        for metric in BUCKETS:
            results = {bench: real_pair(frame, arm, ref, metric, bench) for bench in BENCHES}
            results["MACRO"] = real_macro(frame, arm, ref, metric, BENCHES)
            for bench, stats in results.items():
                if stats["n"]:
                    yield dict(study=study, bench=bench, metric=metric, arm=arm, ref=ref, **stats)


def replay(root, out):
    erratum = root / "erratum1"
    p0 = erratum / "out"
    corrected = read(p0 / "integrity/corrected_real_spans.json")
    p0_label_digests = read(p0 / "integrity/integrity.json")["label_file_sha256"]
    fusion_digests = read(p0 / "fuse_real/build_report.json")["sources"]
    runs = {}
    for stage in ("stageC", "stageC_num", "stageD_real"):
        run = read(root / stage / "run_summary.json")
        assert run == read(erratum / "manifests" / f"{stage}_run_summary.json"), stage
        runs[stage] = run["series"]
    assert set(runs["stageC"]) == set(runs["stageC_num"]) == set(runs["stageD_real"]) == set(fusion_digests)

    annotations, rows, mapping = {}, [], []
    affected, dropped_rows = [], []
    census = Counter(series=0, scored_series=0, original_ids=0, scored_ids=0, scored_fragments=0,
                     unscored_ids=0, clipped_ids=0, overlap_rows=0, adjoining_ids=0)
    for series, info in sorted(runs["stageC"].items()):
        folder, prefix = Path(info["dir"]), info["Tc"]
        label_file = folder / "anomalies.csv"
        if label_file not in annotations:
            verify(label_file, p0_label_digests[str(label_file)])
            labels = pd.read_csv(label_file).set_index("signal", verify_integrity=True)
            annotations[label_file] = labels.events.map(ast.literal_eval).to_dict()
        events = annotations[label_file][series]
        raw = folder / f"{series}.csv"
        verify(raw, info["raw_sha256"])
        timestamps = pd.read_csv(raw, usecols=["timestamp"]).timestamp.to_numpy()
        assert len(timestamps) == info["T"] and pd.notna(timestamps).all(), series
        assert all(a <= b for a, b in events), series
        full = group_events(timestamps, events)
        groups = group_events(timestamps[:prefix], events)
        spans = [span for group in groups for span in group]
        sealed_spans = legacy_spans(timestamps, events, prefix)
        expected = list(map(tuple, corrected.get(series, sealed_spans)))
        assert spans == expected, series
        census.update(series=1, original_ids=len(events), scored_ids=sum(map(bool, groups)),
                      scored_fragments=len(spans))
        census["unscored_ids"] += sum(not scored for scored in groups)
        census["clipped_ids"] += sum(bool(scored) and any(stop > prefix for _, stop in whole)
                                    for scored, whole in zip(groups, full))

        if not spans:
            continue
        census["scored_series"] += 1
        coverage = np.zeros(prefix, int)
        for start, stop in spans:
            coverage[start:stop] += 1
        census["overlap_rows"] += np.count_nonzero(coverage > 1)
        starts, stops = zip(*spans)
        census["adjoining_ids"] += len(set(starts) & set(stops))
        fragment_masks = length_masks([[span] for span in spans], prefix)
        event_masks = length_masks(groups, prefix)
        changed = any(not np.array_equal(fragment_masks[metric][0], event_masks[metric][0]) for metric in BUCKETS)
        if changed:
            affected.append(series)
        if series == SERIES:
            sealed_union = {idx for start, stop in sealed_spans for idx in range(start, stop)}
            exact_union = set(np.flatnonzero(coverage))
            assert exact_union <= sealed_union and len(sealed_union - exact_union) == 3
            dropped_rows = [{"row": row, "timestamp": int(timestamps[row])} for row in sorted(sealed_union - exact_union)]
            for event_id, ((a, b), group) in enumerate(zip(events, groups), 1):
                for fragment_id, (start, stop) in enumerate(group, 1):
                    mapping.append(dict(series=series, annotation_id=event_id, annotation_start=a,
                                        annotation_end=b, fragment_id=fragment_id, row_start=start,
                                        row_stop=stop, fragment_rows=stop - start,
                                        scored_event_rows=sum(y - x for x, y in group),
                                        first_timestamp=int(timestamps[start]), last_timestamp=int(timestamps[stop - 1])))

        scores = {}
        for stage, run in runs.items():
            item = run[series]
            assert all(item[k] == info[k] for k in ("bench", "dir", "T", "Tc")), (stage, series)
            stage_scores = load_scores(root / stage, series, info, item["scores_sha256"])
            assert scores.keys().isdisjoint(stage_scores), (stage, series)
            scores.update(stage_scores)
        digest = fusion_digests[series]
        assert digest["stageC_sha256"] == digest["stageC_manifest_sha256"] == info["scores_sha256"]
        fusion_scores = load_scores(p0 / "fuse_real", series, info, digest["out_sha256"])
        assert all(np.array_equal(scores[arm], fusion_scores[arm]) for arm in scores.keys() & fusion_scores.keys())
        scores.update(fusion_scores)
        for arm, score in sorted(scores.items()):
            fragment_ap = masked_ap(fragment_masks, score)
            event_ap = masked_ap(event_masks, score) if changed else fragment_ap
            for definition, scores_ap in (("fragment", fragment_ap), ("event", event_ap)):
                rows.append(dict(series=series, bench=info["bench"], arm=arm, definition=definition, **scores_ap))

    assert affected == [SERIES], affected
    assert len(mapping) == 6 and len({r["annotation_id"] for r in mapping}) == 5
    assert [(r["annotation_id"], r["scored_event_rows"]) for r in mapping if r["fragment_rows"] == 9] == [(5, 326)]
    frame = pd.DataFrame(rows)
    fragment = frame[frame.definition == "fragment"].set_index(KEYS).sort_index()
    original = p0_reference(root, p0).set_index(KEYS).sort_index()
    pd.testing.assert_frame_equal(fragment[list(BUCKETS)], original[list(BUCKETS)],
                                  check_exact=False, atol=1e-9, rtol=0)
    # Existing study sets: normal/augmented decoder ablations and fusion controls, and Stage D JBU.
    contrast = {}
    for definition, selection in frame.groupby("definition"):
        contrast[definition] = pd.DataFrame([
            *paired(selection, FUSION + ABLATION, "fusion_ablation"),
            *paired(selection, JBU, "jbu"),
        ])
    index = ["study", "bench", "metric", "arm", "ref"]
    delta = contrast["fragment"].merge(contrast["event"], on=index, how="outer",
                                       suffixes=("_fragment", "_event"), validate="one_to_one")
    delta["delta_mean"] = delta.mean_event - delta.mean_fragment

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mapping).to_csv(out / "twitter_annotation_map.csv", index=False)
    frame[frame.series == SERIES].to_csv(out / "twitter_length_ap.csv", index=False, float_format="%.9g")
    delta.to_csv(out / "paired_length_ap.csv", index=False, float_format="%.9g")
    report = dict(census, changed_length_series=affected, removed_legacy_positive_rows=dropped_rows,
                  replayed_score_vectors=len(fragment), point_metrics_recomputed=False, image_encodes=0)
    (out / "replay_summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="archived i96_r1 directory")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    workspace = args.root.resolve() / "p1" / "label_followup"
    if not args.out.resolve().is_relative_to(workspace):
        parser.error(f"out must be under {workspace}")
    replay(args.root, args.out)
