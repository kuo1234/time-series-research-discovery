"""Audit the archived scores, real label mapping, and reusable artifacts on kuo."""
import ast
import hashlib
import json
import sys
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from e1_jbu_fix import CODE

sys.path.insert(0, str(CODE))
from stageA_run import ARMS, STRONG
from import_numeric import ARMS as NUMERIC
import i94_fixture as fx

JBU = {"BASE_P_D", "JBU1D_P", "JBU2D_P", "JBU2D_SHUF_P", "SMOOTH_P"}
REAL_ARMS = (set(ARMS) - {"M0_LMP", "SHIFT15_P", "R5S8_P", "R5S4_P", "ZFUSE"}) | {
    f"{prefix}_{variant}_P"
    for prefix in ("STU", "JSTU")
    for variant in ("FULL", "FULL_AUG", "GUIDE_AUG", "COARSE_AUG")
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(root, manifests, name, file="run_summary.json"):
    archive = root / name / file
    published = manifests / f"{name}_{file}"
    run = read(archive)
    assert run == read(published), (archive, published)
    return run


def check_scores(path, keys, size, digest=None, source=None):
    actual_sha = sha(path)
    assert digest is None or actual_sha == digest, path
    with ZipFile(path) as zipped:
        names = zipped.namelist()
        assert len(names) == len(set(names)) and set(names) == {f"{k}.npy" for k in keys}, path
    with np.load(path) as scores:
        for key in keys:
            v = scores[key]
            assert v.shape == (size,) and np.isfinite(v).all(), (path, key)
            if source is not None:
                assert np.array_equal(v, source[key.replace("NUM_", "num:", 1)]), (path, key)
    return actual_sha


def audit_dev(root, manifests):
    runs = {name: stage(root, manifests, name) for name in ("stageA", "stageB", "stageB_aug", "stageD")}
    runs["numeric"] = stage(root, manifests, "numeric", "import_summary.json")
    bases = fx.bases("DEV")
    source = Path(runs["numeric"]["archive"])
    old_manifest = read(source.parent / "numeric_integrity.json")["core_manifest_sha256"]
    records = {}
    for name, run in runs.items():
        items = run["items"] if name == "stageD" else run["bases"]
        assert set(items) == {b.name for b in bases} == {p.stem for p in (root / name / "scores").glob("*.npz")}
        assert set(items) == {p.stem for p in (root / name / "meta").glob("*.json")}
        if name == "stageA":
            arms = set(ARMS)
        elif name == "stageD":
            arms = JBU
        elif name == "numeric":
            arms = {a.replace("num:", "NUM_") for a in NUMERIC}
        else:
            variants = run["model_sha256"]
            arms = {f"{p}_{v}_P" for p in ("STU", "JSTU") for v in variants}
            arms |= {f"{p}_{v}_{c}_P" for p in ("STU", "JSTU") for v in variants if v.startswith("FULL")
                     for c in ("MIS8", "SHUF")}
        records[name] = {"arms": sorted(arms), "files": len(items), "arrays": 0}
        for base in bases:
            b = base.name
            cases = fx.conditions(base, fx.WEAK_CORE, STRONG, fx.POS_CORE)
            expected = {c: {k: v[k] for k in ("labels", "meta")} for c, v in cases.items()}
            expected = json.loads(json.dumps(expected))
            assert len(expected) == 53 and {"N0", "N1"} <= set(expected)
            assert read(root / name / "meta" / f"{b}.json") == expected, (name, b)
            path = root / name / "scores" / f"{b}.npz"
            keys = {f"{arm}|{cond}" for arm in arms for cond in cases}
            if name == "numeric":
                old_score = source / "scores" / path.name
                old_meta = source / "meta" / f"{b}.json"
                for old in (old_score, old_meta):
                    assert sha(old) == old_manifest[str(old.relative_to(source.parent))], old
                assert sha(old_score) == items[b]["src_sha256"]
                old_cases = read(old_meta)
                assert all(old_cases[c]["labels"] == expected[c]["labels"] for c in expected), b
                assert items[b]["n"] == len(keys)
                with np.load(old_score) as original:
                    check_scores(path, keys, 1440, source=original)
            else:
                check_scores(path, keys, 1440, items[b]["sha256"])
            if name == "stageD":
                with np.load(root / "stageA" / "scores" / path.name) as a, np.load(path) as d:
                    assert all(np.array_equal(a[f"BASE_P|{c}"], d[f"BASE_P_D|{c}"]) for c in cases), b
            records[name]["arrays"] += len(keys)
    return records, runs


def label_audit(events, timestamps, prefix):
    tail = np.zeros(len(timestamps), dtype=bool)
    counts = Counter(dict.fromkeys(("unmatched_start", "unmatched_end", "empty_event", "artificial_scored_point",
                                    "outside_prefix", "clip_event"), 0))
    counts["events"] = len(events)
    legacy, exact = [], []
    for a, b in events:
        assert a <= b
        start = int(timestamps.searchsorted(a, "left"))
        stop = int(timestamps.searchsorted(b, "right"))
        legacy.append((start, max(start + 1, stop)))
        matched = (a <= timestamps) & (timestamps <= b)
        edges = np.flatnonzero(np.diff(matched.astype(int), prepend=0, append=0))
        spans = [(int(i), int(j)) for i, j in zip(edges[::2], edges[1::2])]
        exact.extend(spans)
        counts["unmatched_start"] += int(not np.any(timestamps == a))
        counts["unmatched_end"] += int(not np.any(timestamps == b))
        counts["empty_event"] += int(not spans)
        counts["artificial_scored_point"] += int(not spans and start < prefix)
        counts["outside_prefix"] += int(bool(spans) and not matched[:prefix].any())
        counts["clip_event"] += int(matched[:prefix].any() and matched[prefix:].any())
        tail |= matched
    tail[:prefix] = False
    counts["tail_label_points"] = int(tail.sum())
    old_scored, new_scored = ([(i, min(j, prefix)) for i, j in spans if i < prefix]
                              for spans in (legacy, exact))
    counts["changed_scored_event_map"] = int(old_scored != new_scored)
    masks = [np.zeros(prefix, dtype=bool) for _ in range(2)]
    for mask, spans in zip(masks, (old_scored, new_scored)):
        for i, j in spans:
            mask[i:j] = True
    counts["changed_scored_points"] = int((masks[0] != masks[1]).sum())
    return dict(counts), exact


def audit_real(root, manifests, out):
    names = ("stageC", "stageC_num", "stageD_real")
    runs = {name: stage(root, manifests, name)["series"] for name in names}
    keys = {names[0]: REAL_ARMS, names[1]: {"NUM_diff1", "NUM_knn1_m4", "NUM_knn1_m16", "NUM_knn_ens"},
            names[2]: JBU}
    primary = runs["stageC"]
    labels, counts, corrected = {}, [], {}
    for name, series in runs.items():
        assert len(series) == 245 and set(series) == set(primary)
        assert set(series) == {p.stem for p in (root / name / "scores").glob("*.npz")}
    for series, info in sorted(primary.items()):
        folder = Path(info["dir"])
        path = folder / f"{series}.csv"
        assert sha(path) == info["raw_sha256"], path
        ts = pd.read_csv(path, usecols=["timestamp"])["timestamp"].to_numpy()
        assert len(ts) == info["T"] and pd.notna(ts).all(), path
        descents = int((ts[1:] < ts[:-1]).sum())
        prefix = info["Tc"]
        assert prefix == ((len(ts) - 240) // 60) * 60 + 240, path
        for name in names:
            item = runs[name][series]
            assert all(item[k] == info[k] for k in ("bench", "dir", "T", "Tc")), (name, series)
            check_scores(root / name / "scores" / f"{series}.npz", keys[name], prefix, item["scores_sha256"])
        with np.load(root / "stageC" / "scores" / f"{series}.npz") as c, \
             np.load(root / "stageD_real" / "scores" / f"{series}.npz") as d:
            assert np.array_equal(c["BASE_P"], d["BASE_P_D"]), series
        label_path = folder / "anomalies.csv"
        if label_path not in labels:
            frame = pd.read_csv(label_path)
            labels[label_path] = (sha(label_path), dict(zip(frame.signal, frame.events)))
        events = ast.literal_eval(labels[label_path][1][series])
        audit, exact = label_audit(events, ts, prefix)
        if audit["changed_scored_event_map"]:
            corrected[series] = exact
        counts.append(dict(bench=info["bench"], series=series, tail=len(ts) - prefix,
                           descents=descents, duplicate_timestamps=len(ts) - len(np.unique(ts)), **audit))
    pd.DataFrame(counts).sort_values(["bench", "series"]).to_csv(out / "real_label_audit.csv", index=False)
    (out / "corrected_real_spans.json").write_text(json.dumps(corrected, indent=2) + "\n")
    return ({n: {"files": len(runs[n]), "arms": sorted(keys[n]), "arrays": len(runs[n]) * len(keys[n])}
             for n in names}, {str(p): info[0] for p, info in labels.items()})


def inventory(root, manifests, runs):
    model_hashes = {k: v for n in ("stageB", "stageB_aug") for k, v in runs[n]["model_sha256"].items()}
    assert all(model_hashes[k] == v for k, v in stage(root, manifests, "stageC")["model_sha256"].items())
    items, score_groups, unexpected = {}, {}, []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if rel.parts[0] == "erratum1" or "__pycache__" in rel.parts:
            continue
        if p.suffix in {".npy", ".pt", ".npz", ".pth", ".safetensors", ".pkl", ".h5", ".bin"}:
            if rel.parts[0] not in {"models", "teacher"} and "scores" not in rel.parts:
                unexpected.append(str(rel))
        if p.suffix == ".npz" and "scores" in rel.parts:
            group = score_groups.setdefault(str(rel.parent), {"files": 0, "bytes": 0})
            group["files"] += 1
            group["bytes"] += p.stat().st_size
            continue  # primary per-stage score hashes are in the sealed manifests (numeric: source equality audit)
        entry = {"bytes": p.stat().st_size, "sha256": sha(p)}
        if rel.parts[0] == "teacher" and p.suffix == ".npy":
            data = np.load(p, mmap_mode="r")
            entry.update(shape=list(data.shape), dtype=str(data.dtype))
        if rel.parts[0] == "models" and p.suffix == ".pt":
            assert entry["sha256"] == model_hashes[p.stem.removeprefix("refiner_")], p
        if rel.parts[0] == "teacher" and p.suffix == ".json":
            split = p.name.removesuffix("_meta.json")
            assert read(p) == read(manifests / f"teacher_{split}_meta.json")
            seeds = [s["seed"] for s in read(p)["series"]]
            entry.update(series=len(seeds), seed_min=min(seeds), seed_max=max(seeds))
        items[str(rel)] = entry
    return {"score_groups": score_groups, "non_score_files": items, "unclassified_array_or_weight_files": unexpected}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "manifests", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev, runs = audit_dev(args.root, args.manifests)
    real, labels = audit_real(args.root, args.manifests, args.out)
    report = {"dev": dev, "real": real, "label_file_sha256": labels}
    (args.out / "integrity.json").write_text(json.dumps(report, indent=2) + "\n")
    data = inventory(args.root, args.manifests, runs)
    (args.out / "inventory.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
