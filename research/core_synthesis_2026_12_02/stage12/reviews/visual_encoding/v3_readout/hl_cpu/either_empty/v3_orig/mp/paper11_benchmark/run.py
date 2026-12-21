"""Lab-only PAPER11 benchmark. Use a dedicated NF_WORK. See RUN.md."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MP = Path("research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/"
          "v3_readout/hl_cpu/either_empty/v3_orig/mp")
LAB = Path.home() / "explore_2612"
SEAL = "fffa39d3ccba2e44f686de9c2ca479be64944733fddb33ddc7432353a13d75e4"
ORIG = "0b50354bef88a1667ec0ac593b9a77f2de93d43736ea6c5656dd03d115906901"
SOURCES = pd.read_csv(HERE / "datasets.csv").set_index("source", verify_integrity=True)
DIRS, ALPHAS = ("F", "Bi"), (0.1, 0.01, 0.001)
KEY = ["method", "seed", "direction"]
BASE = ("ORIG", "X", "FULL")
COUNTS = ("series TP FP FN events covered repeated alerts inside outside normal_points "
          "normal_fp normal_alerted normal_n injected_n injected_fp tp11 fp11 fn11 peak "
          "one_events one_covered one_peak two60_events two60_covered two60_peak "
          "long_events long_covered long_peak").split()


def check(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(x):
    return (json.dumps(x, sort_keys=True, allow_nan=False) + "\n").encode()


def roster(ad):
    check(digest(ad / "seal.json") == SEAL, "R_P11 seal")
    seal = json.loads((ad / "seal.json").read_bytes())
    expected = {}
    for m, r in zip(seal["manifest"], seal["receipts"], strict=True):
        k = m["key"]
        check(k == r["key"] and m["input_sha256"] == r["input_sha256"]
              and m["T"] == r["T"] and k not in expected, "manifest/receipt")
        expected[k] = m
        check(digest(ad / "local" / (k + ".npz")) == r["npz_sha256"], "point digest")
    check(Counter(m["source"] for m in expected.values()) == SOURCES.series.to_dict()
          and len(expected) == 492, "P11 coverage")
    return expected


def load_points(ad, k, m):
    import detect
    with np.load(ad / "local" / (k + ".npz"), allow_pickle=False) as z:
        check(set(z.files) == set(detect.POINTS), "29 channels")
        pts = {name: z[name] for name in detect.POINTS}
    check(all(v.shape == (m["T"],) and v.dtype.str == "<f8" and np.isfinite(v).all()
              for v in pts.values()), "scores")
    return pts


def layers(out, k, m, pts):
    import nf
    folder = out / "layers"
    path = folder / (k + ".npz")
    rec = json.loads((folder / (k + ".json")).read_bytes())
    check(rec["key"] == k and rec["status"] == "ok" and rec["T"] == m["T"]
          and rec["input_sha256"] == m["input_sha256"] and digest(path) == rec["npz_sha256"]
          and set(rec["parity"]) == set(pts) and all(rec["parity"].values()), "layer parity")
    with np.load(path, allow_pickle=False) as z:
        check(set(z.files) == set(nf.BLOCKS), "layer inventory")
        blocks = {b: z[b] for b in z.files}
    for b, a in blocks.items():
        check(a.dtype.str == "<f8" and a.shape == (m["T"], 5) and np.isfinite(a).all(), b)
    check(blocks["block12"].tobytes() == np.stack([pts[n] for n in nf.CHANNELS], 1).tobytes(),
          "block12 differs")
    return blocks


def encode(args, entries, work):
    # Only the input iterator changes. The frozen projector uses its legacy
    # archive parity check, never a training/validation data loader.
    import nf_layers
    import real

    def inputs(batch, mode):
        check((batch, mode) == ("PAPER11", "legacy"), "wrong role")
        seen = set()
        for meta, x, _ in real.rows("R_P11"):
            k = meta["key"]
            check(k not in seen and meta["input_sha256"] == entries[k]["input_sha256"]
                  and meta["T"] == entries[k]["T"], "raw input")
            seen.add(k)
            yield meta, x
        check(seen == set(entries), "incomplete roster")

    archive = work / "archives/PAPER11/local"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        archive.symlink_to((args.ad / "local").resolve(), target_is_directory=True)
    check(archive.samefile(args.ad / "local"), "unexpected layer comparison archive")
    nf_layers.roster = inputs
    sys.argv = ["nf_layers.py", "PAPER11", str(work / "paper_layers"), "--mode", "legacy",
                "--gpu-workers", str(args.gpu_workers), "--cpu-workers", str(args.cpu_workers)]
    nf_layers.main()
    for k, m in entries.items():
        layers(work / "paper_layers", k, m, load_points(args.ad, k, m))
    print("PAPER11 layers checked for all 492 keys")


def models_for(mode, info):
    if mode == "baseline":
        return {}
    import infer
    import registry

    infer.setup()
    names = ["N2", "N3", "N4", "N5", "N6"]
    if mode == "all":
        names.append("N7")
    expected = set(itertools.product(names, range(26011, 26016)))
    info["registry_sha256"] = registry.sha()
    weights, models = {}, {}
    for r in registry.load(include=names):
        key = name, seed = r["model"], int(r["seed"])
        check(key in expected and key not in models and r["status"] == "ok", "registry entry")
        models[key] = infer.load(name, registry.weights_path(r))
        weights[f"{name}/{seed}"] = r["weights_sha256"]
    check(set(models) == expected, "incomplete registry for requested mode")
    info["weights"] = weights
    return models


def predict(pts, blocks, models):
    import detect
    import evaluate as ev
    import nf

    alarms = defaultdict(list)
    for r in detect.predict(pts, len(pts["A"]))["alarms"]:
        if r["method"] in BASE:
            alarms[r["method"], r["direction"], r["alpha"]].append(
                tuple(int(r[c]) for c in ("start", "end", "peak")))
    ans = {}
    for direction in DIRS:
        free = nf.free_scores(pts, direction)
        for method, alias in (("ORIG", "N0"), ("X", "N1"), ("FULL", None)):
            for a in ALPHAS:
                segments = sorted(alarms[method, direction, a])
                if alias:
                    check(segments == nf.alarms_from(*free[alias], alphas=(a,))[a][1], "N0/N1 parity")
                if method == "ORIG":
                    raw = pts["A"] if direction == "F" else detect.Bi(pts["A"])
                    orig = ev.author().compute_detection_intervals(raw, a, smoothing=direction == "F")[0]
                    check(orig == ev.closed([(i, j) for i, j, _ in segments]), "author intervals")
                ans[method, 0, direction, a] = segments
    if models:
        import data
        import infer
        for (name, seed), model in models.items():
            d, p, _ = infer.run(model, data.model_input(name, core=pts, blocks=blocks))
            check(d.shape == p.shape == pts["A"].shape, "logit length")
            for direction in DIRS:
                for a, (_, segs) in nf.learned_alarms(d, p, direction).items():
                    ans[name, seed, direction, a] = [(int(i), int(j), int(t)) for i, j, t in segs]
    check(len(ans) == 6 * (3 + len(models)), "missing settings")
    return [[*key, value] for key, value in sorted(ans.items())]


def freeze_predictions(args, entries, work, info):
    models = models_for(args.mode, info)
    path = args.out / "private_predictions.jsonl"
    with path.open("xb") as f:
        for k, meta in entries.items():
            pts = load_points(args.ad, k, meta)
            blocks = layers(work / "paper_layers", k, meta, pts) if args.mode == "all" else None
            # Every setting is retained, including empty predictions.
            f.write(json_bytes([k, predict(pts, blocks, models)]))
    info["predictions_sha256"] = digest(path)
    (args.out / "private_seal.json").write_bytes(json_bytes(info))
    return path

def score(path, entries, info):
    import evaluate as ev
    import nf
    import real

    check(digest(path) == info["predictions_sha256"], "predictions changed")
    truth = real.truth("R_P11")
    check(set(truth) == set(entries), "label inventory")
    orig = LAB / "S12_PAPER11/orig.csv"
    check(digest(orig) == ORIG, "ORIG history")
    history = pd.read_csv(orig).set_index("series", verify_integrity=True)
    check(len(history) == len(entries), "reference coverage")
    totals, sizes, seen = defaultdict(Counter), defaultdict(Counter), set()
    with path.open() as f:
        for line in f:
            k, decisions = json.loads(line)
            t, m = truth[k], entries[k]
            source, y = m["source"], t["y"]
            check(k not in seen and source == t["dataset"] and len(y) == m["T"], "identity")
            seen.add(k)
            events = nf.runs(y)
            sizes[source].update(series=1, points=len(y), positive=int(y.sum()),
                                 single=sum(b-a == 1 for a, b in events),
                                 collective=sum(b-a > 1 for a, b in events))
            hist = history.loc[t["name"]]
            check(hist.dataset == source and hist["T"] == len(y), "ORIG metadata")
            for method, seed, direction, alpha, segments in decisions:
                alarms = [dict(start=a, end=b, peak=p, U_peak=p) for a, b, p in segments]
                # U_peak is required by measure but never used as an output here.
                row, _, _, _, bounds = ev.measure(alarms, events, y)
                counts = {c: row[c] for c in ("TP", "FP", "FN")}
                check(ev.author().window_wise_metrics(ev.closed(events), ev.closed(bounds)) == counts,
                      "author counts")
                if method == "ORIG" and direction == "F":
                    check(all(hist[c + str(ALPHAS.index(alpha))] == v for c, v in counts.items()),
                          "per-series ORIG mismatch")
                totals[source, method, seed, direction, alpha].update({c: int(row[c]) for c in COUNTS})
    check(seen == set(entries), "missing predictions")

    inventory = SOURCES.rename(columns={"series": "inventory_series"}).join(
        pd.DataFrame.from_dict(sizes, orient="index"), how="outer", validate="one_to_one")
    check(not inventory.isna().any().any() and inventory.series.eq(inventory.inventory_series).all()
          and inventory.points.eq(inventory.inventory_points).all(), "local inventory changed")
    for field in ("points", "positive", "single", "collective"):
        inventory["delta_" + field] = inventory[field] - inventory["paper_" + field]
    rows = [dict(zip(["source", *KEY, "alpha"], key), **counts) for key, counts in totals.items()]
    tab = ev.scores(pd.DataFrame(rows))
    check(tab.series.eq(tab.source.map(SOURCES.series)).all(), "partial dataset")
    check(len(tab) == 11 * 6 * (len(BASE) + len(info.get("weights", {}))), "partial comparison")
    check(tab.groupby(KEY + ["source"]).size().eq(3).all(), "alpha inventory")
    ref = pd.read_csv(HERE / "existing_counts.csv")
    ids = ["source", "method", "direction", "alpha"]
    fields = [c for c in COUNTS if c in ref]
    check(len(ref) == 198 and not ref.duplicated(ids).any(), "reference format")
    replay = tab[tab.method.isin(BASE)].set_index(ids)[fields].sort_index()
    check(replay.equals(ref.set_index(ids)[fields].sort_index()), "tri_v2 198-row regression")
    return tab, inventory.rename_axis("source").reset_index()


def compare(tab):
    by = [*KEY, "source"]
    ordered = tab.sort_values("alpha", ascending=False)
    best = ordered.loc[ordered.groupby(by).F1.idxmax()].copy()
    best["match_F1max"] = ordered.groupby(by).match_F1.transform("max").loc[best.index]
    best["tied_alphas"] = [
        ",".join(str(a) for a in group.loc[group.F1.eq(group.F1.max()), "alpha"])
        for _, group in ordered.groupby(by, sort=True)
    ]
    best["paper_ViT4TS"] = best.source.map(SOURCES.ViT4TS)
    best["paper_VLM4TS"] = best.source.map(SOURCES.VLM4TS)
    best["vs_paper_ViT4TS_pp"] = 100 * (best.F1 - best.paper_ViT4TS)
    best["vs_paper_VLM4TS_pp"] = 100 * (best.F1 - best.paper_VLM4TS)
    for ref in BASE:
        ref_scores = best[best.method.eq(ref)].set_index(["source", "direction"]).F1
        best["vs_" + ref + "_same_direction_pp"] = 100 * (
            best.F1.to_numpy() - ref_scores.reindex(pd.MultiIndex.from_frame(best[["source", "direction"]])).to_numpy())
    macro = best.groupby(KEY, as_index=False).agg(
        datasets=("source", "size"), F1max=("F1", "mean"),
        sd=("F1", lambda x: x.std(ddof=0)), match_F1max=("match_F1max", "mean"),
        vs_paper_cells_pp=("vs_paper_ViT4TS_pp", "mean"),
        vs_VLM_cells_pp=("vs_paper_VLM4TS_pp", "mean"))
    check(macro.datasets.eq(11).all(), "incomplete macro")
    macro["vs_printed_ViT4TS_pp"] = 100 * (macro.F1max - .612)
    macro["vs_printed_VLM4TS_pp"] = 100 * (macro.F1max - .659)
    fixed = tab.groupby(KEY + ["alpha"], as_index=False).agg(
        P=("P", "mean"), P_defined=("P", "count"), R=("R", "mean"), R_defined=("R", "count"),
        F1=("F1", "mean"), match_F1=("match_F1", "mean"), FP=("FP", "sum"), FN=("FN", "sum"),
        normal_alerted=("normal_alerted", "sum"), normal_n=("normal_n", "sum"),
        outside=("outside", "sum"), one_covered=("one_covered", "sum"), one_peak=("one_peak", "sum"),
        two60_covered=("two60_covered", "sum"), two60_peak=("two60_peak", "sum"))
    contrasts = []
    draws = np.random.Generator(np.random.PCG64(4218402)).integers(11, size=(10000, 11))
    for label, frame in [("max", best), *((str(a), tab[tab.alpha == a]) for a in ALPHAS)]:
        for metric in ["F1", "match_F1max" if label == "max" else "match_F1"]:
            values = frame.pivot(index="source", columns=KEY, values=metric).sort_index()
            check(len(values) == 11 and not values.isna().any().any(), "incomplete contrast")
            for method, seed, direction in values:
                for ref, rd in dict.fromkeys([("ORIG", "F"), *((r, direction) for r in BASE)]):
                    if (method, direction) == (ref, rd):
                        continue
                    delta = 100 * (values[method, seed, direction] - values[ref, 0, rd])
                    x = delta.to_numpy()
                    lo, hi = np.quantile(x[draws].mean(axis=1), [.025, .975])
                    contrasts.append(dict(method=method, seed=seed, direction=direction, ref_method=ref,
                                          ref_direction=rd, alpha=label, metric=metric, delta_pp=x.mean(),
                                          low=lo, high=hi, win=(x>0).sum(), tie=(x==0).sum(), loss=(x<0).sum(),
                                          worst_source=delta.idxmin(), worst_delta=x.min(),
                                          drop_min=min(np.delete(x, i).mean() for i in range(11))))
    return {"selected.csv": best, "macro.csv": macro, "fixed.csv": fixed,
            "contrasts.csv": pd.DataFrame(contrasts)}


def package(out, tab, inventory, info):
    tables = compare(tab)
    tables.update({"counts.csv": tab, "coverage.csv": inventory})
    files = {name: frame.to_csv(index=False, na_rep="NA", lineterminator="\n").encode()
             for name, frame in tables.items()}
    files["checks.json"] = json_bytes(dict(info, role="PAPER11 benchmark", regression="PASS",
                                           rows_reference=198, series=492, independent=False))
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n"
                                  for n, b in sorted(files.items())).encode()
    path = out / ("paper11_" + info["mode"] + ".zip")
    with ZipFile(path, "x", ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    with ZipFile(path) as z:
        check(sorted(z.namelist()) == sorted(files) and all(z.read(n) == b for n, b in files.items()),
              "ZIP verification")
    path.with_suffix(".zip.sha256").write_text(f"{digest(path)}  {path.name}\n")
    print(path, digest(path))


def main():
    if not __debug__:
        raise RuntimeError("Do not disable reference assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("baseline", "core", "layers", "all"))
    p.add_argument("--ad", type=Path, default=LAB / "S12_AD_V12/work/R_P11")
    p.add_argument("--gpu-workers", type=int, default=1)
    p.add_argument("--cpu-workers", type=int, default=4)
    args = p.parse_args()
    work = Path(os.environ["NF_WORK"]).resolve()
    v2 = work / "v2" / MP / "tri_v2/driver"
    nf_driver = work / "nf" / MP / "neural_fusion/driver"
    sys.path[:0] = [str(nf_driver), str(v2)]
    info = dict(mode=args.mode, seal_sha256=SEAL, runner_sha256=digest(Path(__file__)),
                inventory_sha256=digest(LAB / "S12_PAPER11/inventory.csv"), orig_sha256=ORIG,
                nf_code={f.name: digest(f) for f in nf_driver.glob("*.py")},
                v2_code={f.name: digest(f) for f in v2.glob("*.py")})
    check(info["v2_code"]["detect.py"] == "dca03edba736a2d4c503f8426c2e8fc9c8ae91e0d69a16d1351a6b717fa64f43",
          "tri_v2 version")
    check(info["nf_code"]["nf.py"] == "349bf2529d10f1ca07104cb6c31e813683b0039e5187f09607b19de74a19d879",
          "neural fusion version")
    entries = roster(args.ad)
    if args.mode == "layers":
        encode(args, entries, work)
        return
    args.out = work / ("paper11_" + args.mode)
    args.out.mkdir(mode=0o700, exist_ok=False)
    path = freeze_predictions(args, entries, work, info)
    tab, inventory = score(path, entries, info)
    package(args.out, tab, inventory, info)


if __name__ == "__main__":
    main()
