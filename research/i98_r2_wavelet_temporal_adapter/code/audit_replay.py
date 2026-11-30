"""Cross-check R2 output tables against sealed anchors and independent numeric replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from probe import ARCHIVE, checked_npz, read, sha

STUDY97 = "research/i96_r1_temporal_refinement_2026_11_27"


def compare(left, right, keys, metrics, expected_rows, atol=1e-12):
    a, b = (d.set_index(keys, verify_integrity=True).sort_index()[metrics] for d in (left, right))
    assert len(a) == expected_rows and a.index.equals(b.index), (len(a), len(b))
    errors = {}
    for m in metrics:
        np.testing.assert_allclose(a[m], b[m], rtol=0, atol=atol, equal_nan=True)
        delta = (a[m] - b[m]).abs().dropna()
        errors[m] = float(delta.max()) if len(delta) else None
    return dict(rows=len(a), max_abs=errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out_root", "pins", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run, pinned = args.out_root, args.pins / STUDY97
    dev_metrics = ("ap_all", "vus_pr_all", "ap_weak_local", "recall_weak@0.01", "cover_strong@0.01", "far_point@0.01")
    arm = ("BASE_LMP", "BASE_P", "TILE_P", "NUM_diff1", "NUM_knn1_m4", "NUM_knn1_m16")
    select = lambda d: d[d.arm.isin(arm)]
    old_dev = pd.read_csv(ARCHIVE / "eval_all.csv.gz").rename(columns={"base": "unit", "cond": "condition"})
    new_dev = pd.read_csv(run / "dev/metrics/eval.csv.gz")
    dev = compare(select(new_dev), select(old_dev), ["unit", "condition", "arm"], list(dev_metrics), 1590 * 6)

    old_real = pd.read_csv(ARCHIVE / "real_eval/real_eval.csv.gz")
    corrected = pd.read_csv(pinned / "reviews/erratum1/results/real_corrected_series.csv")
    corrected = corrected[(corrected.study == "fusion_ablation") & (corrected.label_mapping == "exact_timestamp_mapping")]
    old_real = pd.concat([old_real[~old_real.series.isin(corrected.series)], corrected])
    length = pd.read_csv(pinned / "reviews/p1/label_followup/results/twitter_length_ap.csv")
    old_real = old_real.rename(columns={"series": "unit", "vus_pr": "vus_pr_all"})
    actual = select(pd.read_csv(run / "real/metrics/eval.csv.gz"))
    expected = select(old_real)
    mask_a, mask_b = (frame.unit.isin(corrected.series) for frame in (actual, expected))
    keys, metrics = ["bench", "unit", "arm"], ["ap_all", "vus_pr_all"]
    real = compare(actual[~mask_a], expected[~mask_b], keys, metrics, 243 * 6)
    # P0 publishes the exact-mapping repair at 9 significant digits.
    real["p0_corrected_csv"] = compare(actual[mask_a], expected[mask_b], keys, metrics, 6, atol=1e-9)
    event_length = select(length[length.definition == "event"]).rename(
        columns={"series": "unit", "ap_short_le4": "ap_le4", "ap_mid_5_64": "ap_5to64", "ap_long_gt64": "ap_gt64"},
    )
    real["p1_original_id_slice_csv"] = compare(actual[mask_a], event_length, keys,
                                               ["ap_le4", "ap_5to64", "ap_gt64"], 6, atol=1e-9)
    frequency = {"numeric_array_pairs": 0, "vision_array_pairs": 0, "encoded_images": None}
    v = read(run / "frequency_clip/manifest.json")
    plan = read(run / "frequency_clip/plan.json")
    journal = [json.loads(line) for line in (run / "frequency_clip/attempts.jsonl").read_text().splitlines()]
    assert len(journal) == len(plan["fixture"]) == 60
    assert sum(j["images"] for j in journal) == v["encode_images"] == v["budget"] == 1260
    for r, j in zip(plan["fixture"], journal, strict=True):
        assert (r["base"], r["cond"]) == (j["base"], j["condition"])
        record = v["cache"][f"{r['base']}/{r['cond']}"]
        assert r["raw_sha256"] == record["raw_sha256"]
        assert sha(run / "frequency_clip/tokens" / record["tokens"]) == record["token_sha256"]
    frequency["encoded_images"] = v["encode_images"]
    for r in read(run / "frequency_combined/manifest.json")["cases"]:
        base = r["unit"]
        baseline, _ = checked_npz(run / "frequency_numeric/scores" / f"{base}.npz")
        combined, _ = checked_npz(run / "frequency_combined/scores" / f"{base}.npz", r["score_sha256"])
        vision, _ = checked_npz(run / "frequency_clip/scores" / f"{base}.npz", v["score_hashes"][base])
        for source, key in ((baseline, "numeric_array_pairs"), (vision, "vision_array_pairs")):
            for arm, arr in source.items():
                np.testing.assert_array_equal(combined[arm], arr)
                frequency[key] += 1
    print(json.dumps(dict(dev=dev, real=real, frequency=frequency), indent=2))
    args.out.write_text(json.dumps(dict(dev=dev, real=real, frequency=frequency), indent=2) + "\n")


if __name__ == "__main__":
    main()
