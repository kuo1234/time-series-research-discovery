"""Re-evaluate affected real series using exact timestamp membership on the original score order."""
import json
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from e1_jbu_fix import CODE
import eval_real
from e1_tables import ABLATION, FUSION, JBU, real_table


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("root", "work", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    root, work, out = args.root, args.work, args.out
    out.mkdir(parents=True, exist_ok=True)
    spans = json.loads((work / "integrity/corrected_real_spans.json").read_text())
    series = json.loads((root / "stageC/run_summary.json").read_text())["series"]
    sources = [
        (root / "stageC", [root / "stageC_num", work / "fuse_real"],
         work / "fuse_real_eval/real_eval.csv.gz", root / "real_eval/real_eval.csv.gz", FUSION + ABLATION, "fusion_ablation"),
        (root / "stageD_real", [], root / "real_eval_D/real_eval.csv.gz", None, JBU, "jbu"),
    ]
    diff_rows = []
    for scores, extra, eval_file, archive, pairs, name in sources:
        old = pd.read_csv(eval_file)
        if archive:
            main = pd.read_csv(archive)
            old = pd.concat([old, main[~main.arm.isin(old.arm)]], ignore_index=True)
        if not spans:
            continue
        revised = []
        with patch.object(eval_real, "load_events", side_effect=lambda _, s: spans[s]):
            for s in spans:
                revised.extend(eval_real._job((scores, s, series[s], extra)))
        before = old[old.series.isin(spans)]
        after = pd.DataFrame(revised, columns=old.columns)
        for status, frame in (("sealed_mapping", before), ("exact_timestamp_mapping", after)):
            diff_rows.append(frame.assign(study=name, label_mapping=status))
        corrected = pd.concat([old[~old.series.isin(spans)], after], ignore_index=True)
        old_pairs = pd.DataFrame(real_table(old, pairs, name))
        new_pairs = pd.DataFrame(real_table(corrected, pairs, name))
        keys = ["study", "bench", "metric", "arm", "ref"]
        deltas = old_pairs.merge(new_pairs, on=keys, suffixes=("_old", "_corrected"), how="outer")
        deltas["delta_contrast"] = deltas.mean_corrected - deltas.mean_old
        deltas.to_csv(out / f"real_corrected_{name}.csv", index=False, float_format="%.9g")
    if diff_rows:
        pd.concat(diff_rows).to_csv(out / "real_corrected_series.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
