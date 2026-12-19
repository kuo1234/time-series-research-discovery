"""Cross-check all published stages and the independent #48 replay, offline."""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parents[4] / "vlm4ts_o1_temporal_scale/i48_stage2_gpt4o/results"


def paper(pdf):
    assert (
        hashlib.sha256(pdf.read_bytes()).hexdigest()
        == "71a88d513e561c4ebfc843b7628c0904f59e711e7d4821a546763a61a9329167"
    )
    text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"]).decode()
    rows = []
    for num, names in enumerate(
        [
            ["MSL", "SMAP", "Tweets"],
            ["Art", "AWS", "AdEx", "Traffic"],
            ["A1", "A2", "A3", "A4"],
        ],
        7,
    ):
        width = len(names)

        def extract(table, key, width=width):
            block = text.split(f"Table {table}:", 1)[1].splitlines()[:21]
            return [
                list(map(float, s.split()[1:]))
                for s in block
                if s.strip().startswith(key + " ") and len(s.split()) == 1 + 3 * width
            ]

        p, r = extract(num, "Precision"), extract(num, "Recall")
        for i, stage in enumerate(["ViT4TS", "VLM4TS"]):
            f = extract(num + 6, stage)[0]
            for j, (a, b, c) in enumerate(zip(p[i], r[i], f, strict=True)):
                rows.append([names[j // 3], [0.1, 0.01, 0.001][j % 3], stage, a, b, c])
    df = pd.DataFrame(
        rows, columns=["dataset", "alpha", "stage", "precision", "recall", "F1"]
    )
    assert len(df) == 66
    vit = df[df.stage == "ViT4TS"].drop(columns="stage").reset_index(drop=True)
    prev = pd.read_csv(HERE.parent / "v3_paper11/published.csv")
    prev.columns = vit.columns
    pd.testing.assert_frame_equal(prev, vit)
    print("Published F1-max by group")
    print(df.groupby(["dataset", "stage"]).F1.max().unstack())
    print("Published positive differences by alpha (precision, recall, F1)")
    for alpha, group in df.groupby("alpha"):
        delta = group.pivot(
            index="dataset", columns="stage", values=["precision", "recall", "F1"]
        )
        d = delta.xs("VLM4TS", axis=1, level=1) - delta.xs("ViT4TS", axis=1, level=1)
        print(
            alpha,
            (d > 0).sum().tolist(),
            (d == 0).sum().tolist(),
            d.mean().round(4).tolist(),
        )
    return df


def gpt():
    src = HISTORY / "i48_series_alpha_policy.csv"
    assert (
        hashlib.sha256(src.read_bytes()).hexdigest()
        == "95624bd4bae603c5bf49117adda9c2cccb8714672811738c302e5ad5614985f3"
    )
    q = pd.read_csv(src)
    q = q[q.policy.isin(["S1_ONLY", "FULL_RAW", "DELETE_ONLY", "ADD_ONLY"])]
    assert not q.duplicated(["series", "arm", "alpha", "policy"]).any()
    assert len(q) == 12 * (3 + 3 + 1) * 4
    z = q.groupby(["role", "arm", "alpha", "policy"])
    c = z[["repo_tp", "repo_fp", "repo_fn", "lost_recall", "new_recall"]].sum()
    c.columns = ["TP", "FP", "FN", "lost_events", "new_events"]
    c["ids"] = z.series.nunique()
    c["F1"] = 2 * c.TP / (2 * c.TP + c.FP + c.FN)
    out = c.reset_index()
    ledger = pd.read_csv(HISTORY / "i48_policy_aggregate.csv")
    out["grp"] = out.role.map(
        {
            "point_anomaly": "A3_point",
            "long_event": "NAB_long",
            "normal_control_declared": "NORMAL_CONTROL",
        }
    )
    match = out.merge(ledger, on=["grp", "arm", "alpha", "policy"], validate="1:1")
    assert len(match) == len(out)
    np.testing.assert_allclose(match.F1, match.repo_F1, atol=0.000051, rtol=0)
    return out


if __name__ == "__main__":
    assert __debug__
    dest = Path(sys.argv[2])
    a = paper(Path(sys.argv[1]))
    b = gpt()
    dest.mkdir(exist_ok=False)
    a.to_csv(dest / "paper_stages.csv", index=False)
    b.to_csv(dest / "gpt4o.csv", index=False, float_format="%.7f")
