"""Post-hoc robustness checks. Never used to select or tune a model."""

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from common import digest
from pulse import ARMS, swap
from score import hits, intervals


def main(raw, core, out, dest):
    x = pd.read_csv(dest / "day_parts.csv")
    primary = x[(x.batch > 1) & (x["mode"] == "primary")]
    wide = x[(x.batch > 1) & (x["mode"] == "wide")]
    assert list(primary[primary.code > 0].timely) == list(wide[wide.code > 0].timely)
    data = json.loads((out / "plc.json").read_bytes())
    startup = []
    for batch, item in enumerate(data, 1):
        if batch == 1:
            continue
        assert digest(raw / "day" / item["file"]) == item["sha"]
        for j, k in zip(item["primary"], item["wide"]):
            # No raw time intervals overlap in either band.
            assert j["raw"]["overlap"] == k["raw"]["overlap"] == 0
            for sensor in [j, k]:
                s = sensor["stats"]
                assert s["empty"] == s["deficit"]
                assert len({s["first"].get(m) for m in ("match", "edf", "edit", "timeout")}) == 1
            for a, b in zip(j["ops"], k["ops"], strict=True):
                if not a["response"] and b["response"]:
                    start = a["begin"]
                    startup.append(
                        {
                            "batch": batch,
                            "command": j["cmd"],
                            "start": start,
                            "first_of_type": int(a == j["ops"][0]),
                            "observed_ms": b["response"][0] - start,
                            "limit_ms": j["limit"],
                        }
                    )
    pd.DataFrame(startup).to_csv(dest / "day_late.csv", index=False)
    print("Resolved by wider band", startup)
    receipt = json.loads((out / "receipt.json").read_bytes())
    assert digest(out / "pulse.jsonl") == receipt["pulse.jsonl"]
    pool = json.loads((core / "stage8/agents/S8_VLM/G0P_REPORT.json").read_bytes())[
        "per_sequence"
    ]
    z = zipfile.ZipFile(raw / "TSB-AD-U.zip")
    rows = []
    count = Counter()
    for line in (out / "pulse.jsonl").open():
        r = json.loads(line)
        i = r["idx"]
        truth = pool[i]
        for arm in ARMS:
            m = r["offers"][arm + ".match"]["alarms"]
            for method in ("edf", "edit"):
                count[arm + "." + method] += int(m != r["offers"][arm + "." + method]["alarms"])
        if not any(r["offers"][a + ".strict"]["swap"] is not None for a in ARMS):
            continue
        with z.open("TSB-AD-U/" + truth["series_id"] + ".csv") as f:
            y = np.loadtxt(f, skiprows=1, delimiter=",", usecols=1)[: truth["length"]]
        a, b = intervals(y)
        starts = [v["start"] for v in truth["candidates"]]
        h = starts[: truth["k_fixed"]]
        meta = {"k": len(h), "starts": starts, "n": len(y)}
        old = hits(h, a, b)
        full = hits(starts, a, b)
        # Exact conditional null. Same series, same H0 last-window donation,
        # identical cost/NMS and a center in an admitted prediction block.
        # Each eligible grid start has equal probability. No random sampling.
        grid = list(range(0, len(y) - 239, 60))
        if grid[-1] != len(y) - 240:
            grid.append(len(y) - 240)
        blocks = [(q["start"], q["stop"]) for q in r["blocks"] if q["fit"]]

        def results(j, h=h, a=a, b=b, old=old, full=full):
            s = hits(h[:-1] + [j], a, b)
            return [len(s - old), len(s - full), len(old - s), len(s) - len(old)]

        for arm in ARMS:
            j = r["offers"][arm + ".strict"]["swap"]
            if j is None:
                continue
            # Include observed offer even if rounding moved its center
            # just across the admitted boundary.
            legal = {
                g
                for g in grid
                if any(l <= g + 120 < u for l, u in blocks) and swap(meta, [g + 120]) == g
            }
            forced = int(j not in legal)
            legal.add(j)
            actual = results(j)
            null = np.array([results(g) for g in sorted(legal)])
            row = {
                "idx": i,
                "arm": arm,
                "legal": len(legal),
                "forced": forced,
                "frac_equal_better": np.mean(null[:, 3] >= actual[3]),
            }
            for col, key in enumerate(("gained", "outside", "lost", "net")):
                row[key] = actual[col]
                row["avg_" + key] = null[:, col].mean()
            rows.append(row)
    print("Sequences differing in first alarm times relative to max matching", dict(count))
    df = pd.DataFrame(rows)
    print(
        df.groupby("arm")[
            [
                "legal",
                "forced",
                "gained",
                "avg_gained",
                "outside",
                "avg_outside",
                "lost",
                "avg_lost",
                "net",
                "avg_net",
            ]
        ]
        .sum()
        .round(3)
        .to_string()
    )
    df.to_csv(dest / "dev_placement.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--core", type=Path, default=Path("research/core_synthesis_2026_12_02"))
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    main(**vars(p.parse_args()))
