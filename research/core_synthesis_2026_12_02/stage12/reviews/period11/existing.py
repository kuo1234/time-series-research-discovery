"""Post-hoc paired analysis of archived curves, decisions, and DEV events only."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import reader11

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "review10"))
import period_audit as audit


def table(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


def report(label, a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    print(
        label,
        len(a),
        int(a.sum()),
        int(b.sum()),
        int((a & b).sum()),
        int((a & ~b).sum()),
        int((~a & b).sum()),
        int((~a & ~b).sum()),
        int((a | b).sum()),
    )


def history():
    base = "S12_X/P1B_P2A/"
    sha = {
        r["name"]: r["input_sha"]
        for r in json.loads((ROOT / base / "index6.json").read_text())["records"]
        if r["name"].startswith("r6full_")
    }
    assert len(sha) == 40 and len(set(sha.values())) == 20
    print("N A B both Aonly Bonly neither union")
    print("Old period peak. A=L6 B=L12")
    pairs = defaultdict(lambda: defaultdict(dict))
    for name in ("periods", "spacing"):
        for r in table(base + name + ".csv"):
            w, p, _ = r["name"].split("_")
            if w not in ("base", "harm") or int(p) < 32:
                continue
            if name == "spacing":
                assert (
                    sha["r6full_fixed_" + r["name"]]
                    == sha["r6full_uneven_" + r["name"]]
                )
                arm = r["layout"] + "-sub" + r["subtract"]
            else:
                arm = r["arm"]
            row = pairs[arm][r["name"]]
            assert r["layer"] not in row
            row[r["layer"]] = int(r["active"]) and 10 * abs(
                int(r["lag"]) - int(p)
            ) <= int(p)
    for arm, items in pairs.items():
        assert len(items) == (20 if "sub" in arm else 36)
        report(arm, *zip(*[(s["6"], s["12"]) for s in items.values()]))
    print("Same 20, uneven, sub0 vs sub1")
    for l in ("6", "12"):
        report(
            l,
            *[
                [pairs["uneven-sub" + k][n][l] for n in sorted(pairs["uneven-sub1"])]
                for k in "01"
            ],
        )
    print(
        "Local injection under frozen rendering, reference & PCW. A=patch at given layer, B=L12patch"
    )
    rows = [
        r
        for j in range(6)
        for r in json.loads((ROOT / f"S12_X/P1A_P2B/r6/{j}_frozen.json").read_text())[
            "rows"
        ]
        if r["event"]
    ]
    assert len(rows) == 72
    for layer in (3, 6, 9, 12):
        widths = [r["pair"]["layers"][str(layer)]["width"] for r in rows]
        report(
            f"L{layer} mean_width={np.mean(widths):.3f}",
            *[[r["arms"][f"L{l}patch"]["target"] for r in rows] for l in (layer, 12)],
        )
    print("DEV events, A=layer B=native B0")
    ref = {r["id"]: r for r in table("S12_R/R01/index.csv") if r["E"] == "1"}
    names = ["L4", "L6", "L8", "L10", "L12"]
    data = {k: {} for k in ref}
    for r in table("S12_X/LAYER/events.csv"):
        i, k = r["id"], r["system"]
        if k not in names and not k.endswith("/mean"):
            continue
        assert (
            k not in data[i]
            and r["group_id"] == ref[i]["group"]
            and int(r["branch_usable"])
        )
        data[i][k] = int(r["system_hit"])
        assert int(r["b0_hit"]) == data[i].setdefault("B0", int(r["b0_hit"]))
    ids = sorted(data)

    def col(k):
        return np.array([data[i][k] for i in ids], bool)

    b = col("L12")
    assert np.array_equal(b, col("B0"))
    shas = np.array([ref[i]["input_sha"] for i in ids])
    groups = np.array([ref[i]["group"] for i in ids])
    assert (len(ids), len(set(shas)), len(set(groups))) == (109, 78, 9)

    def collapse(y):
        return [y[shas == key].all() for key in sorted(set(shas))]

    for layer in names[:-1]:
        a = col(layer)
        report(layer, a, b)
        report(layer + "-all_cuts", collapse(a), collapse(b))
        both = a & ~b
        fusion = col("B0+" + layer + "/mean")
        ds = [
            (fusion.astype(int) - b.astype(int))[groups == g].mean()
            for g in sorted(set(groups))
        ]
        print(
            "mean fusion: retained of Aonly, lost B, fusion_only, group_pp, leave_one_group_range",
            int(sum(both & fusion)),
            int(sum(b & ~fusion)),
            int(sum(fusion & ~(a | b))),
            round(100 * np.mean(ds), 3),
            np.round(100 * (sum(ds) - np.array([max(ds), min(ds)])) / 8, 3),
        )
    cheap = {}
    for r in table("S12_X/P0/out/arms.csv"):
        if r["system"] == "B0max":
            assert r["usable"] == "1" and r["n_events"] == "1"
            cheap[r["id"]] = bool(int(r["hits"]))
        if r["system"] in names:
            assert data[r["id"]][r["system"]] == int(r["hits"])
    assert cheap.keys() == data.keys()
    mx = np.array([cheap[i] for i in ids])
    print("A=layer B=B0max, and A-only vs both B0 and B0max")
    for layer in names[:-1]:
        a = col(layer)
        report(layer, a, mx)
        print(
            "unique vs both ID, all cuts win vs both",
            np.count_nonzero(a & ~(mx | b)),
            np.count_nonzero(collapse(a & ~(mx | b))),
        )
    stack = np.stack([col(k) for k in names])
    print(
        "union_IDs / all-cuts on union / union of all-cuts",
        stack.any(0).sum(),
        sum(collapse(stack.any(0))),
        np.any([collapse(y) for y in stack], axis=0).sum(),
    )
    print("exclusive by L4/6/8/10/12", (stack & (stack.sum(0) == 1)).sum(1))


def grid_controls(name, x, wave, m, pred):
    keep = (wave == "stable") if name == "LUDB" else np.isfinite(m)
    neg = np.isin(
        wave, ["white", "walk", "drift", "slow", "AR0.5", "AR0.9", "AR0.99", "pink"]
    )
    arms, details = audit.predict(x, pred)
    h, d = arms["harmonic"], arms["first.dip"]
    assert np.array_equal(d, reader11.dip(x))
    print(
        name,
        "step hit10 hit2 edge10 33.5 weak low neg_open gain loss full_only10 full_only_neg",
    )
    for step in (1, 0.5, 0.25):
        f, guess, score = reader11.fit(x, step)
        if step == 1:
            assert np.array_equal(f, h)
        ok = keep & audit.hit(f, m)
        base = keep & audit.hit(h, m)
        full = np.where(score[:, 0] >= 0.5, guess[:, 0], 0)
        print(
            step,
            sum(ok),
            sum(keep & audit.hit(f, m, 50)),
            sum(ok & (m <= 48)),
            sum(ok & (m == 33.5)),
            sum(ok & (wave == "weak")),
            sum(ok & (wave == "low")),
            sum(neg & (f > 0)),
            sum(ok & ~base),
            sum(base & ~ok),
            sum(keep & audit.hit(full, m)),
            sum(neg & (full > 0)),
        )
    for tag, ans in (("QD", np.where(f > 0, f, d)), ("DH", np.where(d > 0, d, h))):
        print(
            tag,
            "N 10 2 near10 neg P33.5",
            sum(keep),
            sum(keep & audit.hit(ans, m)),
            sum(keep & audit.hit(ans, m, 50)),
            sum((m <= 48) & audit.hit(ans, m)),
            sum(neg & (ans > 0)),
            sum((m == 33.5) & audit.hit(ans, m)),
        )
    return arms, details


def inspect_periods(s12r):
    for name, x, wave, m, pred in audit.synthetic(s12r):
        print(name)
        arms, detail = grid_controls(name, x, wave, m, pred)
        h, d = arms["harmonic"], arms["first.dip"]
        valid = np.isfinite(m)
        a, b = audit.hit(h, m), audit.hit(d, m)
        p = detail["harmonic"][1][:, 0]
        print("Period: N H10 H2 D10 D2 union10 grid_feasible2")
        for t in sorted(set(m[valid])):
            sel = m == t
            print(
                t,
                sum(sel),
                *(
                    int(sum(sel & z))
                    for z in (a, audit.hit(h, m, 50), b, audit.hit(d, m, 50), a | b)
                ),
                int(50 * min(abs(audit.LAG[1:] - t)) <= t),
            )
        if name != "P9":
            continue
        roster = audit.indexed((s12r / "PERIOD9/truth.csv").read_bytes())
        sigma = np.array([float(roster[k]["sigma"] or 0) for k in sorted(roster)])
        print(
            "wave noise N H10 H2 D10 D2 union10 H_half H_abstain H_full_before_gates10"
        )
        for w in sorted(set(wave[valid])):
            for s in (0.06, 0.24):
                sel = (wave == w) & (sigma == s)
                print(
                    w,
                    s,
                    int(sel.sum()),
                    *(
                        int((sel & z).sum())
                        for z in (
                            a,
                            audit.hit(h, m, 50),
                            b,
                            audit.hit(d, m, 50),
                            a | b,
                            audit.hit(2 * h, m),
                            h == 0,
                            audit.hit(p, m),
                        )
                    ),
                )
        for sel in (m <= 48, valid & (m > 48), wave == "weak", wave == "low"):
            print(
                "N, H reject, ungated right among rejects, ungated double or half among rejects",
                sum(sel),
                sum(sel & (h == 0)),
                sum(sel & (h == 0) & audit.hit(p, m)),
                sum(sel & (h == 0) & (audit.hit(2 * p, m) | audit.hit(p, 2 * m))),
            )
        neg = ~valid & ~np.isin(wave, ["step", "gradual", "multi"])
        raw = audit.merit(x)[::3].max(axis=1)
        print(
            "Negatives: N, full R2>=.5 without half gate, final H",
            sum(neg),
            sum(neg & (raw >= 0.5)),
            sum(neg & (h > 0)),
        )
        print("H near-boundary trough")
        for mask in [
            (m <= 48) & np.isin(wave, ["base", "saw", "pulse"]),
            (m > 48) & np.isin(wave, ["base", "saw", "pulse"]),
        ]:
            report("H vs D", a[mask], b[mask])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("s12r", type=Path)
    parser.add_argument("packs", type=Path)
    args = parser.parse_args()
    history()
    inspect_periods(args.s12r)
    grid_controls("LUDB", *audit.real(args.packs))
