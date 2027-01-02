"""Rebuild the PERIOD11 tables from the public commitment. Requires only NumPy."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import independent as cpu
import portable
from portable import design


def hit(p, t, k=10):
    return (p > 0) & (k * np.abs(p - t) <= t)


def n(mask):
    return int(np.count_nonzero(mask))


def write(path, records):
    records = list(records)
    if not records:
        raise ValueError(path)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def ci(delta):
    draw = np.random.default_rng(11072032).integers(32, size=(10000, 32))
    return np.quantile(delta[draw].mean(1) * 4, [0.025, 0.975]).round(5)


class Study:
    def __init__(self, pack, out):
        rows, y = portable.verify(pack)
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        with np.load(pack, allow_pickle=False) as f:
            self.x = f["curves"]
            meta = json.loads(f["meta"].tobytes())
            self.reps = meta["reps"]

            def col(key, dtype=float):
                return np.array([r[key] for r in rows], dtype=dtype)

            self.task = col("task", str)
            self.w = col("wave", str)
            self.b = col("block", int)
            self.s = col("sigma")
            self.a = col("alpha")
            self.g = col("grid") > 0
            self.d = col("drift")
            self.A, self.B, self.C, self.D, self.neg, self.amb = [
                self.task == k for k in ("A", "B", "C", "D", "negative", "ambiguous")
            ]
            self.raw = col("p")
            self.t = self.raw.copy()
            self.t[self.B & (self.a == 0)] /= 2
            self.near = self.D & (self.t <= 48)
            self.y = y
            self.base = hit(y["N12.QD"], self.t) & self.D
            self.diag = cpu.audit(self.x, meta, f["pred"], self.raw)
        self.layers = {r: y[r + ".QD"] for r in self.reps}
        self.official = portable.summary11.summarize(rows, y)
        self.blocks = np.arange(32)

    def block_sum(self, mask):
        return np.bincount(self.b[mask], minlength=32)

    def metrics(self, name, p):
        D, t = self.D, self.t
        ok = hit(p, t)
        z = D & ok
        answered = p > 0
        delta = self.block_sum(z) - self.block_sum(self.base)
        low, high = ci(delta)
        err = {w: n(answered & self.neg & (self.w == w)) for w in design.NEG}
        return dict(
            method=name,
            D10=n(z),
            D5=n(D & hit(p, t, 20)),
            D2=n(D & hit(p, t, 50)),
            near=n(z & self.near),
            reject=n(D & ~answered),
            wrong=n(D & answered & ~z),
            half=n(D & hit(2 * p, t)),
            double=n(D & hit(p, 2 * t)),
            gain=n(z & ~self.base),
            loss=n(self.base & ~z),
            ci_low_pp=low,
            ci_high_pp=high,
            block_plus=n(delta > 0),
            block_minus=n(delta < 0),
            **{w: n(z & (self.w == w)) for w in design.WAVES},
            negative=sum(err.values()),
            **err,
            **{w: n(answered & (self.w == w)) for w in ("step", "gradual", "multi")},
            A=n(self.A & ok),
            B0=n(self.B & (self.a == 0) & ok),
            B005=n(self.B & (self.a == 0.05) & ok),
            B015=n(self.B & (self.a == 0.15) & ok),
            B030=n(self.B & (self.a == 0.3) & ok),
            C=n(self.C & ok),
        )

    def export(self, file, systems):
        rows = []
        for key, val in systems.items():
            rec = self.metrics(key, val)
            if key.endswith("_held"):
                # A/B/C have a different blocking scheme. Also avoid inference on
                # selected folds that share training observations.
                for field in [
                    "A",
                    "B0",
                    "B005",
                    "B015",
                    "B030",
                    "C",
                    "ci_low_pp",
                    "ci_high_pp",
                ]:
                    rec[field] = ""
            rows.append(rec)
        write(self.out / file, rows)

    def abc(self):
        names = self.reps + ["Xmix", "Nmix"]
        t = self.t
        tables = {key: [] for key in ("A", "B", "C", "gates", "slices")}
        for j, r in enumerate(names):
            rep = j < len(self.reps)
            v = self.y[r + ".QD"]
            ok = hit(v, t)
            for period in design.AXIS:
                # Both layouts are in block order for every P.
                z = self.A & (t == period)
                h, q = [hit(self.y[r + "." + k], t) for k in "HQ"]

                def pair(left, right):
                    return f"{n(right & ~left)}/{n(left & ~right)}"

                a = {
                    "layer": r,
                    "P": period,
                    "grid4_min_pct": round(
                        100 * abs(4 * round(period / 4) - period) / period, 4
                    ),
                    "grid1_min_pct": round(
                        100 * abs(round(period) - period) / period, 4
                    ),
                    "grid025_min_pct": round(
                        100 * abs(round(4 * period) / 4 - period) / period, 4
                    ),
                }
                for layout, g in [("fixed", ~self.g), ("jitter", self.g)]:
                    mask = z & g
                    a[layout + "_H_Q_QD"] = "/".join(
                        str(n(flag & mask)) for flag in (h, q, ok)
                    )
                    a[layout + "_H_to_Q"] = pair(h[mask], q[mask])
                    a[layout + "_vs12"] = pair(hit(self.y["N12.QD"], t)[mask], ok[mask])
                for name, flag in [("H", h), ("Q", q), ("QD", ok)]:
                    a[name + "_fixed_to_jitter"] = pair(
                        flag[z & ~self.g], flag[z & self.g]
                    )
                tables["A"].append(a)
            for alpha in [0, 0.05, 0.15, 0.3, 0.6, 1]:
                for period in [0, 72, 95, 192, 400]:
                    mask = (
                        self.B
                        & (self.a == alpha)
                        & ((period == 0) | (self.raw == period))
                    )
                    half = hit(v * 2, t)
                    b = {
                        "layer": r,
                        "alpha": alpha,
                        "P": period or "all",
                        "count": n(mask),
                        "hit": n(mask & ok),
                        "half": n(mask & half),
                        "double": n(mask & hit(v, t * 2)),
                        "reject": n(mask & (v == 0)),
                        "other": n(mask & (v > 0) & ~ok & ~half & ~hit(v, t * 2)),
                        "from06": n(
                            half[mask]
                            & ok[
                                self.B
                                & (self.a == 0.6)
                                & ((period == 0) | (self.raw == period))
                            ]
                        ),
                    }
                    if rep:
                        x, y = self.diag["local"][mask, j].T
                        finite = np.isfinite(x) & np.isfinite(y)
                        diff = x[finite] - y[finite]
                        b.update(
                            missing=n(~finite),
                            median_R2_diff=round(float(np.median(diff)), 6)
                            if len(diff)
                            else "",
                            positive=n(diff > 0),
                            over005=n(diff > 0.05),
                        )
                    tables["B"].append(b)
            for sigma in [0.06, 0.24]:
                for period in [0, 40, 96, 192, 400]:
                    cells = []
                    for amp in (1, 0.08):
                        for drift in (0, 1):
                            mask = (
                                self.C
                                & (self.s == sigma)
                                & ((period == 0) | (t == period))
                                & (self.a == amp)
                                & (self.d == drift)
                            )
                            cells.append(n(mask & ok))
                    h0, h1, l0, l1 = cells
                    tables["C"].append(
                        {
                            "layer": r,
                            "sigma": sigma,
                            "P": period or "all",
                            "per_cell": n(mask),
                            "strong": h0,
                            "strong_drift": h1,
                            "low": l0,
                            "low_drift": l1,
                            "amplitude_cost": h0 - l0,
                            "drift_strong": h0 - h1,
                            "drift_low": l0 - l1,
                            "interaction": (l0 - l1) - (h0 - h1),
                        }
                    )
            for wave in design.WAVES:
                for left, right in [
                    (32, 40),
                    (40, 48),
                    (49, 64),
                    (64, 120),
                    (120, 300),
                    (300, 600),
                ]:
                    for sigma in [0.06, 0.24]:
                        z = (
                            self.D
                            & (self.w == wave)
                            & (t >= left)
                            & (t < right)
                            & (self.s == sigma)
                        )
                        tables["slices"].append(
                            {
                                "layer": r,
                                "wave": wave,
                                "lo": left,
                                "hi": right,
                                "sigma": sigma,
                                "count": n(z),
                                "hit": n(z & ok),
                                "half": n(z & hit(2 * v, t)),
                                "double": n(z & hit(v, 2 * t)),
                                "reject": n(z & (v == 0)),
                                "gain": n(z & ok & ~self.base),
                                "loss": n(z & ~ok & self.base),
                            }
                        )
            if not rep:
                continue
            q = self.diag["pq"][:, j]
            valid = self.diag["sq"][:, j].min(1) >= 0.5
            agree = cpu.agrees(q)
            full = hit(q[:, 0], t)
            groups = {
                "D": self.D,
                "C": self.C,
                "negative": self.neg,
                **{w: self.D & (self.w == w) for w in design.WAVES},
                **{w: self.w == w for w in ("step", "gradual", "multi")},
            }
            for sig in [0.06, 0.24]:
                for amp in [1, 0.08]:
                    for drift in [0, 1]:
                        groups[f"C_{sig}_{amp}_{drift}"] = (
                            self.C
                            & (self.s == sig)
                            & (self.a == amp)
                            & (self.d == drift)
                        )
            for key, z in groups.items():
                # Never assign a correctness label to ambiguous or negative rows.
                def hits(mask, z=z, full=full):
                    return (
                        "" if (z & (self.neg | self.amb)).any() else n(z & mask & full)
                    )

                tables["gates"].append(
                    {
                        "layer": r,
                        "group": key,
                        "count": n(z),
                        "fail_R2": n(z & ~valid),
                        "full_hit_fail": hits(~valid),
                        "conflict_after_R2": n(z & valid & ~agree),
                        "full_hit_conflict": hits(valid & ~agree),
                        "conflict_all": n(z & ~agree),
                        "Q_answer": n(z & valid & agree),
                        "Q_hit": hits(valid & agree),
                        "QD_answer": n(z & (v > 0)),
                        "D_conflict_after_screen": n(
                            z
                            & self.diag["valid"][:, j, 0]
                            & ~cpu.agrees(self.diag["pd"][:, j])
                        ),
                    }
                )
        # Local P versus P/2 fit scores use synthetic truth for diagnosis only.
        long = self.D & (self.w == "weak") & (t >= 120)
        margin = []
        for i, r in enumerate(self.reps):
            full, half = self.diag["local"][long, i].T
            finite = np.isfinite(full) & np.isfinite(half)
            gap = full[finite] - half[finite]
            margin.append(
                {
                    "rep": r,
                    "count": n(long),
                    "missing": n(~finite),
                    "median_gap": round(float(np.median(gap)), 7) if len(gap) else "",
                    "positive": n(gap > 0),
                    "over005": n(gap > 0.05),
                    "QD_hit": n(long & hit(self.layers[r], t)),
                    "QD_half": n(long & hit(self.layers[r] * 2, t)),
                }
            )
        tables["weak_long"] = margin
        for key, table in tables.items():
            write(self.out / (key + ".csv"), table)

    def complement(self, systems, suffix):
        names = list(systems)
        z = np.stack([hit(v, self.t) & self.D for v in systems.values()])
        pairs = []
        for i, j in combinations(range(len(z)), 2):
            a, b = z[i], z[j]
            cell = {
                "left": names[i],
                "right": names[j],
                "both": n(a & b),
                "only_left": n(a & ~b),
                "only_right": n(b & ~a),
                "neither": n(self.D & ~(a | b)),
                "union": n(a | b),
            }
            if suffix == "QD":
                ref = self.official["pairs_QD"][names[i] + "/" + names[j]]
                cpu.check(all(cell[k] == v for k, v in ref.items()), "pair match")
            pairs.append(cell)
        write(self.out / f"pairs_{suffix}.csv", pairs)
        detail = []
        for key, ids in [("X", range(12)), ("N", range(12, 16)), ("all", range(16))]:
            a = z[list(ids)]
            total = a.sum(0)
            for i in ids:
                v = z[i]
                rows = v & ~z[15]
                detail.append(
                    {
                        "family": key,
                        "layer": names[i],
                        "total_union": n(total),
                        "unique": n(v & (total == 1)),
                        "unique_weak": n(v & (total == 1) & (self.w == "weak")),
                        "unique_low": n(v & (total == 1) & (self.w == "low")),
                        "additional_vs12": n(rows),
                        "fractional_credit_vs12": round(
                            float((1 / total[rows]).sum()), 4
                        ),
                        "additional_vs6": n(v & ~z[13]),
                        "missed_vs6": n(~v & z[13]),
                    }
                )
        write(self.out / f"coverage_{suffix}.csv", detail)

    def primary(self):
        self.export("official.csv", self.y)
        self.complement(self.layers, "QD")
        z = self.D
        t = self.t
        v = self.y["Nmix.QD"]
        good = hit(v, t)
        old = self.y["N12.QD"]
        detail = []
        for i in np.flatnonzero(
            z & ((old != v) | (hit(self.layers["N6"], t) != self.base))
        ):
            detail.append(
                dict(
                    index=i,
                    block=self.b[i],
                    wave=self.w[i],
                    P=round(t[i], 6),
                    sigma=self.s[i],
                    **{r: self.layers[r][i] for r in self.reps[-4:]},
                    Nmix=v[i],
                    gain=int(good[i] and not self.base[i]),
                    new_wrong=int(v[i] > 0 and old[i] == 0 and not good[i]),
                )
            )
        write(self.out / "changes.csv", detail)
        blocks = {
            k: self.block_sum(z & hit(self.y[k + ".QD"], t))
            for k in ["N3", "N6", "N9", "N12", "Nmix"]
        }
        delta = blocks["Nmix"] - blocks["N12"]
        pr = self.official["primary"]
        cpu.check(
            delta.sum() == pr["gain"] - pr["loss"]
            and np.allclose(ci(delta), pr["paired_block_ci95_pp"]),
            "block estimates",
        )
        write(
            self.out / "blocks.csv",
            (
                dict(
                    block=i,
                    **{k: v[i] for k, v in blocks.items()},
                    delta=delta[i],
                    pp_drop_one=round((delta.sum() - delta[i]) * 100 / 775, 6),
                )
                for i in self.blocks
            ),
        )
        self.abc()

    def folds(self, systems, tag):
        """Leave one whole D block out for selection, including its negatives."""
        names = list(systems)
        stack = np.array(list(systems.values()))
        hits = np.stack([self.block_sum(self.D & hit(p, self.t)) for p in stack])
        errors = np.stack([self.block_sum(self.neg & (p > 0)) for p in stack])
        perf = []
        for k in [*self.blocks, None]:
            train = self.blocks != k if k is not None else np.ones(32, bool)
            score = hits[:, train].sum(1)
            fp = errors[:, train].sum(1)
            cap = n(
                self.neg & (self.y["N12.QD"] > 0) & np.isin(self.b, self.blocks[train])
            )
            # A cap of 0 or 1 implies each individual class is below 3.
            feasible = fp <= cap
            if not feasible.any():
                raise ValueError("no eligible candidate")
            best = np.lexsort((np.arange(len(score)), fp, -score, ~feasible))[0]
            perf.append(
                {
                    "excluded": k if k is not None else "none",
                    "n_options": len(names),
                    "n_eligible": n(feasible),
                    "maximum": score.max(),
                    "train": score[best],
                    "errors": fp[best],
                    "cap": cap,
                    "selected": names[best],
                    "held_hits": hits[best, k] if k is not None else "",
                    "held_errors": errors[best, k] if k is not None else "",
                }
            )
        write(self.out / f"folds_{tag}.csv", perf)
        held = np.zeros_like(self.t)
        for rec in perf[:-1]:
            ix = (self.D | self.amb | self.neg) & (self.b == rec["excluded"])
            held[ix] = systems[rec["selected"]][ix]
        cpu.check(
            n(hit(held, self.t) & self.D) == sum(row["held_hits"] for row in perf[:-1]),
            "held out",
        )
        return {
            tag + "_full": systems[perf[-1]["selected"]],
            tag + "_held": held,
        }

    def votes(self):
        from reader11 import combine as frozen_vote

        predictions = {}
        for k in ("N3", "N6", "N9"):
            mids = np.stack(
                [self.layers[l if l != k else "N12"] for l in ("N3", "N6", "N9")],
                axis=1,
            )
            predictions["replace_" + k] = frozen_vote(self.layers["N12"], mids)
        vote = {"N12": self.layers["N12"]}
        for team in combinations(self.reps[:-1], 3):
            vote["+".join(team)] = frozen_vote(
                self.layers["N12"], np.stack([self.layers[r] for r in team], axis=1)
            )
        predictions.update(self.folds(vote, "votes"))
        pool = {**self.layers}
        for r in self.reps:
            for s in self.reps:
                if r == s:
                    continue
                pool[r + "|" + s] = np.where(
                    self.layers[r], self.layers[r], self.layers[s]
                )
        predictions.update(self.folds(pool, "cascade"))
        pool = {
            f"{r}.Q|{s}.D": np.where(
                self.y[r + ".Q"], self.y[r + ".Q"], self.y[s + ".D"]
            )
            for r in self.reps
            for s in self.reps
        }
        predictions.update(self.folds(pool, "split"))
        for r in ["N6", "N12"]:
            for s in ["N9", "N6", "N12"]:
                key = f"{r}.Q|{s}.D"
                predictions[key] = pool[key]
        self.export("ablation.csv", predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    study = Study(args.pack, args.out)
    study.primary()
    study.votes()
    print(study.official["primary"])
