#!/usr/bin/env python3
"""decide.py 的合成測試（只用合成資料；不讀任何真實結果）。

執行：python3 -m unittest -v test_decide.py（在本目錄）
"""
from __future__ import annotations

import copy
import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decide as d  # noqa: E402

STRATA = d.STRATA
N_GROUPS = 30
OPP_GROUPS = {10, 11, 12}  # TSB-MULTI 中的 3 組、6 條


# ---------------------------------------------------------------------------
# 合成世界
# ---------------------------------------------------------------------------
def summary(delta, lo, hi, n=60, g=30, seed=None):
    out = {"delta": delta, "ci95_low": lo, "ci95_high": hi, "n_series": n, "n_groups": g}
    if seed is not None:
        out.update(bootstrap_seed=seed, bootstrap_replicates=d.BOOTSTRAPS)
    return out


def contrast_from(overall, strata, seed=None, **names):
    """手寫摘要（三層各 20 條／10 組）。overall/strata 是 (delta, lo, hi)。"""
    return {**names, "metric": "VUS-PR",
            "overall": summary(*overall, seed=seed),
            "strata": {s: summary(*strata.get(s, overall), n=20, g=10, seed=seed) for s in STRATA}}


class World:
    """60 條序列、30 組；每組 2 條同層；組 10–12 是 OPPORTUNITY。

    offsets[method] = 相對 B0 的位移：數值或 callable(stratum, family) → float。
    """

    def __init__(self, offsets=None, noise=0.002, base=0.4):
        self.ids, self.records, self.family = [], {}, {}
        for g in range(N_GROUPS):
            for k in range(2):
                sid = f"S{g:02d}_{k}"
                self.ids.append(sid)
                self.records[sid] = {"group_id": f"G{g:02d}", "stratum": STRATA[g // 10]}
                self.family[sid] = "OPPORTUNITY" if g in OPP_GROUPS else f"FAM{g % 4}"
        default = {"B0": 0.0, "P1": 0.0, "P2": 0.03, "APP": 0.01, "gate-only": 0.01,
                   "P3-RANK": 0.07, "P3-PATH": 0.09, "P4-ROUTE": 0.08, "P4-SERIES": 0.05, "P4-LEN": 0.02,
                   "P4-ROUTE+PT": 0.09, "MSAD-Vote": 0.05, "MSAD-Avg3": 0.05, "MSAD-local": 0.05,
                   "OE": 0.04, "OE+PT": 0.04, "P2+PT": 0.035}
        default.update(offsets or {})
        self.offsets = default
        self.noise, self.base = noise, base
        self.per_id = {m: self.values(m) for m in default}

    def values(self, method):
        names = sorted(self.offsets)
        m_idx = names.index(method)
        out = {}
        for i, sid in enumerate(self.ids):
            off = self.offsets[method]
            off = off(self.records[sid]["stratum"], self.family[sid]) if callable(off) else off
            jitter = 0.0 if method == "B0" or self.noise == 0 else ((i * 7 + m_idx * 3) % 5 - 2) * self.noise
            out[sid] = {"VUS-PR": self.base + off + jitter, "AUC-PR": 0.3}
        return out

    def pick(self, *methods):
        return copy.deepcopy({m: self.per_id[m] for m in methods})

    def contrast(self, left, right, seed, *, with_right=True):
        rc = d.recompute_contrast(self.per_id, left, right, self.records, seed, "world")

        def fmt(s):
            return {"delta": s["delta"], "ci95_low": s["lo"], "ci95_high": s["hi"], "n_series": s["n_series"],
                    "n_groups": s["n_groups"], "bootstrap_seed": seed, "bootstrap_replicates": d.BOOTSTRAPS}
        out = {"left": left, "metric": "VUS-PR", "overall": fmt(rc["overall"]),
               "strata": {s: fmt(rc["strata"][s]) for s in STRATA}}
        if with_right:
            out["right"] = right
        return out, rc

    # ---- 結果檔 ----
    def phase1(self, decision="NO_ZERO_SHOT_GAIN", combo="B0", delta=0.0, lo=-0.01, hi=0.01):
        oof = [{"id": sid, "group_id": r["group_id"], "stratum": r["stratum"], "fold": 1,
                "B0_VUS-PR": self.per_id["B0"][sid]["VUS-PR"], "combo_VUS-PR": self.per_id["P1"][sid]["VUS-PR"]}
               for sid, r in self.records.items()]
        selected = {"R": None, "T": None, "H": None}
        if combo != "B0":
            selected["R"] = combo
        return {"schema": d.SCHEMAS["PHASE1"],
                "outer": {"oof": oof, "summary": {"delta_VUS-PR": delta, "ci95_low": lo, "ci95_high": hi,
                                                  "strata_delta_VUS-PR": {s: delta for s in STRATA},
                                                  "decision": decision}},
                "final": {"combination": combo, "final_arm_key": combo, "selected": selected}}

    def p2(self):
        seed = d.BOOTSTRAP_SEEDS["P2"]
        primary, _ = self.contrast("P2", "P1", seed)
        primary["decision"] = d.classify("P2", d.read_contrast(primary, "w", seed, d.Issues()))
        b0, _ = self.contrast("P2", "B0", seed)
        return {"schema": d.SCHEMAS["P2"], "cohort_n": len(self.ids), "primary_P2_minus_P1": primary,
                "secondary_P2_minus_B0": b0,
                "required_P2_contrasts": {"P2_minus_B0": copy.deepcopy(b0),
                                          "P2_minus_APP": self.contrast("P2", "APP", seed)[0],
                                          "P2_minus_gate-only": self.contrast("P2", "gate-only", seed)[0]},
                "gate_weights": {"P2": {}}, "per_id_metrics": self.pick("P2", "P1", "B0", "APP", "gate-only")}

    def p3(self):
        seed = d.BOOTSTRAP_SEEDS["P3"]
        primary, raw = {}, {}
        for arm in d.P3_ARMS:
            c, rc = self.contrast(arm, "P2", seed, with_right=False)
            raw[arm] = d.centered_p(rc["samples"], rc["overall"]["delta"])
            c["raw_p_centered_group_bootstrap"] = raw[arm]
            primary[arm] = c
        holm = d.holm_adjust(raw)
        for arm in d.P3_ARMS:
            primary[arm]["holm"] = holm[arm]
            primary[arm]["decision"] = d.classify("P3", d.read_contrast(primary[arm], "w", seed, d.Issues()),
                                                  holm_passed=holm[arm]["holm_reject_alpha_0_05"])
        secondary = {arm: {"minus_B0": self.contrast(arm, "B0", seed, with_right=False)[0],
                           "minus_P1": self.contrast(arm, "P1", seed, with_right=False)[0]} for arm in d.P3_ARMS}
        return {"schema": d.SCHEMAS["P3"], "cohort_n": len(self.ids), "primary_arm_minus_P2": primary,
                "holm_family": {"arms_in_fixed_order": list(d.P3_ARMS), "alpha": 0.05,
                                "adjusted_p_values": copy.deepcopy(holm)},
                "secondary": secondary, "path_gate_weights": {},
                "per_id_metrics": self.pick("P2", "P1", "B0", *d.P3_ARMS)}

    def p4(self):
        seed = d.BOOTSTRAP_SEEDS["P4"]
        primary, _ = self.contrast("P4-ROUTE", "P2", seed)
        primary["decision"] = d.classify("P4", d.read_contrast(primary, "w", seed, d.Issues()))
        contrasts = {f"{a}_minus_{b}": self.contrast(a, b, seed)[0] for a, b in (
            ("P4-ROUTE", "P2"), ("P4-ROUTE", "P4-SERIES"), ("P4-ROUTE", "P4-LEN"), ("P4-SERIES", "P2"),
            ("P4-ROUTE", "B0"), ("P4-SERIES", "B0"), ("P4-LEN", "B0"), ("P2", "B0"))}
        return {"schema": d.SCHEMAS["P4"], "arm": "P4-ROUTE", "cohort_n": len(self.ids),
                "primary_P4_minus_P2": primary, "secondary_P4_minus_B0": copy.deepcopy(contrasts["P4-ROUTE_minus_B0"]),
                "vus_pr_contrasts": contrasts, "gate_weights": {}, "gates_by_arm": {},
                "per_id_metrics": self.pick("P4-ROUTE", "P4-SERIES", "P4-LEN", "P2", "B0"),
                "incart_guard": "NOT_MET_UNAVAILABLE"}

    def pt(self):
        seed = d.BOOTSTRAP_SEEDS["PT"]
        primary, _ = self.contrast("P4-ROUTE+PT", "P4-ROUTE", seed)
        primary["decision"] = d.classify("PT", d.read_contrast(primary, "w", seed, d.Issues()))
        primary["median_one"] = summary(0.01, 0.0, 0.02, n=10, g=5, seed=seed)
        return {"arm": "P4-ROUTE+PT", "primary_PT_minus_ROUTE": primary,
                "versus": {r: {"VUS-PR": self.contrast("P4-ROUTE+PT", r, seed)[0]} for r in ("P2", "B0")},
                "edb_eligible": False, "per_id_metrics": self.pick("P4-ROUTE+PT", "P4-ROUTE", "P2", "B0")}

    def msad(self):
        return {"schema": "s7-p4-msad-evaluation-v1", "bootstrap_seed": d.A5_SEED,
                "per_id_metrics": self.pick(*d.A5_METHODS)}

    @staticmethod
    def incart(**deltas):
        out = {}
        for key, (left, right) in d.INCART_CONTROLS.items():
            if key in deltas and deltas[key] is not None:
                out[key] = {"contrast": f"{left} - {right}", "unit": "patient", "full_pool_final_model": True,
                            "seeds": d.TRAINING_SEEDS,
                            "p5_db_bootstrap": {"left": left, "right": right, "difference": deltas[key], "n_units": 40}}
        return out

    def run(self, **kw):
        args = dict(phase1=self.phase1(), p2=self.p2(), p3=self.p3(), p4=self.p4(), family=self.family)
        args.update(kw)
        return d.run(**args)


ALL_INCART = dict(P2=0.0, **{"P3-RANK": 0.0, "P3-PATH": 0.0, "P4-ROUTE": 0.0})


def errors(result):
    return [i for i in result["issues"] if i["level"] == "ERROR"]


def row(result, path):
    return next(r for r in result["edb_selection"]["rows"] if r["path"] == path)


# ---------------------------------------------------------------------------
# 判定表
# ---------------------------------------------------------------------------
class ClassifyTests(unittest.TestCase):
    def c(self, overall, **strata):
        return d.read_contrast(contrast_from(overall, strata), "t", None, d.Issues())

    def test_harm_first_ucr_guard_beats_positive_overall(self):
        c = self.c((0.05, 0.03, 0.07), UCR=(-0.10, -0.15, -0.0501))
        self.assertEqual(d.classify("P2", c), "READOUT_HARMFUL")
        self.assertEqual(d.classify("P3", c, holm_passed=True), "P3_HARMFUL")
        self.assertEqual(d.classify("P4", c), "P4_HARMFUL")

    def test_ucr_upper_exactly_minus_05_is_not_harmful(self):
        c = self.c((0.05, 0.03, 0.07), UCR=(-0.10, -0.15, -0.05))
        self.assertEqual(d.classify("P2", c), "READOUT_POSITIVE_SMALL")  # UCR 守衛使它不能 EFFECTIVE

    def test_overall_upper_below_zero_harmful_even_without_holm(self):
        c = self.c((-0.03, -0.05, -0.001))
        self.assertEqual(d.classify("P3", c, holm_passed=False), "P3_HARMFUL")

    def test_effective_boundaries(self):
        self.assertEqual(d.classify("P4", self.c((0.02, 0.001, 0.04))), "P4_EFFECTIVE")
        self.assertEqual(d.classify("P4", self.c((0.0199999, 0.001, 0.04))), "P4_POSITIVE_SMALL")
        self.assertEqual(d.classify("P4", self.c((0.03, 0.0, 0.06))), "P4_NO_GAIN")  # 下界恰為 0 不算 > 0
        self.assertEqual(d.classify("P4", self.c((0.03, 0.01, 0.05), UCR=(-0.02, -0.0499, 0.01))), "P4_EFFECTIVE")
        self.assertEqual(d.classify("P4", self.c((0.03, 0.01, 0.05), UCR=(-0.02, -0.05, 0.01))), "P4_POSITIVE_SMALL")
        self.assertEqual(d.classify("P4", self.c((0.03, 0.01, 0.05), **{"TSB-SINGLE": (-0.0300001, -0.06, 0.0)})),
                         "P4_POSITIVE_SMALL")

    def test_p3_needs_holm_for_positive_categories(self):
        c = self.c((0.05, 0.02, 0.08))
        self.assertEqual(d.classify("P3", c, holm_passed=True), "P3_EFFECTIVE")
        self.assertEqual(d.classify("P3", c, holm_passed=False), "P3_NO_GAIN")

    def test_fail_closed_nan_and_missing_stratum(self):
        bad = contrast_from((0.05, 0.02, 0.08), {})
        bad["overall"]["ci95_low"] = float("nan")
        with self.assertRaises(d.DecideError):
            d.read_contrast(bad, "t", None, d.Issues())
        bad = contrast_from((0.05, 0.02, 0.08), {})
        del bad["strata"]["UCR"]
        with self.assertRaises(d.DecideError):
            d.read_contrast(bad, "t", None, d.Issues())

    def test_holm_boundary(self):
        h = d.holm_adjust({"P3-RANK": 0.025, "P3-PATH": 0.04})
        self.assertEqual(h["P3-RANK"]["holm_adjusted_p"], 0.05)
        self.assertTrue(h["P3-RANK"]["holm_reject_alpha_0_05"] and h["P3-PATH"]["holm_reject_alpha_0_05"])
        h = d.holm_adjust({"P3-RANK": 0.026, "P3-PATH": 0.04})
        self.assertFalse(h["P3-RANK"]["holm_reject_alpha_0_05"] or h["P3-PATH"]["holm_reject_alpha_0_05"])
        self.assertAlmostEqual(h["P3-PATH"]["holm_adjusted_p"], 0.052)  # step-down 單調
        h = d.holm_adjust({"P3-RANK": 0.01, "P3-PATH": 0.051})
        self.assertTrue(h["P3-RANK"]["holm_reject_alpha_0_05"])
        self.assertFalse(h["P3-PATH"]["holm_reject_alpha_0_05"])
        h = d.holm_adjust({"P3-RANK": 0.03, "P3-PATH": 0.03})  # 同值依固定順序，RANK 先
        self.assertEqual(h["P3-RANK"]["holm_rank"], 1)

    def test_concentration_flag_boundary(self):
        self.assertIsNone(d.concentration_flag("READOUT_EFFECTIVE", 0.01))
        self.assertEqual(d.concentration_flag("READOUT_EFFECTIVE", 0.0099999), d.CONCENTRATED)
        self.assertEqual(d.concentration_flag("P3_POSITIVE_SMALL", -0.02), d.CONCENTRATED)
        self.assertIsNone(d.concentration_flag("P4_NO_GAIN", -0.02))
        self.assertIsNone(d.concentration_flag("P4_HARMFUL", -0.02))
        self.assertEqual(d.concentration_flag("P4_EFFECTIVE", None), d.SENS_UNAVAILABLE)

    def test_model_selection_flags_boundary(self):
        def c(delta, lo):
            return {"overall": {"delta": delta, "lo": lo, "hi": delta + 0.02}}
        self.assertEqual(d.model_selection_flags(c(0.01, 0.001), c(0.01, 0.001), c(0.02, 0.001)), [d.BEATS_MS])
        self.assertEqual(d.model_selection_flags(c(0.0099999, 0.001), c(0.02, 0.01), c(0.02, 0.001)), [d.COMPARABLE_MS])
        self.assertEqual(d.model_selection_flags(c(0.02, 0.0), c(0.02, 0.01), c(0.02, 0.001)), [d.COMPARABLE_MS])
        self.assertEqual(d.model_selection_flags(c(0.02, 0.01), c(-0.01, -0.03), c(0.02, 0.001)), [d.BELOW_MS])
        self.assertEqual(d.model_selection_flags(c(0.02, 0.01), c(-0.0099999, -0.03), c(0.02, 0.001)),
                         [d.COMPARABLE_MS])
        self.assertEqual(d.model_selection_flags(c(0.02, 0.01), c(0.02, 0.01), c(0.02, 0.0)),
                         [d.BEATS_MS, d.GATE_NOT_BETTER])
        self.assertEqual(d.model_selection_flags(None, c(0.02, 0.01), None), [d.MS_UNAVAILABLE, d.OE_UNAVAILABLE])


class BootstrapReplicationTests(unittest.TestCase):
    def test_matches_s7_p1_paired_group_bootstrap(self):
        sys.path.insert(0, str(HERE.parent / "S7_P1"))
        try:
            import s7_p1
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"s7_p1 無法載入：{exc}")
        rng = np.random.default_rng(5)
        deltas = {f"s{i}": float(rng.normal(0.01, 0.05)) for i in range(90)}
        groups = {sid: f"g{int(sid[1:]) % 37}" for sid in deltas}
        mine = d.group_bootstrap(deltas, groups, 202712110701)
        ref = s7_p1.paired_group_bootstrap(deltas, groups, replicates=d.BOOTSTRAPS, seed=202712110701)
        self.assertEqual(mine[:3], ref[:3])
        np.testing.assert_array_equal(mine[3], ref[3])


# ---------------------------------------------------------------------------
# 端到端（合成結果檔）
# ---------------------------------------------------------------------------
class EndToEndTests(unittest.TestCase):
    def test_controls_and_inline_gates(self):
        w = World()
        p4 = w.p4()
        for key, left, right in (
            ("mean_gate_control", "P4-ROUTE", "ROUTE-mean-gate"),
            ("series_window_mean_control", "P4-SERIES", "SERIES-window-mean-gate"),
        ):
            c = contrast_from((.02, .01, .03), {}, d.BOOTSTRAP_SEEDS["P4"], left=left, right=right)
            p4[key] = {"formal_minus_control": {"VUS-PR": c, "AUC-PR": dict(c, metric="AUC-PR")}}
        p4["mean_gate_control"]["ran"] = True
        p4["per_id_gate_weights"] = {s: [1., 0., 0., 0., 0., 0., 0.] for s in w.ids}
        result = w.run(p4=p4)
        self.assertEqual(errors(result), [])
        text = d.render_markdown(result)
        self.assertIn("P4-SERIES − SERIES-window-mean-gate (VUS-PR)", text)
        self.assertIn("P4-ROUTE − ROUTE-mean-gate (AUC-PR)", text)
        self.assertEqual(result["gates_by_family"]["P4-ROUTE"]["by_family"]["FAM0"]["mean"]["B0"], 1)

    def test_incart_names_and_conflict(self):
        entry = World.incart(P2=-.02)["P2"]
        helper = entry["p5_db_bootstrap"]
        helper["point_estimate"] = helper.pop("difference")
        self.assertEqual(d.read_incart({"P2": entry}, d.Issues())["P2"]["status"], d.MET)
        helper["difference"] = -.021
        self.assertEqual(d.read_incart({"P2": entry}, d.Issues())["P2"]["status"], d.ERROR)
        entry.pop("p5_db_bootstrap")
        entry["difference"] = -.021
        self.assertEqual(d.read_incart({"P2": entry}, d.Issues())["P2"]["status"], d.NOT_MET)
        del entry["seeds"]
        self.assertEqual(d.read_incart({"P2": entry}, d.Issues())["P2"]["status"], d.UNAVAILABLE)

    def test_msad_wide_csv(self):
        w = World()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "series.csv"
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "group_id", "fold", "stratum", "family",
                                 *(m+"__VUS-PR" for m in d.A5_METHODS)])
                for s in w.ids:
                    writer.writerow([s, w.records[s]["group_id"], 1, w.records[s]["stratum"], w.family[s],
                                     *(w.per_id[m][s]["VUS-PR"] for m in d.A5_METHODS)])
            r = w.run(pt=w.pt(), msad=d.load_msad(path))
            self.assertEqual(len(r["p4_a5"]["comparisons"]), 8)
            self.assertTrue(all(c["status"] == "OK" for c in r["p4_a5"]["sensitivity"].values()))

    def test_single_bootstrap_step_drift_stops(self):
        w = World()
        p3 = w.p3()
        p3["primary_arm_minus_P2"]["P3-RANK"]["raw_p_centered_group_bootstrap"] += 1/10001
        r = w.run(p3=p3)
        self.assertEqual(r["edb_selection"]["outcome"]["result"], "STOP")
        self.assertTrue(any("由逐序列值重算" in e["message"] for e in errors(r)))

    def test_consistent_world_has_no_errors_and_rank_selected_when_both_arms_met(self):
        w = World()  # PATH 的點估計比 RANK 大
        result = w.run(incart=World.incart(**ALL_INCART))
        self.assertEqual(errors(result), [])
        self.assertEqual(row(result, "P3-RANK")["status"], d.MET)
        self.assertEqual(row(result, "P3-PATH")["status"], d.MET)
        self.assertGreater(result["P3"]["arms"]["P3-PATH"]["primary"]["overall"]["delta"],
                           result["P3"]["arms"]["P3-RANK"]["primary"]["overall"]["delta"])
        out = result["edb_selection"]["outcome"]
        self.assertEqual((out["result"], out["path"]), ("SELECTED", "P3-RANK"))

    def test_path_selected_only_when_rank_fails(self):
        w = World({"P3-RANK": 0.03})  # RANK − P2 = 0 → NO_GAIN
        result = w.run(incart=World.incart(**ALL_INCART))
        self.assertEqual(row(result, "P3-RANK")["status"], d.NOT_MET)
        self.assertEqual(result["edb_selection"]["outcome"]["path"], "P3-PATH")

    def test_incart_missing_fails_p2_p3_p4_paths(self):
        w = World()
        result = w.run(incart=None)
        self.assertEqual(errors(result), [])
        for path in ("P3-RANK", "P3-PATH", "P4-ROUTE", "P2"):
            r = row(result, path)
            self.assertEqual(r["conditions"]["d"]["status"], d.UNAVAILABLE, path)
            self.assertEqual(r["status"], d.NOT_MET, path)
            self.assertEqual(r["conditions"]["a"]["status"], d.MET, path)  # 只有 INCART 不成立
        self.assertEqual(result["edb_selection"]["outcome"]["result"], "BLOCKED")

    def test_incart_partial_only_unlocks_its_own_path(self):
        w = World()
        result = w.run(incart=World.incart(P2=-0.02))  # 恰在門檻：≥ −.020 成立
        self.assertEqual(row(result, "P3-RANK")["conditions"]["d"]["status"], d.UNAVAILABLE)
        self.assertEqual(row(result, "P2")["conditions"]["d"]["status"], d.MET)
        self.assertEqual(result["edb_selection"]["outcome"]["path"], "P2")
        result = w.run(incart=World.incart(P2=-0.0201))
        self.assertEqual(result["edb_selection"]["outcome"]["result"], "BLOCKED")

    def test_incart_invalid_entry_stops(self):
        w = World()
        inc = World.incart(**ALL_INCART)
        inc["P3-RANK"]["p5_db_bootstrap"]["difference"] = float("nan")
        result = w.run(incart=inc)
        self.assertEqual(result["edb_selection"]["outcome"]["result"], "STOP")
        inc = World.incart(**ALL_INCART)
        inc["P4-ROUTE"]["contrast"] = "P4-ROUTE - B0"
        self.assertEqual(w.run(incart=inc)["edb_selection"]["outcome"]["result"], "STOP")

    def test_harm_first_end_to_end_ucr(self):
        w = World({"P2": lambda s, f: -0.10 if s == "UCR" else 0.15})
        result = w.run(incart=World.incart(**ALL_INCART))
        self.assertGreater(result["P2"]["primary"]["overall"]["lo"], 0)  # 全體是正的
        self.assertEqual(result["P2"]["decision"], "READOUT_HARMFUL")
        self.assertEqual(errors(result), [])

    def test_p1_row_selected_when_phase1_qualifies(self):
        w = World({"P3-RANK": 0.03, "P3-PATH": 0.03, "P4-ROUTE": 0.03, "P2": 0.0})
        result = w.run(phase1=w.phase1("POSITIVE_SMALL", "R2", 0.01, 0.002, 0.02))
        self.assertEqual(errors(result), [])
        self.assertEqual(result["edb_selection"]["outcome"]["path"], "P1")

    def test_holm_boundary_end_to_end(self):
        w = World({"P3-RANK": 0.035, "P3-PATH": 0.034})
        for raws, expect in (((0.025, 0.04), "P3_POSITIVE_SMALL"), ((0.026, 0.04), "P3_NO_GAIN")):
            p3 = w.p3()
            holm = d.holm_adjust(dict(zip(d.P3_ARMS, raws)))
            for arm, raw in zip(d.P3_ARMS, raws):
                p3["primary_arm_minus_P2"][arm]["raw_p_centered_group_bootstrap"] = raw
                p3["primary_arm_minus_P2"][arm]["holm"] = holm[arm]
                p3["holm_family"]["adjusted_p_values"][arm] = holm[arm]
                p3["primary_arm_minus_P2"][arm]["decision"] = expect
            result = w.run(p3=p3, recompute=False)
            self.assertEqual(errors(result), [], raws)
            self.assertEqual(result["P3"]["arms"]["P3-RANK"]["decision"], expect)

    def test_file_decision_that_ignores_holm_is_flagged_and_stops(self):
        w = World()
        p3 = w.p3()
        raws = {"P3-RANK": 0.03, "P3-PATH": 0.03}  # Holm 後兩臂都是 .06
        holm = d.holm_adjust(raws)
        for arm in d.P3_ARMS:
            p3["primary_arm_minus_P2"][arm].update(raw_p_centered_group_bootstrap=raws[arm], holm=holm[arm])
            p3["holm_family"]["adjusted_p_values"][arm] = holm[arm]
        result = w.run(p3=p3, recompute=False, incart=World.incart(**ALL_INCART))  # 檔案仍寫 P3_EFFECTIVE
        self.assertEqual(result["P3"]["arms"]["P3-RANK"]["decision"], "P3_NO_GAIN")
        self.assertTrue(any("判定不一致" in e["message"] for e in errors(result)))
        self.assertEqual(result["edb_selection"]["outcome"]["result"], "STOP")

    def test_p4_beats_p2_but_loses_to_series_claim_scope(self):
        w = World({"P4-SERIES": 0.12})
        result = w.run()
        p4 = result["P4"]
        self.assertEqual(p4["decision"], "P4_EFFECTIVE")
        self.assertLess(p4["secondary"]["P4-ROUTE − P4-SERIES"]["overall"]["hi"], 0)
        self.assertIn("加入零樣本專家集合有用", p4["claim"])
        self.assertIn("相對 P4-SERIES 輸：不能支持「逐欄的局部路由」", p4["claim"])
        self.assertNotIn("支持「逐欄的局部路由」；", p4["claim"].replace("不能支持", ""))

    def test_p4_series_and_len_both_beaten(self):
        result = World({"P4-SERIES": 0.05, "P4-LEN": 0.02}).run()
        self.assertIn("也贏 P4-SERIES", result["P4"]["claim"])
        self.assertIn("也贏 P4-LEN", result["P4"]["claim"])

    def test_concentration_flag_end_to_end(self):
        for inside, expect in ((0.0078125, d.CONCENTRATED), (0.015625, None)):
            w = World({"P2": lambda s, f, x=inside: 0.25 if f == "OPPORTUNITY" else x}, noise=0.0)
            result = w.run()
            p2 = result["P2"]
            self.assertTrue(d.is_positive(p2["decision"]))
            sens = p2["sensitivity"]["P2 − P1"]
            self.assertEqual((sens["status"], sens["n_removed"]), ("OK", 6))
            self.assertEqual(sens["delta"], inside)
            self.assertEqual(p2["flag"], expect)
            if expect:
                self.assertIn("增益主要來自單一資料族", p2["claim"])

    def test_phase1_consistency_mismatch_listed(self):
        w = World()
        p2 = w.p2()
        p2["per_id_metrics"]["P1"]["S05_1"]["VUS-PR"] += 1e-6
        result = w.run(p2=p2, recompute=False)
        c = result["P2"]["phase1_consistency"]
        self.assertEqual(c["status"], "INCONSISTENT")
        self.assertEqual([(m["method"], m["id"]) for m in c["mismatches"]], [("P1", "S05_1")])
        self.assertEqual(result["edb_selection"]["outcome"]["result"], "STOP")
        self.assertIn("S05_1", d.render_markdown(result))

    def test_phase1_consistency_within_tolerance(self):
        w = World()
        ph = w.phase1()
        ph["outer"]["oof"][3]["B0_VUS-PR"] += 5e-10
        result = w.run(phase1=ph)
        self.assertEqual(result["P2"]["phase1_consistency"]["status"], "CONSISTENT")
        self.assertEqual(errors(result), [])

    def test_nan_and_missing_field_stop(self):
        w = World()
        p4 = w.p4()
        p4["primary_P4_minus_P2"]["strata"]["UCR"]["ci95_high"] = float("nan")
        result = w.run(p4=p4, incart=World.incart(**ALL_INCART))
        self.assertEqual(result["edb_selection"]["outcome"]["result"], "STOP")
        self.assertTrue(any("非有限" in e["message"] for e in errors(result)))
        p2 = w.p2()
        del p2["secondary_P2_minus_B0"]
        result = w.run(p2=p2)
        self.assertEqual(result["edb_selection"]["outcome"]["result"], "STOP")
        self.assertEqual(row(result, "P2")["conditions"]["b"]["status"], d.ERROR)

    def test_missing_stage_stops_with_provisional_hint(self):
        w = World()
        result = w.run(p4=None, incart=World.incart(**ALL_INCART))
        out = result["edb_selection"]["outcome"]
        self.assertEqual(out["result"], "STOP")
        self.assertEqual(out["provisional_first_met_path_no_force"], "P3-RANK")

    def test_recompute_detects_tampered_ci(self):
        w = World()
        p2 = w.p2()
        p2["primary_P2_minus_P1"]["overall"]["ci95_low"] -= 0.001
        result = w.run(p2=p2)
        self.assertTrue(any("重算" in e["where"] for e in errors(result)))
        self.assertEqual(errors(w.run(p2=p2, recompute=False)), [])

    def test_sensitivity_unavailable_without_per_id(self):
        w = World()
        p3 = w.p3()
        del p3["per_id_metrics"]
        result = w.run(p3=p3)
        sens = result["P3"]["arms"]["P3-RANK"]["sensitivity"]["P3-RANK − P2"]
        self.assertEqual(sens["status"], d.SENS_UNAVAILABLE)
        self.assertTrue(any("per_id_metrics" in n for n in sens["need"]))
        self.assertEqual(result["P3"]["arms"]["P3-RANK"]["flag"], d.SENS_UNAVAILABLE)
        self.assertEqual(errors(result), [])  # 只報告；P3 的逐序列值不是必要
        p2 = w.p2()
        del p2["per_id_metrics"]
        self.assertTrue(errors(w.run(p2=p2)))  # P2 必須能和 Phase 1 逐條比對
        self.assertIn(d.SENS_UNAVAILABLE, d.render_markdown(result))

    def test_family_manifest_missing(self):
        result = World().run(family=None)
        self.assertEqual(result["P2"]["sensitivity"]["P2 − P1"]["status"], d.SENS_UNAVAILABLE)
        self.assertTrue(any("dev_series_v1.csv" in n for n in result["P2"]["sensitivity"]["P2 − P1"]["need"]))

    def test_pt_does_not_enter_edb_and_gets_sensitivity(self):
        w = World()
        base = w.run(incart=None)
        with_pt = w.run(pt=w.pt(), incart=None)
        self.assertEqual(base["edb_selection"]["outcome"], with_pt["edb_selection"]["outcome"])
        self.assertEqual(with_pt["PT"]["verified"], "OK")
        self.assertEqual(with_pt["PT"]["sensitivity"]["P4-ROUTE+PT − P4-ROUTE"]["status"], "OK")

    def test_a5_flags_only_change_claim(self):
        w = World({"MSAD-Vote": 0.0675, "MSAD-local": 0.06, "OE": 0.08})
        result = w.run(pt=w.pt(), msad=w.msad(), incart=World.incart(**ALL_INCART))
        a5 = result["p4_a5"]
        self.assertTrue(all(c["status"] == "OK" for c in a5["comparisons"].values()), a5["comparisons"])
        self.assertIn(d.BEATS_MS, a5["flags"])
        self.assertIn(d.GATE_NOT_BETTER, a5["flags"])  # ROUTE − OE ≈ 0，CI 下界 ≤ 0
        self.assertIn("勝過同條件下的模型選擇", result["P4"]["claim"])
        self.assertEqual(result["P4"]["decision"], "P4_EFFECTIVE")
        self.assertEqual(result["edb_selection"]["outcome"]["path"], "P3-RANK")
        self.assertEqual(a5["sensitivity"]["P4-ROUTE − MSAD-Vote"]["status"], "OK")
        # 低於模型選擇
        w2 = World({"MSAD-Vote": 0.10})
        r2 = w2.run(msad=w2.msad())
        self.assertIn(d.BELOW_MS, r2["p4_a5"]["flags"])
        self.assertEqual(r2["P4"]["decision"], "P4_EFFECTIVE")

    def test_a5_missing_msad(self):
        result = World().run()
        self.assertEqual(result["p4_a5"]["flags"], [d.MS_UNAVAILABLE, d.OE_UNAVAILABLE])
        self.assertEqual(result["p4_a5"]["comparisons"]["MSAD-Vote − B0"]["status"], "UNAVAILABLE")
        self.assertIn("不能做任何相對模型選擇的主張", result["P4"]["claim"])

    def test_headroom_reference_line(self):
        w = World()
        def blk(x):
            return {"all": {"delta": x}}
        headroom = {"schema": d.SCHEMAS["HEADROOM"], "oracle": {"oracle": blk(0.16)},
                    "reproduce_review": {"by_database": blk(0.036), "len_tree_depth2": blk(0.025)},
                    "knn_oof": {"T|k15": blk(0.045)},
                    "sensitivity_without_OPPORTUNITY": {k: {"delta": v} for k, v in (
                        ("oracle", 0.058), ("by_database", 0.021), ("len_tree_depth2", 0.005), ("knn_T_k15", 0.025))}}
        result = w.run(headroom=headroom)
        ref = result["p4_reference_line"]
        self.assertEqual(ref["status"], "OK")
        self.assertAlmostEqual(ref["oracle_fraction"], ref["route_minus_B0"] / 0.16)
        self.assertIn("oracle_fraction_without_OPPORTUNITY", ref)
        self.assertIn("為 oracle 的", d.render_markdown(result))

    def test_gates_by_family(self):
        w = World()
        gates = {sid: np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.03, 0.02]) for sid in w.ids}
        result = w.run(gates={"P4-ROUTE": gates})
        g = result["gates_by_family"]["P4-ROUTE"]
        self.assertEqual(g["status"], "OK")
        self.assertEqual(g["by_family"]["OPPORTUNITY"]["n_series"], 6)
        self.assertAlmostEqual(g["by_family"]["OPPORTUNITY"]["mean"]["B0"], 0.5)

    def test_novelty8_disclosure_rendered(self):
        text = d.render_markdown(World().run())
        self.assertIn("novelty8", text)


class CliTests(unittest.TestCase):
    def test_cli_round_trip(self):
        w = World({"MSAD-Vote": 0.05})
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            files = {"phase1": w.phase1(), "p2": w.p2(), "p3": w.p3(), "p4": w.p4(), "pt": w.pt(),
                     "incart": World.incart(**ALL_INCART)}
            for name, value in files.items():
                (tmp / f"{name}.json").write_text(json.dumps(value))
            with (tmp / "manifest.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "dataset", "family"])
                for sid in w.ids:
                    writer.writerow([sid, "X", w.family[sid]])
            with (tmp / "msad.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "method", "VUS-PR"])
                for m in d.A5_METHODS:
                    for sid, v in w.per_id[m].items():
                        writer.writerow([sid, m, repr(v["VUS-PR"])])
            np.savez(tmp / "gates.npz", **{sid: np.array([0.6, 0.3, 0.1]) for sid in w.ids})
            argv = [f"--{k}={tmp / (k + '.json')}" for k in files]
            argv += [f"--manifest={tmp / 'manifest.csv'}", f"--msad={tmp / 'msad.csv'}",
                     f"--headroom={tmp / 'none.json'}", f"--gates=P2={tmp / 'gates.npz'}",
                     f"--json-out={tmp / 'out.json'}", f"--md-out={tmp / 'out.md'}"]
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                code = d.main(argv)
            self.assertEqual(code, 0)
            out = json.loads((tmp / "out.json").read_text())
            self.assertEqual(out["edb_selection"]["outcome"]["path"], "P3-RANK")
            self.assertEqual(out["p4_a5"]["comparisons"]["MSAD-Vote − B0"]["status"], "OK")
            self.assertEqual(out["gates_by_family"]["P2"]["status"], "OK")
            self.assertFalse([i for i in out["issues"] if i["level"] == "ERROR"])
            self.assertIn("EDB 受測系統", (tmp / "out.md").read_text())
            # 缺 P4 → 停止，exit 2
            argv2 = [a for a in argv if not a.startswith("--p4=")]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(d.main(argv2), 2)


if __name__ == "__main__":
    unittest.main()
