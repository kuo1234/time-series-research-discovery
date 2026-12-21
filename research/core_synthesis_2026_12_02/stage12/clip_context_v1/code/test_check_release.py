"""Tests for check_release.py (post-freeze). CPU only, no U data, no private files.

    CUDA_VISIBLE_DEVICES='' $PY -B test_check_release.py -v
    CTX_REAL=0 ...   skips the real-table section ($WORK/public/synth copied into a temp dir, then mutated there)
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_bundle as cb      # noqa: E402  (frozen)
import check_release as cr     # noqa: E402

M4, D2, A3, BINS = cb.METHODS, cb.DIRS, cb.ALPHAS, cb.BINS
SIZES = {"dev": (3, 1), "confirm": (5, 2)}          # D, M keys: disjoint, different sizes
EXP = ",".join(f"{s}={d}:{m}" for s, (d, m) in SIZES.items())
REQ_A = ["README.md", "protocol.json", "freeze.json", "environment.txt", "commands.txt", "checks.json", "tests.csv",
         "errors.csv", "receipts.csv", "time.csv"]


def dkeys(s):
    return [f"D-{s}-{i:03d}" for i in range(SIZES[s][0])]


def mkeys(s):
    return [f"M-{s}-{i:03d}" for i in range(SIZES[s][1])]


def risk_row(**kw):
    r = dict(kw)
    ev, cov = r.pop("ev"), r.pop("cov")
    r.update(events=ev, alerts=cov + 1, TP=cov, FP=1, FN=ev - cov, covered=cov, exact=0)
    for b in BINS:
        n, c = (ev, cov) if b in ("one", "all") else (0, 0)
        r.update({f"{b}_N": n, f"{b}_C": c, f"{b}_E": 0, f"{b}_ex_new": 0, f"{b}_ex_lost": 0, f"{b}_cov_new": 0,
                  f"{b}_cov_lost": 0})
    return r


def build(root, stages=("dev", "confirm")):
    pub = Path(root) / "public"
    syn = pub / "synth"
    syn.mkdir(parents=True)
    (pub / "code").mkdir()
    for f in REQ_A:
        (pub / f).write_text("stub\n")
    (pub / "decision.json").write_text("{}\n")
    T = {k: [] for k in ("roster", "manifest", "series", "risk", "events", "references", "matched_k", "swap_peaks",
                         "pairs", "neighbors", "stages", "metrics", "paired", "drop_one", "mechanism")}
    for s in stages:
        for k in dkeys(s):
            T["roster"].append(dict(key=k, split=s, module="D", stage=s))
            T["manifest"].append(dict(key=k, split=s, module="D"))
            T["references"].append(dict(stage=s, key=k, T=480))
            T["stages"].append(dict(key=k, kind="window", stage=s))
            T["neighbors"].append(dict(stage=s, module="D", mkey="", key=k, j=0))
            for m in M4:
                for d in D2:
                    T["series"] += [dict(key=k, method=m, direction=d, mode="m", alpha="", metric=f"x{i}", value=0.5,
                                         stage=s) for i in range(33)]
                    for a in A3:
                        T["risk"].append(risk_row(level="file", scope=s, key=k, method=m, direction=d, alpha=a,
                                                  stage=s, ev=2, cov=1))
                        T["events"] += [dict(key=k, event_id=e, method=m, direction=d, alpha=a, covered=int(e == 0),
                                             exact=0, stage=s) for e in range(2)]
            for m in M4[1:]:
                for d in D2:
                    for side in ("method", "ref"):
                        T["matched_k"].append(dict(stage=s, key=k, method=m, ref_method="N0", direction=d, alpha="0.1",
                                                   side=side, K=1))
            for sf in ("N0", "ctx_flank"):
                for pf in ("N0", "ctx_flank"):
                    T["swap_peaks"].append(dict(stage=s, key=k, direction="Bi", alpha="0.1", segments_from=sf,
                                                peaks_from=pf, exact=0))
        for k in mkeys(s):
            T["manifest"].append(dict(key=k, split=s, module="M"))
            T["neighbors"].append(dict(stage=s, module="M", mkey=k, key="", j=0))
            for q in range(4):
                T["pairs"] += [dict(stage=s, mkey=k, query_idx=q, method=m, layer=l, delta=0.1)
                               for m, l in [("N0", "P")] + [(m, l) for m in M4[1:] for l in ("new", "mixed")]]
        nd = SIZES[s][0]
        for g in ("ALL", "fam0"):
            T["metrics"].append(dict(stage=s, scope=s, group=g, method="ctx_flank", direction="Bi", mode="max", alpha="",
                                     metric="VUS-PR", weight="equal_group", value=0.5, n_total=nd if g == "ALL" else 1))
        for met in ("VUS-PR", "author_F1max"):
            base = dict(stage=s, scope=s, direction="Bi", method="ctx_flank", ref_method="N0", metric=met, mode="max",
                        alpha="", kind="file", weight="equal_group")
            T["paired"].append(dict(base, n_total=nd, delta_pp=1.0))
            T["drop_one"].append(dict(base, removed="fam0", delta_after_removal_pp=1.0))
        for q in ("scale_C", "scale_G", "scale_S"):
            T["mechanism"].append(dict(stage=s, direction="ALL", scope="scale", family="ALL", width="ALL", quantity=q,
                                       value=0.03, n_queries=SIZES[s][1] * 4))
        T["mechanism"].append(dict(stage=s, direction="extra", scope="ALL", family="ALL", width="ALL", quantity="std_C-G",
                                   value=1.0, n_queries=""))
    risk = pd.DataFrame(T["risk"])
    num = [c for c in risk.columns if c not in ("level", "scope", "key", "method", "direction", "alpha", "stage")]
    al = risk.groupby(["stage", "method", "direction", "alpha"])[num].sum().reset_index()
    al["level"], al["scope"], al["key"] = "ALL", al["stage"], ""
    T["risk"] = pd.concat([risk, al], ignore_index=True)
    names = dict(series="series.csv.gz", events="events.csv.gz", neighbors="neighbors.csv.gz", stages="stages.csv.gz")
    for k, rows in T.items():
        pd.DataFrame(rows).to_csv(syn / names.get(k, k + ".csv"), index=False)
    return pub


def load(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False, low_memory=False)


def save(df, p):
    df.to_csv(p, index=False)


def edit(pub, name, fn):
    p = pub / "synth" / name
    save(fn(load(p)), p)


def run(fn, argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(argv)
    return rc, buf.getvalue()


def release(pub, *extra, expect=EXP):
    return run(cr.main, [str(pub), "--expect", expect, *extra])


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ctx_rel_")
        self.pub = build(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fails(self, *needles, **kw):
        rc, out = release(self.pub, **kw)
        self.assertEqual(rc, 1, out)
        for n in needles:
            self.assertIn(n, out)
        return out

    # ------------------------------------------------------------------ reproduction and positives
    def test_two_stage_ok_and_frozen_checker_fails_only_on_counts(self):
        rc, out = release(self.pub)
        self.assertEqual(rc, 0, out)
        self.assertIn("CHECK_RELEASE OK", out)
        rc, out = run(cb.main, [str(self.pub)])
        fails = sorted(l for l in out.splitlines() if l.startswith("FAIL"))
        self.assertEqual(rc, 1)
        # 8 keys x 24 = 192 file risk rows; frozen expects 8 x 24 x 2 = 384 (and 128 settings for 64)
        self.assertEqual(fails, ["FAIL synth: file risk row count 192", "FAIL synth: settings per key"])
        self.assertIs(cb.check_series, cr.FROZEN_SERIES)        # patch restored after the run
        self.assertIs(cb.check_risk, cr.FROZEN_RISK)

    def test_dev_only_passes_both(self):
        shutil.rmtree(self.tmp)
        self.tmp = tempfile.mkdtemp(prefix="ctx_rel_")
        pub = build(self.tmp, ("dev",))
        self.assertEqual(release(pub)[0], 0)
        self.assertEqual(run(cb.main, [str(pub)])[0], 0)
        rc, out = release(pub, "--stages", "dev,confirm")
        self.assertEqual(rc, 1)
        self.assertIn("roster stages ['dev'] != required ['dev', 'confirm']", out)

    def test_confirm_required_once_decision_has_confirm_blocks(self):
        ro = pd.DataFrame(dict(stage=["dev"], key=["D-dev-000"]))
        (self.pub / "decision.json").write_text('{"D": {"status": "PASS"}}')
        self.assertEqual(cr.required_stages(self.pub, ro, []), ["dev", "confirm"])
        (self.pub / "decision.json").write_text("{}")
        self.assertEqual(cr.required_stages(self.pub, ro, []), ["dev"])

    def test_default_expect_is_real_split_sizes(self):
        self.assertEqual(cr.EXPECT, {"dev": {"D": 288, "M": 64}, "confirm": {"D": 1152, "M": 256}})
        self.fails("roster: D keys in dev 3 != expected 288", "manifest: M keys in confirm 2 != expected 256",
                   expect="")

    # ------------------------------------------------------------------ deleted keys
    def test_deleted_confirm_key_in_risk(self):
        edit(self.pub, "risk.csv", lambda t: t[t.key != "D-confirm-004"])
        self.fails("synth: risk (stage, key) differ from roster: missing 1 [('confirm', 'D-confirm-004')]",
                   "file risk rows in stage confirm 96 != 5 keys x 24")

    def test_deleted_key_in_series(self):
        edit(self.pub, "series.csv.gz", lambda t: t[t.key != "D-dev-001"])
        self.fails("series (stage, key) differ from roster", "settings in stage dev 16 != 3 keys x 8")

    def test_deleted_single_risk_row(self):
        edit(self.pub, "risk.csv", lambda t: t.drop(index=t[(t.key == "D-confirm-001") & (t.alpha == "0.001")].index[:1]))
        self.fails("every (stage, key) needs all 24 risk rows", "file risk rows in stage confirm 119")

    def test_key_deleted_everywhere_hits_explicit_count(self):
        k = "D-confirm-002"
        for p in (self.pub / "synth").iterdir():
            t = load(p)
            if "key" in t:
                save(t[t.key != k], p)
        out = self.fails("roster: D keys in confirm 4 != expected 5", "references.csv: rows in confirm 4 != 5 x 1")
        self.assertNotIn("differ from roster", out)       # consistent deletion: only the explicit counts catch it

    def test_deleted_m_key(self):
        edit(self.pub, "pairs.csv", lambda t: t[t.mkey != "M-confirm-001"])
        self.fails("pairs.csv: (stage, mkey) differ from manifest M", "pairs.csv: rows in confirm 28 != 2 x 28")

    def test_deleted_event_row(self):
        edit(self.pub, "events.csv.gz", lambda t: t.drop(index=t.index[5]))
        self.fails("events: per (stage, key, method, direction, alpha) count/covered/exact != risk file row")

    # ------------------------------------------------------------------ swapped stage keys
    def test_swapped_stage_in_risk_only(self):
        edit(self.pub, "risk.csv", lambda t: t.assign(stage=t.stage.where(t.key != "D-dev-000", "confirm")))
        self.fails("risk (stage, key) differ from roster: missing 1 [('dev', 'D-dev-000')], extra 1 "
                   "[('confirm', 'D-dev-000')]")

    def test_swapped_stage_in_series_only_passes_frozen_counts_logic(self):
        edit(self.pub, "series.csv.gz", lambda t: t.assign(stage=t.stage.where(t.key != "D-dev-000", "confirm")))
        out = self.fails("series (stage, key) differ from roster", "settings in stage dev 16 != 3 keys x 8")
        rc, fz = run(cb.main, [str(self.pub)])
        self.assertNotIn("series keys differ", fz)       # the frozen key-set check cannot see a stage swap

    def test_swapped_stage_consistently_everywhere(self):
        def sw(t):
            for c in ("stage", "split"):
                if c in t:
                    t[c] = t[c].where(t.key != "D-dev-000", "confirm") if "key" in t else t[c]
            return t
        for p in (self.pub / "synth").iterdir():
            save(sw(load(p)), p)
        self.fails("roster: D keys in dev 2 != expected 3", "roster: key name stage != stage column")

    def test_key_in_both_stages(self):
        edit(self.pub, "roster.csv", lambda t: pd.concat([t, t[t.key == "D-dev-000"].assign(stage="confirm",
                                                                                              split="confirm")]))
        self.fails("roster: a key appears twice")

    # ------------------------------------------------------------------ duplicates
    def test_duplicate_rows(self):
        cases = {"risk.csv": "duplicate file risk rows", "series.csv.gz": "duplicate official rows",
                 "references.csv": "references.csv: duplicate rows", "matched_k.csv": "matched_k.csv: duplicate rows",
                 "swap_peaks.csv": "swap_peaks.csv: duplicate rows", "pairs.csv": "pairs.csv: duplicate rows",
                 "events.csv.gz": "events: duplicate rows", "metrics.csv": "metrics.csv: duplicate rows",
                 "paired.csv": "paired.csv: duplicate rows", "drop_one.csv": "drop_one.csv: duplicate rows",
                 "mechanism.csv": "mechanism.csv: duplicate rows", "roster.csv": "roster: duplicate (stage, key)",
                 "manifest.csv": "manifest: duplicate key"}
        for name, msg in cases.items():
            with self.subTest(name=name):
                p = self.pub / "synth" / name
                orig = p.read_bytes()
                t = load(p)
                if "level" in t:
                    t_ = t[t["level"] == "file"]
                else:
                    t_ = t
                last = t_[t_["stage"] == "confirm"].tail(1) if "stage" in t_ else t_.tail(1)
                save(pd.concat([t, last]), p)
                self.fails(msg)
                p.write_bytes(orig)
        self.assertEqual(release(self.pub)[0], 0)

    # ------------------------------------------------------------------ stage-level tables
    def test_stage_missing_from_table(self):
        edit(self.pub, "mechanism.csv", lambda t: t[t.stage == "dev"])
        self.fails("mechanism.csv: stages ['dev'] != ['dev', 'confirm']")

    def test_wrong_denominators(self):
        edit(self.pub, "paired.csv", lambda t: t.assign(n_total=t.n_total.where(t.stage != "confirm", "3")))
        edit(self.pub, "mechanism.csv", lambda t: t.assign(n_queries=t.n_queries.where(t.stage != "dev", "8")))
        self.fails("paired.csv: n_total in confirm [3] != 5", "mechanism.csv: scale n_queries in dev [8] != 1 x 4")

    def test_risk_all_row_not_sum(self):
        edit(self.pub, "risk.csv", lambda t: t.assign(FP=t.FP.where(~((t.level == "ALL") & (t.stage == "confirm")), "0")))
        self.fails("risk: ALL row != sum of file rows within stage")

    def test_event_outside_roster(self):
        edit(self.pub, "events.csv.gz", lambda t: pd.concat([t, t.tail(1).assign(key="D-confirm-999")]))
        self.fails("events: (stage, key) outside roster (1")

    def test_malformed_table_fails_not_crashes(self):
        edit(self.pub, "matched_k.csv", lambda t: t.drop(columns=["side"]))
        self.fails("synth tables: KeyError")


@unittest.skipUnless(os.environ.get("CTX_REAL", "1") == "1" and os.environ.get("WORK")
                     and (Path(os.environ.get("WORK", "/nonexistent")) / "public" / "synth" / "roster.csv").is_file(),
                     "real public/synth not available")
class RealTables(unittest.TestCase):
    """$WORK/public/synth (dev + confirm) copied to a temp dir; mutations only touch the copy."""

    @classmethod
    def setUpClass(cls):
        src = Path(os.environ["WORK"]) / "public"
        stages = set(load(src / "synth" / "roster.csv")["stage"])
        if stages != {"dev", "confirm"}:
            raise unittest.SkipTest(f"public/synth stages {sorted(stages)}")
        cls.tmp = tempfile.mkdtemp(prefix="ctx_rel_real_")
        cls.pub = Path(cls.tmp) / "public"
        (cls.pub / "code").mkdir(parents=True)
        shutil.copytree(src / "synth", cls.pub / "synth")
        for f in REQ_A:
            (cls.pub / f).write_text("stub\n")
        (cls.pub / "decision.json").write_text("{}\n")     # decision recomputation is check_bundle's, not tested here
        cls.orig = {p.name: p.read_bytes() for p in (cls.pub / "synth").iterdir()}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def tearDown(self):
        for n, b in self.orig.items():
            (self.pub / "synth" / n).write_bytes(b)

    def test_real_ok_frozen_fails_on_counts_only(self):
        rc, out = run(cr.main, [str(self.pub)])
        self.assertEqual(rc, 0, out)
        self.assertIn("'dev': {'D': 288", out)
        self.assertIn("'confirm': {'D': 1152", out)
        rc, out = run(cb.main, [str(self.pub)])
        self.assertEqual(sorted(l for l in out.splitlines() if l.startswith("FAIL")),
                         ["FAIL synth: file risk row count 34560", "FAIL synth: settings per key"])

    def test_real_deleted_swapped_duplicated(self):
        ro = load(self.pub / "synth" / "roster.csv")
        kc = ro[ro.stage == "confirm"].key.iloc[-1]
        kd = ro[ro.stage == "dev"].key.iloc[0]
        cases = [("risk.csv", lambda t: t[t.key != kc], f"missing 1 [('confirm', '{kc}')]"),
                 ("series.csv.gz", lambda t: t.assign(stage=t.stage.where(t.key != kd, "confirm")),
                  "settings in stage dev 2296 != 288 keys x 8"),
                 ("references.csv", lambda t: pd.concat([t, t.tail(1)]), "references.csv: duplicate rows"),
                 ("matched_k.csv", lambda t: t[t.key != kd], "matched_k.csv: rows in dev 3444 != 288 x 12")]
        for name, fn, msg in cases:
            with self.subTest(name=name):
                edit(self.pub, name, fn)
                rc, out = run(cr.main, [str(self.pub)])
                self.assertEqual(rc, 1)
                self.assertIn(msg, out)
                (self.pub / "synth" / name).write_bytes(self.orig[name])


if __name__ == "__main__":
    unittest.main()
