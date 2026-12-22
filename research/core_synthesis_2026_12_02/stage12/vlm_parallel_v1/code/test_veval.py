"""Fixture tests for the vlm_parallel_v1 evaluation (agent VE). No real U labels are read; the U dry run builds a
fake previous-round tree with the REAL roster structure (freeze.json frozen_list = 71, keys from roster.csv).

    set -a; . "$VWORK/env.sh"; set +a; CUDA_VISIBLE_DEVICES='' $PY -B test_veval.py [-v]
    VE_DRYRUN=0 skips the 350-key U dry runs; VE_PROCS sets the worker count; results are appended to
    $VWORK/logs/tests_VE.csv (or VE_TESTS_CSV). Temporary trees live under $VWORK/private and are removed.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd

import veval as ev
import vaggregate as ag
import nf

UKEYS = [f"u{i:04d}" for i in range(1, 351)]


# ----------------------------------------------------------------------------- fixture predictions
def bump(H, e):
    s = float(np.std(H))
    out = H.copy()
    w = ev.ramp()
    for j, v in e.items():
        out[60 * j:60 * j + 60] = H[60 * j:60 * j + 60] + 0.5 * s * w * v
    return out


def fixture_stage(stage, keys, xdir, tasks, fail=()):
    """Real CPU proposal/parse/apply, simulated A and simulated VM attempts, no truth access.
    `fail`: question ids whose single attempt is a received-but-invalid reply (technical failure)."""
    import vp_common as C, propose, apply, parse
    p=ev.stage_dirs(stage)
    n=p["n0"]; n.mkdir(exist_ok=True,parents=True)
    files={}; hist=[]; inputs={}
    for i,k in enumerate(keys):
        x=np.load(xdir/(k+".npy"))
        inputs[k]=ev.array_sha(x)
        a=np.random.default_rng(i).random(len(x))*.1
        a[35::180]+=3; a[39::180]+=2
        if i%29==0: a[:]=0
        path=n/(k+".npz")
        C.atomic_npz(path,C.curves(nf,a))
        files[f"n0/{stage}/{k}.npz"]=ev.sha_file(path)
        hist.append(dict(key=k,T=len(x),windows=1,input_ok=1,receipt_ok=1,H_F=1,H_Bi=1,
                         **{f"S_{d}_{al}":1 for d in ev.DIRS for al in ev.ALPHAS}))
    if stage=="U":
        ev.write_csv(pd.DataFrame(hist), n/"n0_history.csv")
        files["n0/U/n0_history.csv"]=ev.sha_file(n/"n0_history.csv")
    ev.dump_json(dict(files=files,stage=stage,plan="b88c0550",counts=dict(inputs=inputs),history=dict(all_identical=True)),n/"SEAL.json")
    r,q,far,rows=propose.build(stage,keys,n,lambda k:("x/"+k+".npy",xdir/(k+".npy")),None,stage!="U",tasks)
    propose.write_queue(stage,p["queue"],r,q,far,rows,dict(keys=len(keys),n0_seal_sha256=ev.sha_file(n/"SEAL.json")),tasks)
    attempts={}
    def add(task,qid,variant,ids=None):
        i=len(attempts.setdefault(task,[]))
        if task.endswith("R"):
            obj=[dict(b1="match",b2="match",extra="no"),dict(b1="mismatch",b2="mismatch",extra="yes"),
                 dict(b1="unsure",b2="match",extra="no")][i%3]
        else:
            obj=dict(choice="b1",recovery="yes") if i%2==0 and ids else dict(choice="none",recovery="no")
        bad=qid in fail
        attempts[task].append(dict(task=task,question_id=qid,variant=variant,cache_key=qid+variant,attempt=1,
                  status="invalid" if bad else "abstain_valid" if "unsure" in obj.values() else "ok",
                  parsed=None if bad else obj,http_status=200,
                  latency_s=.125,request=dict(id_map=ids or {},image_sha256="f"*64)))
    for rec in r+q+far: add(rec["task"],rec["question_id"],rec["variant"],rec.get("id_map"))
    if stage=="dev":
        for task in ("FR","FP"):
            for k in (p["inp"]/f"keys_{task}.txt").read_text().split():
                with np.load(p["inp"]/task/(k+".npz")) as z:
                    add(task,k,"main",ev.id_map_sha(k,0,z["cands"].tolist()) if task=="FP" else None)
            for i in range(9): add("smoke"+task[-1],f"S-{task[-1]}-{i:02d}","smoke")
    for task,rows in attempts.items(): ev.atomic_write(p["answers"]/(task+".jsonl"),propose.jsonl(rows))
    parse.write_index(stage,ev.work())
    apply.run_stage(stage,keys,n,p["queue"],p["answers"]/"answers_index.csv",p["pred"],stage!="U",tasks)


class Measure(unittest.TestCase):
    def test_counts_and_transitions(self):
        y = np.zeros(100, np.int8)
        y[10] = 1
        y[30:40] = 1
        y[60:90] = 1
        seg = np.array([[8, 12], [35, 36], [38, 45], [70, 72], [95, 97]])
        pk = np.array([10, 35, 44, 71, 96])
        row, e = ev.measure(y, seg, pk)
        self.assertEqual((row["TP"], row["FP"], row["FN"], row["covered"], row["exact"]), (4, 1, 0, 3, 3))
        self.assertEqual((row["one_E"], row["two60_C"], row["long_E"], row["repeated"]), (1, 2, 0, 1))
        r0, e0 = ev.measure(y, seg[:1], pk[:1])
        _, ex, reason, summ = ev.transitions(e0, e)
        self.assertEqual(summ["all_ex_lost"], 2)
        self.assertEqual(list(reason), ["", "no_alarm", "no_alarm"])

    def test_mark_exact(self):
        truth = [(5, 6), (10, 20)]
        self.assertEqual(ev.mark_exact(truth, [5, 21]).tolist(), [True, False])
        self.assertEqual(ev.mark_exact(truth, [19]).tolist(), [False, True])


class Tiles(unittest.TestCase):
    def test_tile_effects_recover_e(self):
        rng = np.random.default_rng(1)
        H = rng.random(250)
        e = {0: 1, 2: -1}
        Hm = bump(H, e)
        got, iss = ev.tile_effects(Hm, H)
        self.assertEqual((got, iss), (e, []))
        self.assertEqual(ev.tile_effects(H.copy(), H), ({}, []))
        bad = Hm.copy()
        bad[245] += 1.0                                  # last partial tile must never change
        self.assertTrue(any("partial_tile" in i for i in ev.tile_effects(bad, H)[1]))
        bad = Hm.copy()
        bad[5] += 0.01
        self.assertTrue(any("ramp_mismatch" in i for i in ev.tile_effects(bad, H)[1]))
        w = ev.ramp()
        self.assertEqual((w[0], w[7], w[30], w[52], w[59]), (1 / 8, 1.0, 1.0, 1.0, 1 / 8))


class PCandidates(unittest.TestCase):
    def test_rule(self):
        a = np.zeros(300)
        a[[100, 103, 104, 150, 260]] = [9, 5, 5.5, 4, 8]  # 260 is > 96 from p=100
        a[[120, 121]] = 3                                # plateau keeps earliest
        self.assertEqual(ev.local_maxima(a, 90, 280), [100, 104, 120, 150, 260])
        self.assertEqual(ev.p_candidates(a, 90, 280, 100), [104, 120, 150])
        b = np.zeros(20)
        b[[5, 6]] = [3, 2]
        b[7] = 2.5
        self.assertEqual(ev.p_candidates(b, 0, 20, 5), [7])

    def test_matching_and_ceilings(self):
        truth = [(10, 11), (20, 23), (30, 31), (200, 300)]
        seg = np.array([[5, 35], [40, 50], [150, 350]])
        anchors = np.array([10, 45, 210])
        cands = [[21, 30], [], [250]]
        sent = [True, False, False]
        sel = np.array([True, True, True, False])
        c = ev.p_ceilings(truth, seg, anchors, cands, sent, sel)
        self.assertEqual(c, dict(original=1, any_position=2, all_candidates=2, after_budget=2))
        c = ev.p_ceilings(truth, seg, anchors, cands, [False, False, False], sel)
        self.assertEqual(c["after_budget"], 1)
        self.assertEqual(ev.max_matching([[0, 1], [0], [1]], 3), 2)

    def test_matching_needs_augmenting_path(self):
        # left 0 reaches events 0 and 1, left 1 only event 0: greedy 0->0 gives 1, the maximum needs re-routing
        self.assertEqual(ev.max_matching([[0, 1], [0]], 2), 2)
        self.assertEqual(ev.max_matching([[0, 1, 2], [0], [1]], 3), 3)
        self.assertEqual(ev.max_matching([[0], [0], [0]], 3), 1)
        self.assertEqual(ev.max_matching([[], []], 2), 0)
        # one event spanning two segments counts once; each segment adds at most one
        truth = [(100, 130), (140, 141)]
        seg = np.array([[90, 112], [120, 150]])
        c = ev.p_ceilings(truth, seg, np.array([95, 145]), [[105], [125, 140]], [True, True], np.array([True, True]))
        self.assertEqual(c, dict(original=0, any_position=2, all_candidates=2, after_budget=2))
        c = ev.p_ceilings(truth, seg, np.array([95, 145]), [[105], [125]], [True, True], np.array([True, True]))
        self.assertEqual(c["after_budget"], 1)

    def test_id_map(self):
        m = ev.id_map_sha("FP-dev-00000000", 0, [126, 80])
        self.assertEqual(sorted(m.values()), [80, 126])
        self.assertEqual(sorted(m), ["b1", "b2"])


# ----------------------------------------------------------------------------- synthetic fixture tree
class Synthetic(unittest.TestCase):
    def test_generated_contract(self):
        import gen_synth, unittest.mock as mock
        with tempfile.TemporaryDirectory(dir=ev.work()/"private") as root, mock.patch.dict(os.environ,VWORK=root):
            gen_synth.write_split(gen_synth.build_split("dev"),root)
            p=ev.stage_dirs("dev")
            with self.assertRaises(FileNotFoundError): ev._fixed_cmd("dev")
            # Every dev control question fails technically: they must stay outside the gated denominators.
            controls={q for f in ("answers_FR.csv","answers_FP.csv") for q,k in
                      ev.read_csv(p["synth"]/f)[["qid","kind"]].itertuples(index=False) if k!="main"}
            fixture_stage("dev",ev.t_keys("dev"),p["inp"]/"T",("P","R"),fail=controls)
            ev._seal_cmd("dev"); ev._ksel_cmd("dev"); ev._tech_cmd("dev"); ev._fixed_cmd("dev")
            o=p["out"]; read=lambda f: ev.read_csv(o/f)
            t=read("tech.csv").set_index(["task","denominator"])
            for task,n,c in (("R",64,8),("P",32,12)):
                self.assertEqual(t.loc[(task,"fixed"),"n_main"],n)
                self.assertEqual(t.loc[(task,"fixed"),"tech_fail"],0)
                self.assertEqual(str(t.loc[(task,"fixed"),"ok"]),"True")
                self.assertEqual(t.loc[(task,"fixed_control"),"n_main"],c)
                self.assertEqual(t.loc[(task,"fixed_control"),"tech_fail"],c)
                self.assertEqual(str(t.loc[(task,"fixed_control"),"ok"]),"")
                self.assertEqual(t.loc[(task,"smoke_pollution_budget"),"n_main"],c+9)
                self.assertEqual(len(read(f"fixed_{task}_pairs.csv")),n//2)
            self.assertTrue(ag.tech_status(read("tech.csv"),"R")[0] and ag.tech_status(read("tech.csv"),"P")[0])
            fq=read("fixed_P_questions.csv")
            self.assertEqual(set(fq[fq.kind!="main"].category),{"failure"})
            self.assertEqual(set(read("fixed_R_questions.csv").query("pollution==1").e),{0})
            self.assertEqual(set(read("fixed_R_pairs.csv").q_equal),{1})
            fr=read("fixed_R_questions.csv")
            self.assertEqual(set(fr[fr.kind=="pollution"].version),{"mixed"})
            # Keep the full DEV contract test CPU-bounded. Only this fixture uses a short artificial evaluator window.
            with mock.patch("tsb_score_vlm.window_for", lambda x: 5):
                ev._synth_cmd("dev",int(os.environ.get("VE_PROCS","8")))
            agg=ag.synth("dev"); ag.export()
            self.assertEqual(len(read("errors.csv")),0)
            self.assertEqual(len(read("risk_file.csv.gz")),128*36)
            self.assertEqual(set(read("ceiling_file.csv.gz").chain_ok),{1})
            self.assertEqual(len(read("layer_file.csv.gz")),64)
            self.assertEqual(agg["bootstrap"]["units"],16)
            off=read("official.csv.gz"); ff=off[(off.subset=="far") & (off.far_active.astype(str)=="1")]
            for m in ev.FAR_METHODS:
                self.assertEqual(set(ff[ff.method==m].key),{r["key"] for r in ev.queue_records("dev","R_far")})
            pp=read("pub_paired.csv")
            self.assertEqual(set(pp.draws),{10000})
            self.assertFalse(pp.n_common.astype(str).str.contains(r"\.").any())
            farq={r["key"] for r in ev.queue_records("dev","R_far")}
            nf_=pp[(pp.scope=="T_far")]
            self.assertEqual(set(zip(nf_.method,nf_.ref_method)),{("R_near","R_far")})
            self.assertEqual(set(nf_.n_total.astype(int)),{len(farq)})
            self.assertEqual(set(read("pub_drop_one.csv").scope),{"T","T_far"})
            self.assertEqual(set(agg["background"]["missing"]),{"audit_swap"})
            self.assertFalse(agg["background"]["supports_background_claim"])
            self.assertIn(agg["P"]["single_candidate"]["only_single"],(True,False))
            rk=read("rank_effects_file.csv.gz")
            self.assertTrue((rk.flips_on_inside+rk.flips_on_outside>=0).all() and set(rk.method)==set(ev.METHODS[1:]))
            with (p["answers"]/"answers_index.csv").open("a") as f: f.write("\n")
            with self.assertRaises(ValueError): ev._fixed_cmd("dev")


class Regression(unittest.TestCase):
    def test_persistent_and_abstain(self):
        truth = pd.DataFrame([dict(qid=v, family=0, base=0, kind="main", gap=1, version=v, correct_pos=138,
                                expected_choice_pos=exp, expected_recovery=rec, pair_id="pair")
                              for v,exp,rec in [("persistent","none","no"),("recovery",138,"yes")]])
        ans = pd.DataFrame([dict(question_id=v,variant="main",status="ok",choice="b1",recovery="yes",chosen_pos=138)
                            for v in truth.qid])
        q,p = ev.fixed_p("dev",ans,truth)
        self.assertEqual(q.category.tolist(), ["extra_in_persistent", "correct_add"])
        self.assertEqual(p.pair_success.tolist(), [0])
        self.assertEqual(ev.answer_class(dict(status="abstain_valid",choice="none",recovery="unsure"),"P")["abstain"],1)

    def test_no_distribution(self):
        for f in ("start_scoring_vlm.sh", "tsb_worker_vlm.py", "claim_vlm.py"):
            self.assertNotRegex((HERE/f).read_text(),r"ssh |rsync |--push|sleep |time.sleep")

    def test_zero_tech_and_exact_limit(self):
        t = Gates().tech(0.02)
        self.assertTrue(ag.tech_status(t,"R")[0])
        t["rate"] = t.rate.astype(object)
        t.loc[0,["n_main","rate"]] = [0,""]
        self.assertEqual(ag.tech_status(t,"R")[2],["fixed"])

    def test_author_repeated_and_weights(self):
        y=np.array([1,0,1,0,1]); r,_=ev.measure(y, [[0,5]], [0])
        self.assertEqual((r["TP"],r["tp11"],r["TP_minus_tp11"]),(3,1,2))
        c=np.array([[[1,0,0],[0,0,1],[0,0,1]],[[0,0,1],[1,2,0],[0,0,1]]])
        W=np.array([[1,1],[2,1]])
        np.testing.assert_allclose(ag.author_value(W,c,np.eye(2),np.ones(2),"max"),[.75,2.5/3])
        np.testing.assert_allclose(ag.file_mean_stat([.1,.6],[1,3])(W),[17.5,16])

    def test_n0_official_parity(self):
        import importlib.util, tsb_score_vlm as new
        spec=importlib.util.spec_from_file_location("tsb_score_orig",Path(os.environ["TSB_SPEC"])/"tsb_score.py")
        orig=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(orig)
        y=np.zeros(400,int); y[[50,51,200,330]]=1
        h=np.random.default_rng(1).random(len(y)); h[50]+=2
        masks={a:(h>1-a).astype(int) for a in orig.SPEC["fixed_alphas"]}
        args=("N0", y, 9, h, masks)
        self.assertEqual(orig.score_series(*args),new.score_series(*args))
        self.assertEqual(new.SPEC,dict(orig.SPEC,fixed_models=orig.SPEC["fixed_models"]+list(ev.METHODS[1:]+ev.FAR_METHODS)))


class Gates(unittest.TestCase):
    def tech(self, rate_r=0.0):
        return pd.DataFrame([dict(task=t, denominator=d, n_main=100, tech_fail=int(100 * rate_r) if t == "R" else 0,
                                  rate=rate_r if t == "R" else 0.0) for t in ("R", "P") for d in ("fixed", "full_sequence")])

    def test_r_gate(self):
        def row(d, c=True):
            return dict(delta_pp=d, delta_count=d, complete=c, left_value=1, right_value=1)
        P = {("R", "N0", "VUS-PR", "rank"): row(0.5), ("R", "N0", "FP", "fixed"): row(-1), ("R", "N0", "outside", "fixed"): row(0),
             ("R", "N0", "FN", "fixed"): row(0), ("R", "R_vit", "VUS-PR", "rank"): row(0.1), ("R", "R_perm", "VUS-PR", "rank"): row(0.2)}
        for b in ev.BINS:
            P[("R", "N0", f"{b}_C", "fixed")] = row(0)
            P[("R", "N0", f"{b}_E", "fixed")] = row(1)
        fx = {("R", "direction_score_extra"): dict(delta=0.75), ("R", "direction_score_missing"): dict(delta=0.6),
              ("R", "mean_d_extra"): dict(delta=0.4), ("R", "mean_d_missing"): dict(delta=0.1)}
        risk = {f"{b}_N": 5 for b in ev.BINS}
        self.assertEqual(ag.r_gate(P, fx, risk, self.tech(), [])["status"], "PASS")
        self.assertEqual(ag.r_gate(P, {**fx, ("R", "direction_score_missing"): dict(delta=0.5)}, risk, self.tech(), [])["status"], "STOP_R")
        self.assertEqual(ag.r_gate({**P, ("R", "N0", "FP", "fixed"): row(0)}, fx, risk, self.tech(), [])["status"], "STOP_R")
        self.assertEqual(ag.r_gate(P, fx, dict(risk, long_N=0), self.tech(), [])["status"], "INSUFFICIENT")
        self.assertEqual(ag.r_gate(P, fx, risk, self.tech(0.03), [])["status"], "INCOMPLETE")
        self.assertEqual(ag.r_gate(P, fx, risk, self.tech(), ["x"])["status"], "INCOMPLETE")

    def test_p_gate(self):
        fx = {("P", "recovery_correct_add_rate"): dict(delta=0.5), ("P", "persistent_wrong_add_rate"): dict(delta=0.25)}
        pairs = pd.DataFrame(dict(pair_success=[1, 0]))
        ceil = pd.Series(dict(after_budget=10, N=20))
        pk = pd.DataFrame({"short_E": [5, 8, 6, 6], "new_distinct_short": [0, 3, 2, 1], "wasted": [0, 1, 1, 2]},
                          index=["P_all", "P", "P_same", "P_count"])
        self.assertEqual(ag.p_gate(fx, pairs, ceil, pk, self.tech(), [])["status"], "PASS")
        self.assertEqual(ag.p_gate(fx, pairs, pd.Series(dict(after_budget=5, N=20)), pk, self.tech(), [])["status"], "STOP_P")
        pk2 = pk.copy()
        pk2.loc["P", "wasted"] = 2
        self.assertEqual(ag.p_gate(fx, pairs, ceil, pk2, self.tech(), [])["status"], "STOP_P")
        self.assertEqual(ag.p_gate(fx, pairs * 0, ceil, pk, self.tech(), [])["status"], "STOP_P")

    def test_tech_separate_per_task_and_denominator(self):
        P, fx, risk = self._r_inputs()
        pfx, pairs, ceil, pk = self._p_inputs()
        for den in ("fixed", "full_sequence"):
            t = self.tech()
            sel = (t.task == "R") & (t.denominator == den)
            t.loc[sel, ["tech_fail", "rate"]] = [3, 0.03]            # 3 % on one R denominator only
            g = ag.r_gate(P, fx, risk, t, [])
            self.assertEqual(g["status"], "INCOMPLETE")
            self.assertEqual(g["preconditions"]["technical_failure"][den]["fail"], 3)
            self.assertEqual(ag.p_gate(pfx, pairs, ceil, pk, t, [])["status"], "PASS")   # P has its own gate
        t = self.tech()
        t.loc[t.task == "R", ["tech_fail", "rate"]] = [2, 0.02]       # exactly 2 % passes (<= 2 %)
        self.assertEqual(ag.r_gate(P, fx, risk, t, [])["status"], "PASS")
        t = self.tech()
        extra = pd.DataFrame([dict(task="R", denominator="fixed_control", n_main=8, tech_fail=8, rate=1.0)])
        self.assertEqual(ag.r_gate(P, fx, risk, pd.concat([t, extra]), [])["status"], "PASS")

    def _r_inputs(self):
        def row(d, c=True):
            return dict(delta_pp=d, delta_count=d, complete=c, left_value=1, right_value=1)
        P = {("R", "N0", "VUS-PR", "rank"): row(0.5), ("R", "N0", "FP", "fixed"): row(-1), ("R", "N0", "outside", "fixed"): row(0),
             ("R", "N0", "FN", "fixed"): row(0), ("R", "R_vit", "VUS-PR", "rank"): row(0.1), ("R", "R_perm", "VUS-PR", "rank"): row(0.2)}
        for b in ev.BINS:
            P[("R", "N0", f"{b}_C", "fixed")] = row(0)
            P[("R", "N0", f"{b}_E", "fixed")] = row(1)
        fx = {("R", "direction_score_extra"): dict(delta=0.75), ("R", "direction_score_missing"): dict(delta=0.6),
              ("R", "mean_d_extra"): dict(delta=0.4), ("R", "mean_d_missing"): dict(delta=0.1)}
        return P, fx, {f"{b}_N": 5 for b in ev.BINS}

    def _p_inputs(self):
        fx = {("P", "recovery_correct_add_rate"): dict(delta=0.5), ("P", "persistent_wrong_add_rate"): dict(delta=0.25)}
        pk = pd.DataFrame({"short_E": [5, 8, 6, 6], "new_distinct_short": [0, 3, 2, 1], "wasted": [0, 1, 1, 2]},
                          index=["P_all", "P", "P_same", "P_count"])
        return fx, pd.DataFrame(dict(pair_success=[1, 0])), pd.Series(dict(after_budget=10, N=20)), pk

    def test_v_summary(self):
        base = dict(deleted=0, deleted_FP=0, deleted_true=0, FP=3, FP_N0=3, outside=5, outside_N0=5, FN=1, FN_N0=1,
                    lost_last_cover=0, lost_exact=0)
        v = pd.DataFrame([dict(base, set=s) for s in ("protected", "unprotected", "ctrl")])
        self.assertEqual(ag.v_summary(v)["status"], "NO_ACTION")
        v.loc[v["set"] == "protected", ["deleted", "deleted_FP", "FP", "outside"]] = [1, 1, 2, 4]
        v.loc[v["set"] == "ctrl", ["deleted", "deleted_true"]] = [1, 1]
        self.assertEqual(ag.v_summary(v)["status"], "SAFE")
        v.loc[v["set"] == "protected", "lost_exact"] = 1
        self.assertEqual(ag.v_summary(v)["status"], "NOT_SAFE")


class RankEffects(unittest.TestCase):
    def test_flips_and_old_q(self):
        rng = np.random.default_rng(3)
        T = 600
        a = rng.random(T) * 0.2
        a[130] += 5
        a[[400, 401]] += 4
        H0 = {d: nf.smooth(a, d) for d in ev.DIRS}

        def rec(H):
            r = dict(a=a, H={}, seg={}, peak={}, thr={})
            for d in ev.DIRS:
                r["H"][d] = H[d]
                for al in ev.ALPHAS:
                    q = nf.q(H[d], float(al))
                    s = np.array(nf.runs(H[d] > q), dtype=np.int64).reshape(-1, 2)
                    r["thr"][d, al], r["seg"][d, al], r["peak"][d, al] = q, s, ev.peaks_for(s, a)
            return r
        e = {2: -1, 6: 1}
        pred = dict(N0=rec(H0), R=rec({d: bump(H0[d], e) for d in ev.DIRS}))
        pred["N0"]["tiles_sendable"] = np.array([2, 5, 6])
        y = np.zeros(T, np.int8)
        y[130] = 1
        y[400:403] = 1
        ksel = ev.k_selection(pred, ("N0", "R"))
        rk = pd.DataFrame(ev.series_eval("k", y, pred, ksel, {}, methods=("N0", "R"))[3])
        self.assertEqual(len(rk), 6)
        inside = np.zeros(T, bool)
        inside[120:180] = inside[360:420] = True
        queued = inside.copy()
        queued[300:360] = True
        for r in rk.to_dict("records"):
            d, al = r["direction"], r["alpha"]
            new = ev.mask_from(pred["R"]["seg"][d, al], T).astype(bool)
            old = ev.mask_from(pred["N0"]["seg"][d, al], T).astype(bool)
            oq = pred["R"]["H"][d] > pred["N0"]["thr"][d, al]
            self.assertEqual((r["tiles_up"], r["tiles_down"], r["points_in_changed_tiles"]), (1, 1, 120))
            self.assertEqual((r["flips_on_inside"], r["flips_on_outside"]), ((new & ~old & inside).sum(), (new & ~old & ~inside).sum()))
            self.assertEqual((r["flips_off_inside"], r["flips_off_outside"]), ((~new & old & inside).sum(), (~new & old & ~inside).sum()))
            self.assertEqual((r["flips_on_unqueued"], r["queued_points"]), ((new & ~old & ~queued).sum(), 180))
            self.assertEqual((r["oldq_on_in"], r["oldq_off_out"]), ((oq & ~old & inside).sum(), (~oq & old & ~inside).sum()))
            self.assertEqual(r["thr_drift"], pred["R"]["thr"][d, al] - pred["N0"]["thr"][d, al])


class Release(unittest.TestCase):
    """confirm gates -> release receipt -> U task set; both STOPs, R only, P only, both."""

    def run_case(self, r_pass, p_pass, u_dec=None):
        import unittest.mock as mock, veval_u as eu, vcheck_bundle as vc
        G = Gates()
        P, fx, risk = G._r_inputs()
        pfx, pairs, ceil, pk = G._p_inputs()
        if not r_pass:
            fx = {**fx, ("R", "mean_d_missing"): dict(delta=0.0)}
        if not p_pass:
            ceil = pd.Series(dict(after_budget=5, N=20))
        gr, gp = ag.r_gate(P, fx, risk, G.tech(), []), ag.p_gate(pfx, pairs, ceil, pk, G.tech(), [])
        with tempfile.TemporaryDirectory(dir=ev.work() / "private") as tmp, mock.patch.dict(os.environ, VWORK=tmp):
            W = Path(tmp)
            for s in ("dev", "confirm"):
                ev.dump_json(dict(stage=s, exploratory=s == "dev", seal_sha256="a" * 64, R=gr, P=gp,
                                  V=dict(status="NOT_SAFE"), background=dict(supports_background_claim=False)),
                             W / "private" / "eval" / s / "agg.json")
            ev.dump_json(dict(stage="confirm"), W / "private" / "pred" / "confirm" / "SEAL.json")
            ev.dump_json(dict(freeze_utc="2026-12-22T00:00:00Z"), W / "public" / "freeze.json")
            (W / "private" / "freeze.sha256").write_text(ev.sha_file(W / "public" / "freeze.json") + "  freeze.json\n")
            with mock.patch.object(ev, "side_unchanged", lambda s: dict(seal_sha256="a" * 64)), \
                    mock.patch("subprocess.run") as run:
                rec = ag.release()
                self.assertEqual(run.call_count, 1)                       # vfreeze.py verify before the receipt
                with self.assertRaises(ValueError):
                    ag.release()                                          # one receipt only
            self.assertEqual((rec["R_released"], rec["P_released"], rec["V_released"]), (r_pass, p_pass, r_pass))
            want = tuple(t for t in ("P", "R") if {"P": p_pass, "R": r_pass}[t])
            if not want:
                with self.assertRaises(ValueError):
                    eu.released()
                with self.assertRaises(ValueError):
                    ev.stage_tasks("U")
                with self.assertRaises(ValueError):
                    eu.bundles()
            else:
                self.assertEqual(ev.stage_tasks("U"), want)
                self.assertEqual(ev.stage_tasks("U", ",".join(want)), want)
                for other in {"R", "P", "R,P"} - {",".join(sorted(want, reverse=True)), ",".join(want)}:
                    with self.assertRaises(ValueError):
                        ev.stage_tasks("U", other)
                dec = ag.decide()
                self.assertTrue(dec["missing"])                           # U not scored yet: not packable
                with self.assertRaises(ValueError):
                    vc.release_tasks(dec)
                ev.dump_json(dict(decision=u_dec), W / "private" / "eval" / "U" / "agg.json")
            dec = ag.decide()
            self.assertEqual(vc.release_tasks(dec), set(want))
            return dec

    def test_both_stop(self):
        dec = self.run_case(False, False)
        self.assertEqual(dec["decision"], dict(R="STOP_R", P="STOP_P", V="NOT_RUN"))
        self.assertIsNone(dec["U"])
        self.assertTrue(any("any U or V result" in x for x in dec["claims"]["R"]["may_not_claim"]))
        self.assertEqual(dec["claims"]["V"]["may_claim"], [])

    def test_r_only(self):
        u = dict(R=dict(status="HOLD_R", passed_items=["VUS_PR"], stable_double_win=False, protection_ok=False,
                        above_controls=False), V=dict(status="NO_ACTION"), P=dict(status="NOT_RUN"))
        dec = self.run_case(True, False, u)
        self.assertEqual(dec["decision"], dict(R="HOLD_R", P="STOP_P", V="NO_ACTION"))
        c = dec["claims"]["R"]
        self.assertEqual(c["may_claim"], ["only the listed passed items: VUS_PR"])
        self.assertTrue(any("reads the background" in x for x in c["may_not_claim"]))

    def test_p_only(self):
        sc = lambda st: dict(P_count=dict(stable=st))
        u = dict(R=dict(status="NOT_RUN"), V=dict(status="NOT_RUN"),
                 P=dict(status="HOLD_P", scopes=dict(U350=sc(True), U279=sc(False)),
                        single_candidate=dict(U350=dict(only_single=True), U279=dict(only_single=False))))
        dec = self.run_case(False, True, u)
        self.assertEqual(dec["decision"], dict(R="STOP_R", P="HOLD_P", V="NOT_RUN"))
        notc = " ".join(dec["claims"]["P"]["may_not_claim"])
        self.assertIn("selection ability beyond pure ViT in U350", notc)
        self.assertIn("beyond simply adding marks", notc)

    def test_both_released(self):
        u = dict(R=dict(status="KEEP_R", passed_items=["VUS_PR", "author_F1max", "protection", "above_R_vit_and_R_perm"],
                        stable_double_win=True, protection_ok=True, above_controls=True),
                 V=dict(status="SAFE"), P=dict(status="KEEP_P", scopes=dict(U350=dict(P_count=dict(stable=True)),
                                                                            U279=dict(P_count=dict(stable=True)))))
        dec = self.run_case(True, True, u)
        self.assertEqual(dec["decision"], dict(R="KEEP_R", P="KEEP_P", V="SAFE"))
        self.assertEqual(len(dec["claims"]["R"]["may_claim"]), 1)
        self.assertTrue(any("reads the background" in x for x in dec["claims"]["R"]["may_not_claim"]))


# ----------------------------------------------------------------------------- previous roster structure
class FrozenRoster(unittest.TestCase):
    def make(self):
        import veval_u as eu
        keys = eu.KEYS
        ds = (["YAHOO"] * 40 + ["NAB"] * 30 + ["SMAP"] * 20 + ["MSL"] * 10 + [f"D{i}" for i in range(19) for _ in range(13)]
              + ["D0"] * 3)
        ds[43] = ds[46] = "MSL"
        ds[40] = ds[41] = "NAB"
        pub = pd.DataFrame(dict(order=range(1, 351), key=keys, dataset=ds, overlap=0, overlap_verified=0, T=500,
                                dropped=0, w=125, status="OK"))
        take = {"YAHOO": 30, "NAB": 18, "SMAP": 16, "MSL": 7}
        for d, n in take.items():
            idx = [i for i in range(350) if ds[i] == d and keys[i] not in ("u0044", "u0047")]
            idx = ([43, 46] + idx)[:n] if d == "MSL" else idx[:n]
            pub.loc[idx, "overlap"] = 1
            pub.loc[[i for i in idx if keys[i] not in ("u0044", "u0047")], "overlap_verified"] = 1
        fr = dict(frozen_list=71, frozen_by_dataset=dict(take), constant_run_only=["u0044", "u0047"],
                  verified_whole_or_subsegment=69, classes={"identical": 30, "partial": 2, "u_subsegment_of_p11": 39})
        return eu, fr, pub

    def test_ok_and_mismatch(self):
        eu, fr, pub = self.make()
        self.assertEqual(len(eu.check_frozen(fr, pub)), 71)
        for f in (dict(fr, frozen_list=70), dict(fr, frozen_list=True), dict(fr, frozen_list="71"),
                  dict(fr, constant_run_only=["u0044"]), dict(fr, verified_whole_or_subsegment=71)):
            with self.assertRaises(ValueError):
                eu.check_frozen(f, pub)
        p3 = pub.copy()
        p3.loc[p3.key == "u0044", "overlap_verified"] = 1
        with self.assertRaises(ValueError):
            eu.check_frozen(fr, p3)


# ----------------------------------------------------------------------------- fake U dry run
def build_fake_u(root,tasks):
    """Fake previous-round tree (REAL structure: roster.csv keys, overlap.csv, freeze.json counts with
    frozen_list = 71) + sealed VP-format U predictions, P queue and release receipt. Fake labels only."""
    from tsb_score_vlm import window_for
    rng = np.random.default_rng(11)
    prev, work = root / "prev", root / "work"
    for p in (prev / "private" / "inputs", prev / "private" / "truth", prev / "public" / "tsb_u_detector_v1",
              work / "private" / "pred" / "U", work / "private" / "n0" / "U", work / "private" / "queue" / "U",
              work / "private" / "eval", work / "public"):
        p.mkdir(parents=True, exist_ok=True)
    keys = UKEYS
    others = [f"D{i:02d}" for i in range(1, 20)]
    sizes = [14] * 17 + [9, 19]
    ds = ["YAHOO"] * 30 + ["SMAP"] * 16 + ["NAB"] * 28 + ["MSL"] * 10 + sum([[o] * s for o, s in zip(others, sizes)], [])
    ds = [str(v) for v in rng.permutation(ds)]
    for k in ("u0044", "u0047"):
        i = keys.index(k)
        if ds[i] != "MSL":
            j = next(j for j, v in enumerate(ds) if v == "MSL" and keys[j] not in ("u0044", "u0047"))
            ds[i], ds[j] = ds[j], ds[i]
    frozen = [k for k, d in zip(keys, ds) if d in ("YAHOO", "SMAP")]
    frozen += [k for k, d in zip(keys, ds) if d == "NAB"][:18]
    msl = [k for k, d in zip(keys, ds) if d == "MSL"]
    frozen += ["u0044", "u0047"] + [k for k in msl if k not in ("u0044", "u0047")][:5]
    rows, inputs, qp_all = [], [], []
    for i, (k, d) in enumerate(zip(keys, ds)):
        T = 660 + 7 * (i % 5)
        x = np.sin(np.arange(T) * (2*np.pi/6)) + 0.1 * rng.standard_normal(T)
        y = np.zeros(T, np.int8)
        if i % 5 == 1:
            for s, w in ((40 + i % 50, 1), (150, 1 + i % 9), (220, 70 if i % 3 == 0 else 3)):
                y[s:s + w] = 1
                x[s:s + w] += .01
        np.save(prev / "private" / "inputs" / f"{k}.npy", x)
        np.save(prev / "private" / "truth" / f"{k}.npy", y)
        inputs.append(dict(key=k, T=T, windows=1, input_sha256=ev.array_sha(x)))
        rows.append(dict(order=i + 1, key=k, dataset=d, overlap=int(k in frozen),
                         overlap_verified=int(k in frozen and k not in ("u0044", "u0047")), T=T, dropped=0,
                         w=window_for(x), status="OK"))
    pd.DataFrame(rows).to_csv(prev / "public" / "tsb_u_detector_v1" / "roster.csv", index=False)
    pd.DataFrame(inputs).to_csv(prev / "private" / "inputs.csv", index=False)
    pd.DataFrame(dict(key=sorted(frozen), dataset=[ds[keys.index(k)] for k in sorted(frozen)])).to_csv(
        prev / "public" / "tsb_u_detector_v1" / "overlap.csv", index=False)
    ev.dump_json(dict(overlap=dict(frozen_list=71, constant_run_only=["u0044", "u0047"], verified_whole_or_subsegment=69,
                                   classes={"identical": 30, "partial": 2, "u_subsegment_of_p11": 39}, note="fixture",
                                   frozen_by_dataset={"MSL": 7, "NAB": 18, "SMAP": 16, "YAHOO": 30})),
                 prev / "private" / "freeze.json")
    fixture_stage("U",keys,prev/"private"/"inputs",tasks)
    E=work/"private"/"eval"
    ev.dump_json(dict(stage="confirm",**{t:dict(status="PASS" if t in tasks else "STOP_"+t) for t in ("P","R")},
                      V=dict(status="NO_ACTION")),E/"confirm"/"agg.json")
    ev.dump_json(dict(stage="confirm"),work/"private"/"pred"/"confirm"/"SEAL.json")
    ev.dump_json(dict(stage="pre_confirm"),work/"public"/"freeze.json")
    (work/"private"/"freeze.sha256").write_text(ev.sha_file(work/"public"/"freeze.json")+"  freeze.json\n")
    ev.dump_json(dict(R_released="R" in tasks,P_released="P" in tasks,V_released="R" in tasks,
                      freeze_sha256=ev.sha_file(work/"public"/"freeze.json"),confirm_agg_sha256=ev.sha_file(E/"confirm"/"agg.json"),
                      seal_confirm_sha256=ev.sha_file(work/"private"/"pred"/"confirm"/"SEAL.json")),E/"release.json")
    return work,prev


@unittest.skipIf(os.environ.get("VE_DRYRUN", "1") == "0", "dry run disabled")
class DryRunU(unittest.TestCase):
    def test_R(self): self.run_scope(("R",))
    def test_P(self): self.run_scope(("P",))
    def test_both(self): self.run_scope(("P","R"))

    def run_scope(self,tasks):
        import unittest.mock as mock, veval_u as eu
        with tempfile.TemporaryDirectory(dir=ev.work()/"private") as tmp:
            root=Path(tmp)
            with mock.patch.dict(os.environ,VWORK=str(root/"work"),U_PREV=str(root/"prev"),UFINAL=str(root/"history")):
                work,prev=build_fake_u(root,tasks)
                p=eu.paths(); E=p["E"]
                ev._seal_cmd("U"); ev._ksel_cmd("U"); ev._tech_cmd("U")
                self.assertEqual(set(ev.read_csv(E/"tech.csv").task),set(tasks))
                with self.assertRaises(ValueError): ev.stage_tasks("U","R" if tasks!=("R",) else "P")
                got,issues,_=eu.seal_counts(); self.assertFalse(issues)
                n=12 if "R" in tasks else 2
                self.assertEqual(got,dict(methods_by_file=175*n,curves=350*n,thresholds=1050*n))
                eu.bundles()
                with self.assertRaises(ValueError): eu.bundles()
                (work/"code").mkdir()
                for f in ("tsb_worker_vlm.py","veval.py","veval_u.py","apply.py","vp_common.py","claim_vlm.py","merge_vlm.py","tsb_score_vlm.py","tsb_protocol_vlm.json"):
                    (work/"code"/f).write_bytes((HERE/f).read_bytes())
                env=dict(os.environ,PROCS_ORIG=os.environ.get("VE_PROCS","8"),PY=sys.executable)
                subprocess.run(["bash",str(HERE/"start_scoring_vlm.sh"),"--tasks",",".join(reversed(tasks))],env=env,check=True)
                eu.events(6)
                # Isolate history: derive a synthetic reference from the fixture N0 cells only.
                def fake_history(risk,metrics,dest):
                    h=[]
                    for r in risk[(risk.level=="ALL") & (risk.method=="N0") & (risk.scope!="U281")].to_dict("records"):
                        row=dict(scope=r["scope"],direction=r["direction"],alpha=r["alpha"],dataset="ALL",method="N0",seed=0)
                        row.update({q:r[c] for q,c in eu.HIST_COUNTS.items()})
                        t=metrics[(metrics.scope==r["scope"]) & (metrics.group=="ALL") & (metrics.direction==r["direction"]) & (metrics.method=="N0")]
                        for q,(mode,al,met) in eu.HIST_MAP.items():
                            row[q]=t[(t.metric==met) & (t["mode"]==mode) & (t.alpha==(r["alpha"] if al=="A" else al))].value.iloc[0]
                        h.append(row)
                    ev.write_csv(pd.DataFrame(h),root/"history"/"review"/"evidence"/"methods.csv")
                    return replay(risk,metrics,dest)
                replay=eu.n0_replay
                with mock.patch.object(eu,"n0_replay",fake_history): eu.aggregate_u()
                dec=json.loads((E/"agg.json").read_bytes())["decision"]
                self.assertEqual(len(list((work/"public"/"u"/"official").glob("*.csv"))),n)
                self.assertEqual(set(ev.read_csv(work/"public"/"u"/"n0_replay.csv")["match"]),{1})
                for task in ("P","R"):
                    self.assertIn(dec[task]["status"],("HOLD_"+task,"KEEP_"+task) if task in tasks else ("NOT_RUN",))
                self.assertEqual((E/"pub_veto.csv.gz").exists(),"R" in tasks)
                self.assertEqual((E/"pub_peaks.csv.gz").exists(),"P" in tasks)
                paired=ev.read_csv(E/"pub_paired.csv")
                self.assertEqual(set(paired.scope),{"U350","U279","U281"})
                self.assertEqual(set(paired[paired.scope=="U281"].draws),{0})
                ro=ev.read_csv(E/"pub_roster.csv")
                self.assertEqual([ro[c].sum() for c in ("U350","U279","U281")],[350,279,281])
                if "R" in tasks:
                    self.assertEqual(set(dec["V"]["scopes"]),{"U350","U279","U281"})
                    self.assertTrue(eu.timing())
                ag.decide(); ag.export()
                (p["pred"]/"SEAL.json").unlink()
                with self.assertRaises((ValueError,FileNotFoundError)): eu.events(1)


class Result(unittest.TextTestResult):
    rows = []
    t0 = {}

    def startTest(self, test):
        Result.t0[test.id()] = time.time()
        super().startTest(test)

    def _add(self, test, status):
        Result.rows.append(dict(test=test.id(), status=status, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                file="test_veval.py", seconds=round(time.time() - Result.t0.get(test.id(), time.time()), 3)))

    def addSuccess(self, test):
        super().addSuccess(test)
        self._add(test, "PASS")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._add(test, "FAIL")

    def addError(self, test, err):
        super().addError(test, err)
        self._add(test, "ERROR")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._add(test, "SKIP")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    prog = unittest.main(exit=False, testRunner=unittest.TextTestRunner(resultclass=Result, verbosity=2))
    # Append-only history (failures and later repairs stay visible); the header of an existing log is kept.
    log = Path(os.environ.get("VE_TESTS_CSV") or HERE.parent / "logs" / "tests_VE.csv")
    if log.exists() and log.stat().st_size:
        cols = log.read_text().splitlines()[0].split(",")
        pd.DataFrame(Result.rows).reindex(columns=cols).to_csv(log, mode="a", header=False, index=False)
    else:
        pd.DataFrame(Result.rows).to_csv(log, index=False)
    sys.exit(0 if prog.result.wasSuccessful() else 1)
