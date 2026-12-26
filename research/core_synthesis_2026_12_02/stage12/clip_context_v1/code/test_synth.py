#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for make_synth.py (clip_context_v1, SYNTH.md section 0-2).

    CUDA_VISIBLE_DEVICES='' $PY -B test_synth.py [--work "$WORK"]

* dev is generated twice into throwaway temp dirs (byte determinism) and fully checked (verbose tables).
* confirm is generated twice ONLY into throwaway temp dirs; structure/determinism are checked silently
  (PASS/FAIL per check, no values, counts or messages printed) and the dirs are deleted.
* with --work (or $WORK) holding a generated dev split, the real dev split must equal the temp regeneration.
Exit status 0 iff every check passed.
"""
import argparse
import csv
import collections
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_synth as ms  # noqa: E402

GEN = os.path.join(HERE, "make_synth.py")
RESULTS = []


def record(name, ok, quiet=False, detail=""):
    RESULTS.append((name, ok))
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, "" if (quiet or not detail) else "  " + detail), flush=True)


def check(name, fn, quiet=False):
    try:
        out = fn()
        record(name, True, quiet, out if isinstance(out, str) and not quiet else "")
        return out
    except Exception as e:  # noqa: BLE001
        record(name, False, quiet, "" if quiet else "%s: %s" % (type(e).__name__, e))
        return None


def run_gen(split, out, auth=False, extra=()):
    cmd = [sys.executable, "-B", GEN, "--split", split, "--out", out] + list(extra)
    if auth:
        cmd.append("--i-am-authorized-to-generate-confirm")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True)


def tree_bytes(root):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root)
            with open(p, "rb") as fh:
                b = fh.read()
            if f == "generator.json":
                j = json.loads(b)
                for k in ("first_read_utc", "written_utc"):
                    j.pop(k)
                b = json.dumps(j, sort_keys=True).encode()
            out[rel] = hashlib.sha256(b).hexdigest()
    return out


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def assert_(c, msg="assertion"):
    if not c:
        raise AssertionError(msg)


# ----------------------------------------------------------------------------- split checks
class Split:
    def __init__(self, out, split):
        self.split = split
        self.pub = os.path.join(out, "inputs", "synth", split)
        self.prv = os.path.join(out, "private", "synth", split)
        self.man = read_csv(os.path.join(self.prv, "manifest.csv"))
        self.ans = read_csv(os.path.join(self.prv, "answers_M.csv"))
        self.ev = read_csv(os.path.join(self.prv, "events_D.csv"))
        self.inj = read_csv(os.path.join(self.prv, "injections_D.csv"))
        self.d0p = read_csv(os.path.join(self.prv, "d0_pulses.csv"))
        with open(os.path.join(self.prv, "generator.json"), encoding="utf-8") as fh:
            self.gen = json.load(fh)
        self.cfg = ms.SPLITS[split]
        self.D = [r for r in self.man if r["module"] == "D"]
        self.M = [r for r in self.man if r["module"] == "M"]

    def x(self, key):
        return np.load(os.path.join(self.pub, "D", key + ".npy"), allow_pickle=False)

    def lab(self, key):
        return np.load(os.path.join(self.prv, "truth_D", key + ".npy"), allow_pickle=False)

    def bases(self):
        g = collections.defaultdict(dict)
        for r in self.D:
            g[(int(r["family_index"]), int(r["base_index"]))][r["variant"]] = r
        return g


def t_counts(S):
    nf, nb = len(S.cfg["families"]), S.cfg["bases_per_family"]
    assert_(len(S.D) == nf * nb * 9, "D count")
    assert_(len(S.M) == nf * nb * 2, "M count")
    assert_(set(r["family_name"] for r in S.man) == set(S.cfg["families"]), "families")
    assert_(S.gen["root"] == S.cfg["root"], "root")
    assert_(S.gen["generator_sha256"] == hashlib.sha256(open(GEN, "rb").read()).hexdigest(), "generator sha")
    for k in ("components", "modules", "first_read_utc", "parameters", "component_use"):
        assert_(k in S.gen, "generator.json missing " + k)
    return "D=%d M=%d" % (len(S.D), len(S.M))


def t_variants(S):
    """Every variant: T, labels == (x_variant != x_D0), event counts/widths/coordinates, amplitudes."""
    ev = collections.defaultdict(list)
    for e in S.ev:
        ev[e["key"]].append(e)
    inj = collections.defaultdict(list)
    for q in S.inj:
        inj[q["key"]].append(q)
    for (f, b), vs in S.bases().items():
        assert_(set(vs) == set(ms.VARIANTS), "variants")
        r0 = vs["D0"]
        w, Lw, gap, tail = int(r0["width"]), int(r0["long_width"]), int(r0["gap"]), int(r0["tail"])
        h = (b + b // 8 + f) % 8
        assert_(w == ms.SHORT_W[h] and Lw == ms.LONG_W[b % 3] and tail == ms.TAILS[b % 3], "schedule")
        assert_(gap == (1 if (h + f) % 2 == 0 else 4), "gap")
        pol, H = int(r0["polarity"]), float(r0["pulse_height"])
        assert_(pol == (1 if b % 2 == 0 else -1), "polarity parity")
        assert_(r0["pulse_rule"] == ("X" if (b // 2) % 2 == 0 else "Y"), "rule parity")
        T = 5760 + tail
        x0 = S.x(r0["key"])
        assert_(x0.dtype == np.float64 and x0.shape == (T,), "D0 shape")
        assert_(not S.lab(r0["key"]).any(), "D0 labels must be zero")
        assert_(len(ev[r0["key"]]) == 0, "D0 events")
        unit = pol * H
        expect = {
            "D1": sorted([1, w]), "D2": sorted([1, w]), "D3": [1, 1], "D4": sorted([1, 1, 1, w, w, w]),
            "D5": sorted([w, 1, 1]), "D6": sorted([Lw, 1, w]), "D7": sorted([1, 1, w, w]), "D8": [1]}
        for v in ms.VARIANTS[1:]:
            r = vs[v]
            xv, lab = S.x(r["key"]), S.lab(r["key"])
            n = 720 if v == "D8" else T
            assert_(xv.shape == (n,) and lab.shape == (n,) and lab.dtype == np.int8, "shape " + v)
            assert_(int(r["T"]) == n and int(r["n_windows"]) == 1 + (n - 240) // 60, "T/windows " + v)
            diff = xv - x0[:n]
            assert_(np.array_equal(diff != 0, lab == 1), "labels == changed support " + v)
            E = sorted(ev[r["key"]], key=lambda e: int(e["start"]))
            assert_(len(E) == ms.EXPECTED_EVENTS[v] == int(r["n_events"]), "event count " + v)
            rr = ms.runs(lab)
            assert_([(int(e["start"]), int(e["end"])) for e in E] == rr, "events == maximal runs " + v)
            assert_(sorted(e1 - s1 for s1, e1 in rr) == expect[v], "event widths " + v)
            for e in E:
                ln = int(e["end"]) - int(e["start"])
                assert_(e["width_bin"] == ("one" if ln == 1 else "two60" if ln <= 60 else "long"), "bin")
                assert_(0 <= int(e["start"]) < int(e["end"]) <= n, "inside length")
                assert_(e["injection_ids"] != "", "injection ids")
            st = {(int(e["start"]), int(e["end"])) for e in E}

            def has(s, ln):
                return (s, s + ln) in st
            if v == "D5":
                assert_(has(2160, w) and has(2160 + w + gap, 1) and has(3840, 1), "D5 coords")
                assert_(np.allclose(diff[3840], 2 * unit, atol=1e-12), "D5 double amp")
                assert_(np.allclose(diff[2160 + w + gap], 0.35 * unit, atol=1e-12), "D5 weak amp")
                assert_(np.allclose(diff[2160:2160 + w], ms.pulse_values(w, unit), atol=1e-12), "D5 strong")
            if v == "D6":
                c = 4080 - w // 2
                assert_(has(1680, Lw) and has(1680 + Lw + 4, 1) and has(c, w), "D6 coords")
                off = diff[1680:1680 + Lw]
                assert_(np.allclose(off, 0.12, atol=1e-12), "D6 offset amplitude")
            if v == "D7":
                assert_(has(0, 1) and has(T - 1, 1) and has(2400 - w // 2, w) and has(3848 - w // 2, w), "D7")
                assert_(np.allclose(diff[[0, T - 1]], unit, atol=1e-12), "D7 edge amp")
            if v == "D8":
                assert_(has(360, 1) and np.allclose(diff[360], unit, atol=1e-12), "D8")
            if v in ("D1", "D4"):
                assert_(all(np.sign(diff[s:e1]).tolist() == [pol] * (e1 - s) for s, e1 in rr), "added sign " + v)
            if v == "D2":
                assert_(all(np.sign(diff[s:e1]).tolist() == [-pol] * (e1 - s) for s, e1 in rr), "removed sign")
            if v == "D3":
                (a0, _), (a1, _) = rr
                assert_(a1 - a0 == 24 and np.allclose(diff[a0], -unit) and np.allclose(diff[a1], unit), "D3")
        # zone placements
        tiles = None
        for v, zones, flag in (("D1", (2,), 0), ("D2", (3,), 1), ("D4", (1, 3, 5), 0)):
            for e in ev[vs[v]["key"]]:
                z = int(e["start"]) // 960 + 1
                assert_(z in zones, "zone of %s" % v)
        e3 = sorted(int(e["start"]) for e in ev[vs["D3"]["key"]])
        assert_(e3[0] // 960 + 1 == 4, "D3 zone 4")
        del tiles
    return "%d bases x 9 variants" % len(S.bases())


def t_d0_pulses(S):
    by = collections.defaultdict(list)
    for q in S.d0p:
        by[q["key"]].append(q)
    for r in S.D:
        if r["variant"] != "D0":
            continue
        P = by[r["key"]]
        w = int(r["width"])
        assert_(len(P) == 12, "12 normal pulses")
        zw = collections.defaultdict(list)
        for q in P:
            assert_(int(q["end"]) - int(q["start"]) == int(q["width"]), "width")
            zw[int(q["zone"])].append(int(q["width"]))
            t = int(q["tile"])
            assert_(t * 240 <= int(q["start"]) and int(q["end"]) <= (t + 1) * 240, "pulse inside tile")
            assert_(q["background"] == r["pulse_rule"], "pulse on rule class")
        assert_(all(sorted(v) == sorted([1, w]) for v in zw.values()) and len(zw) == 6, "zone widths")
    return "%d D0 pulse rows" % len(S.d0p)


def t_balance(S, verbose):
    """Width x polarity x rule balance (D0 rows)."""
    nf, nb = len(S.cfg["families"]), S.cfg["bases_per_family"]
    tab = collections.Counter()
    fam_tab = collections.Counter()
    for r in S.D:
        if r["variant"] != "D0":
            continue
        k = (int(r["width"]), int(r["polarity"]), r["pulse_rule"])
        tab[k] += 1
        fam_tab[(int(r["family_index"]),) + k] += 1
    per = nf * nb // 32                     # every (width, polarity, rule) cell equally often
    for w in ms.SHORT_W:
        for pol in (1, -1):
            for rule in ("X", "Y"):
                assert_(tab[(w, pol, rule)] == per, "overall balance")
                if nb == 32:
                    for f in range(nf):
                        assert_(fam_tab[(f, w, pol, rule)] == 1, "per-family balance")
    gaps = collections.Counter(int(r["gap"]) for r in S.D if r["variant"] == "D0")
    longs = collections.Counter(int(r["long_width"]) for r in S.D if r["variant"] == "D0")
    pols = collections.Counter(int(r["polarity"]) for r in S.D if r["variant"] == "D0")
    if verbose:
        print("    width x (polarity,rule) table, D0 rows of split", S.split)
        print("    %5s %6s %6s %6s %6s" % ("w", "+X", "+Y", "-X", "-Y"))
        for w in ms.SHORT_W:
            print("    %5d %6d %6d %6d %6d" % (w, tab[(w, 1, "X")], tab[(w, 1, "Y")], tab[(w, -1, "X")],
                                            tab[(w, -1, "Y")]))
        print("    polarity", dict(pols), "gap", dict(gaps), "long width", dict(longs))
    assert_(pols[1] == pols[-1], "polarity halves")
    return None


def t_M(S):
    A = collections.defaultdict(lambda: {"query": [], "bank": []})
    for a in S.ans:
        A[a["mkey"]][a["row_type"]].append(a)
    for r in S.M:
        mk = r["key"]
        w = int(r["width"])
        with np.load(os.path.join(S.pub, "M", mk + ".npz"), allow_pickle=False) as z:
            assert_(sorted(z.files) == ["bank0", "bank1", "query"], "npz members")
            q, B = z["query"], {"bank0": z["bank0"], "bank1": z["bank1"]}
        assert_(q.shape == (4, 240) and B["bank0"].shape == (16, 240) and B["bank1"].shape == (16, 240), "shapes")
        assert_(q.dtype == np.float64, "dtype")
        names = {"bank0": r["bank0_name"], "bank1": r["bank1_name"]}
        assert_(sorted(names.values()) == ["乙", "甲"], "bank names")
        inv = {v: k for k, v in names.items()}
        s0 = 120 - w // 2
        sup = np.zeros(240, bool)
        sup[s0:s0 + w] = True
        pol, H = int(r["polarity"]), float(r["pulse_height"])
        pul = np.zeros(240)
        pul[s0:s0 + w] = ms.pulse_values(w, pol * H)
        rows = {bk: sorted([a for a in A[mk]["bank"] if a["bank"] == bk], key=lambda a: int(a["position"]))
                for bk in ("bank0", "bank1")}
        for bk in rows:
            R = rows[bk]
            assert_(len(R) == 16, "16 per bank")
            assert_(sum(a["background"] == "X" for a in R) == 8 and sum(int(a["has_pulse"]) for a in R) == 8, "8/8")
            pulse_cls = "X" if names[bk] == "甲" else "Y"
            assert_(all(int(a["has_pulse"]) == (a["background"] == pulse_cls) for a in R), "甲 X-pulse / 乙 Y-pulse")
        jia, yi = B[inv["甲"]], B[inv["乙"]]
        for a0, a1 in zip(rows["bank0"], rows["bank1"]):
            assert_((a0["background"], a0["pair_index"]) == (a1["background"], a1["pair_index"]), "same order")
        Rj = rows[inv["甲"]]
        for p, a in enumerate(Rj):
            d = jia[p] - yi[p]
            assert_(np.all(d[~sup] == 0), "banks differ only on pulse support")
            assert_(np.allclose(d[sup], pul[sup] if a["background"] == "X" else -pul[sup], atol=1e-12), "swap pulse")
        # pair-shared noise: (X_k flat) - (Y_k flat) is the same deterministic background difference for all k
        flatX = {int(a["pair_index"]): yi[p] for p, a in enumerate(Rj) if a["background"] == "X"}
        flatY = {int(a["pair_index"]): jia[p] for p, a in enumerate(Rj) if a["background"] == "Y"}
        dXY = np.stack([flatX[k] - flatY[k] for k in range(8)])
        assert_(np.allclose(dXY, dXY[0], atol=1e-12), "pair-shared noise")
        assert_(np.all(dXY[:, 106:135] == 0), "flat centre plateau")
        noises = np.stack([flatY[k] - flatY[0] for k in range(1, 8)])
        assert_(np.all(np.abs(noises).max(axis=1) > 0), "pairs independent")
        # centre signal multiset equal in both banks
        assert_(ms.row_multiset_sha(jia[:, 112:128]) == ms.row_multiset_sha(yi[:, 112:128]), "centre multiset")
        assert_(r["centre_equal"] == "1", "centre_equal flag")
        # queries
        Q = sorted(A[mk]["query"], key=lambda a: int(a["query_idx"]))
        assert_(len(Q) == 4, "4 queries")
        canon = {(a["background"], int(a["has_pulse"])): q[int(a["query_idx"])] for a in Q}
        assert_(set(canon) == {("X", 1), ("X", 0), ("Y", 1), ("Y", 0)}, "query set")
        for c in "XY":
            d = canon[(c, 1)] - canon[(c, 0)]
            assert_(np.all(d[~sup] == 0) and np.allclose(d[sup], pul[sup], atol=1e-12), "query pulse")
        assert_(np.allclose(canon[("X", 0)] - canon[("Y", 0)], dXY[0], atol=1e-12), "query background")
        allrows = np.concatenate([jia, yi])
        for k, v in canon.items():
            assert_(not np.any(np.all(allrows == v, axis=1)), "query copies a bank row")
            assert_(np.abs(v - flatY[0]).max() > 0, "query noise")
        an_count = collections.Counter()
        for a in Q:
            cls, hp = a["background"], int(a["has_pulse"])
            expected = ms.M_ANSWER[(cls, bool(hp))]
            assert_(a["expected_anomalous_bank_name"] == expected, "answer table")
            assert_(a["expected_anomalous_bank"] == inv[expected], "anomalous bank index")
            assert_(a["expected_normal_bank"] != a["expected_anomalous_bank"], "normal bank")
            assert_(a["direction"] == ("extra" if hp else "missing"), "direction")
            # rule derived from the bank rows: anomalous iff same-background refs disagree with the query
            for bk in ("bank0", "bank1"):
                refs = {int(x["has_pulse"]) for x in rows[bk] if x["background"] == cls}
                assert_(len(refs) == 1, "same-background refs homogeneous")
                assert_((refs.pop() != hp) == (bk == a["expected_anomalous_bank"]), "flip rule")
            an_count[a["expected_anomalous_bank"]] += 1
        assert_(an_count["bank0"] == 2 and an_count["bank1"] == 2, "each bank anomalous twice")
        oor = int(np.sum((q < 0) | (q > 1))), int(np.sum((B["bank0"] < 0) | (B["bank0"] > 1)))
        assert_(oor == (int(r["oor_query"]), int(r["oor_bank0"])), "out-of-range record")
    return "%d M sets" % len(S.M)


def t_public(S):
    pre = S.split
    kd = open(os.path.join(S.pub, "keys_D.txt"), encoding="utf-8").read().split()
    km = open(os.path.join(S.pub, "keys_M.txt"), encoding="utf-8").read().split()
    assert_(kd == sorted(set(kd)) and km == sorted(set(km)), "sorted unique key lists")
    assert_(all(re.fullmatch(r"D-%s-[0-9a-f]{8}" % pre, k) for k in kd), "D key format")
    assert_(all(re.fullmatch(r"M-%s-[0-9a-f]{8}" % pre, k) for k in km), "M key format")
    assert_(set(kd) == {r["key"] for r in S.D} and set(km) == {r["key"] for r in S.M}, "keys == manifest")
    hexes = [k.split("-")[2] for k in kd + km]
    assert_(len(set(hexes)) == len(hexes), "hex unique across D/M")
    files = set()
    for dp, ds, fs in os.walk(S.pub):
        for f in fs:
            files.add(os.path.relpath(os.path.join(dp, f), S.pub))
    want = {"keys_D.txt", "keys_M.txt"} | {"D/%s.npy" % k for k in kd} | {"M/%s.npz" % k for k in km}
    assert_(files == want, "public file set")
    words = [w.lower() for w in S.cfg["families"]] + ["family", "variant", "label", "truth", "event", "width"]
    for k in kd:
        p = os.path.join(S.pub, "D", k + ".npy")
        with open(p, "rb") as fh:
            ver = np.lib.format.read_magic(fh)
            hdr = np.lib.format._read_array_header(fh, ver)
        shape, fortran, dtype = hdr
        assert_(dtype == np.dtype("<f8") and fortran is False and len(shape) == 1, "npy header")
    for k in km:
        with zipfile.ZipFile(os.path.join(S.pub, "M", k + ".npz")) as z:
            infos = z.infolist()
            assert_(sorted(i.filename for i in infos) == ["bank0.npy", "bank1.npy", "query.npy"], "npz names")
            assert_(all(i.date_time == ms.NPZ_DATE and i.comment == b"" and i.extra == b"" for i in infos), "zip meta")
            assert_(z.comment == b"", "zip comment")
    txt = (" ".join(kd + km) + " ".join(files)).lower()
    assert_(not any(w in txt for w in words), "no family/variant words in public names")
    # key order must not follow generation order (family, base, variant)
    gen_order = [r["key"] for r in sorted(S.D, key=lambda r: (int(r["family_index"]), int(r["base_index"]),
                                                               r["variant"]))]
    assert_(gen_order != kd, "keys reveal generation order")
    return "%d D + %d M public files" % (len(kd), len(km))


def t_digests(S):
    rows = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(S.prv, "digests.txt"), encoding="utf-8")]
    hs = [r[2] for r in rows]
    assert_(len(hs) == len(set(hs)), "digest unique in split")
    for r in S.D:
        assert_(ms.sha(S.x(r["key"])) == r["x_sha256"], "x digest")
    return set(hs)


def check_split(out, split, quiet):
    S = check("%s: load" % split, lambda: Split(out, split), quiet)
    if S is None:
        return None
    check("%s: counts & generator.json" % split, lambda: t_counts(S), quiet)
    check("%s: D variants labels/events/widths/coordinates" % split, lambda: t_variants(S), quiet)
    check("%s: D0 normal pulses" % split, lambda: t_d0_pulses(S), quiet)
    check("%s: width/polarity/rule balance" % split, lambda: t_balance(S, not quiet), quiet)
    check("%s: M bank structure and answers" % split, lambda: t_M(S), quiet)
    check("%s: public leak" % split, lambda: t_public(S), quiet)
    dig = check("%s: digests" % split, lambda: t_digests(S), quiet)
    return S, dig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK"))
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="synth_test_")
    try:
        # unit checks of formulas
        check("pulse shape (single point full height, sin profile)",
              lambda: assert_(ms.pulse_values(1, 0.2)[0] == 0.2 and
                              np.allclose(ms.pulse_values(4, 1.0), np.sin(np.pi * (np.arange(4) + 0.5) / 4))))
        check("templates zero on centre plateau, flat beyond |v|>=1.45",
              lambda: assert_(all(
                  np.all(ms.tile_background(240, 120, fam, c, 0.15)[106:135] == 0.5) and
                  np.all(ms.tile_background(240, 120, fam, c, 0.15)[:50] == 0.5)
                  for s in ms.SPLITS.values() for fam in s["families"] for c in "XY")))
        check("X != Y template in every family", lambda: assert_(all(
            not np.array_equal(ms.tile_background(240, 120, fam, "X", .15), ms.tile_background(240, 120, fam, "Y", .15))
            for s in ms.SPLITS.values() for fam in s["families"])))
        check("runs() half-open maximal", lambda: assert_(
            ms.runs(np.array([1, 1, 0, 1, 0, 0, 1], np.int8)) == [(0, 2), (3, 4), (6, 7)]))
        # CLI guards
        g = os.path.join(tmp, "guard")
        p = run_gen("confirm", g)
        check("confirm refused without authorization flag",
              lambda: assert_(p.returncode != 0 and not os.path.exists(os.path.join(g, "inputs"))))
        # dev twice
        d1, d2 = os.path.join(tmp, "dev1"), os.path.join(tmp, "dev2")
        p1, p2 = run_gen("dev", d1), run_gen("dev", d2)
        check("dev generation exit 0", lambda: assert_(p1.returncode == 0 and p2.returncode == 0, p1.stderr + p2.stderr))
        check("dev determinism (identical bytes)", lambda: assert_(tree_bytes(d1) == tree_bytes(d2)))
        p3 = run_gen("dev", d1)
        check("refuse overwrite of existing split", lambda: assert_(p3.returncode != 0))
        dev = check_split(d1, "dev", quiet=False)
        # confirm: throwaway only, silent
        c1, c2 = os.path.join(tmp, "conf1"), os.path.join(tmp, "conf2")
        q1, q2 = run_gen("confirm", c1, auth=True), run_gen("confirm", c2, auth=True)
        check("confirm generation exit 0 (temp only)", lambda: assert_(q1.returncode == 0 and q2.returncode == 0), True)
        check("confirm determinism (identical bytes)", lambda: assert_(tree_bytes(c1) == tree_bytes(c2)), True)
        conf = check_split(c1, "confirm", quiet=True)
        # split separation: put dev next to confirm and regenerate confirm with the cross-split check
        def sep():
            assert_(dev and conf and dev[1] is not None and conf[1] is not None)
            assert_(not (dev[1] & conf[1]), "digest collision")
            assert_(not set(ms.SPLITS["dev"]["families"]) & set(ms.SPLITS["confirm"]["families"]))
            assert_(ms.SPLITS["dev"]["root"] != ms.SPLITS["confirm"]["root"])
            hx = lambda S: {r["key"].split("-")[2] for r in S.man}  # noqa: E731
            assert_(not (hx(dev[0]) & hx(conf[0])), "key hex overlap")
            shutil.copytree(os.path.join(d1, "private", "synth", "dev"), os.path.join(c2, "private", "synth", "dev"))
            shutil.rmtree(os.path.join(c2, "private", "synth", "confirm"))
            shutil.rmtree(os.path.join(c2, "inputs", "synth", "confirm"))
            r = run_gen("confirm", c2, auth=True)
            assert_(r.returncode == 0)
            j = json.load(open(os.path.join(c2, "private", "synth", "confirm", "generator.json"), encoding="utf-8"))
            assert_(j["cross_split_check"]["status"] == "no_collision")
        check("split separation (digests, families, roots, keys, cross-split check)", sep, True)
        # real dev split == regeneration
        if a.work and os.path.isdir(os.path.join(a.work, "inputs", "synth", "dev")):
            def same():
                A = {k: v for k, v in tree_bytes(os.path.join(a.work, "inputs", "synth", "dev")).items()}
                B = tree_bytes(os.path.join(d1, "inputs", "synth", "dev"))
                assert_(A == B, "public differs")
                A = tree_bytes(os.path.join(a.work, "private", "synth", "dev"))
                B = tree_bytes(os.path.join(d1, "private", "synth", "dev"))
                diff = sorted(k for k in set(A) | set(B) if A.get(k) != B.get(k))
                assert_(not diff, "private differs: %s" % diff)
            check("WORK dev split == fresh regeneration", same)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    nfail = sum(1 for _, ok in RESULTS if not ok)
    print("tests: %d passed, %d failed; temp dir removed: %s" % (len(RESULTS) - nfail, nfail, not os.path.exists(tmp)))
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
