"""CPU-only tests for supplement.py on temporary fixtures (nothing outside a temp dir is written).

    set -a; . "$WORK/env.sh"; set +a; cd "$WORK/code"
    CUDA_VISIBLE_DEVICES='' $PY -B test_supplement.py -v 2>&1 | tee "$WORK/logs/test_supplement.log"

Audit tables are produced by the real audit_synth_windows.compare()/csv_bytes()/gz() on small fake arrays (W=3),
run.json counts with the formulas of audit_synth_windows.run_stage. RealCopy (skipped when absent) copies
tests.csv, time.csv and checks.json of the earlier assembly dry run (logs/assembly2.dir) and the real test logs
into the temp tree and checks that every earlier row/item is kept byte-identical; it reads nothing else.
"""
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_synth_windows as A
import supplement as S

T = 360
METHODS = ("N0", "ctx_center", "ctx_flank", "ctx_swap")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    data = buf.getvalue().encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def counts_like_run_stage(out):
    """audit_synth_windows.run_stage counts, recomputed from the written tables."""
    c = {}
    for name in ("windows", "changes", "keys"):
        body = gzip.decompress((out / f"{name}.csv.gz").read_bytes()).split(b"\n", 1)[1]
        c[name] = body.count(b"\n")
    rd = lambda n: list(csv.DictReader(io.StringIO(gzip.decompress((out / f"{n}.csv.gz").read_bytes()).decode())))
    keys, wins, chg = rd("keys"), rd("windows"), rd("changes")
    c.update(bases=sum(r["variant"] == "D0" for r in keys), keys=len(keys),
             token_accepted=sum(r["token_accepted"] == "1" for r in keys),
             token_mismatch=[r["key"] for r in keys if r["token_accepted"] != "1"],
             x_diff_outside_support=sum(int(r["n_x_diff_outside_support"] or 0) for r in keys))
    c.update(windows_with_change=sum(r["has_change"] == "1" for r in wins),
             windows_img_diff=sum(r["img_equal"] == "0" for r in wins),
             windows_nonlocal_pixels_changed=sum(r["nonlocal_img_equal"] == "0" for r in wins),
             change_rows_unobservable=sum(r["observable"] == "0" for r in chg),
             injections_tail_uncovered=sum("tail_uncovered" in r["flags"] for r in chg),
             change_rows_pixel_invisible=sum("pixel_invisible" in r["flags"] for r in chg))
    return c


class Fixture:
    """A tiny $WORK: one synthetic stage 'dev' with 2 bases x D0..D7 (+D8, excluded), sealed diag, M.csv."""

    def __init__(self, root):
        self.w = Path(root)
        self.priv = self.w / "private"
        self.pub = self.w / "public"
        rng = np.random.default_rng(7)
        for d in ("code", "logs", "public/synth"):
            (self.w / d).mkdir(parents=True, exist_ok=True)
        (self.w / "code" / "audit_synth_windows.py").write_text("# audit code fixture\n")
        (self.w / "code" / "predict.py").write_text("# predict fixture\n")
        syn = self.priv / "synth" / "dev"
        diag = self.priv / "diag" / "dev"
        pred = self.priv / "pred" / "dev"
        for d in (syn, diag, pred):
            d.mkdir(parents=True, exist_ok=True)
        man, inj, ev, seal_files = [], [], [], {}
        wrows, crows, krows, stage_rows = [], [], [], []
        Wn = A.windows_of(T) if hasattr(A, "windows_of") else 1 + (T - 240) // 60
        for b in range(2):
            bid = f"base{b}"
            x0 = rng.normal(size=T)
            im0 = rng.integers(0, 255, size=(Wn, 3, 240, 240), dtype=np.uint8)
            tok0 = rng.normal(size=(Wn, 225, 4)).astype(np.float32)
            d0 = f"D-dev-b{b}v0"
            series = {"D0": (d0, x0, im0, tok0, [])}
            for j, v in enumerate(A.VARIANTS, 1):
                key = f"D-dev-b{b}v{j}"
                a = 20 * j + 40
                xn = x0.copy()
                xn[a:a + j] += 1.0
                imn = im0.copy()
                tokn = tok0.copy()
                for w in range(Wn):
                    hit = A.affected(a, a + j, 60 * w)
                    if hit:
                        imn[w, :, 100, hit[2]:hit[3] + 1] ^= 1
                        tokn[w, 7 * 15 + hit[4]] += 0.5
                injs = [dict(injection_id=f"{v}-i0", kind="extra", shape="pulse", start=a, end=a + j, event_ids="E0")]
                series[v] = (key, xn, imn, tokn, injs)
                for i_ in injs:
                    inj.append([key, v, i_["injection_id"], "extra", "pulse", "centred", a, a, a + j, j])
                    ev.append([key, v, "E0", a, a + j, j, "one", i_["injection_id"], "extra", 0])
            # D8 exists in the manifest but is not audited
            series_meta = dict(series)
            for v, (key, x, im, tok, injs) in series_meta.items():
                man.append([key, "dev", "D", b, bid, v, T, Wn, sha(x.tobytes())])
                tsha = sha(np.ascontiguousarray(tok, dtype=np.float32).tobytes())
                p = diag / f"{key}.npz"
                np.savez(p, token_sha256=np.array(tsha), fallback=np.zeros(Wn, bool))
                seal_files[f"diag/dev/{key}.npz"] = sha(p.read_bytes())
            man.append([f"D-dev-b{b}v8", "dev", "D", b, bid, "D8", T, Wn, "0" * 64])
            d0row = dict(stage="dev", key=d0, d0_key=d0, variant="D0", base_id=bid, family_index=b, base_index=b,
                         T=T, W=Wn, x_sha256_ok=True, token_sha256_sealed=sha(tok0.tobytes()),
                         token_sha256_replay=sha(tok0.tobytes()), token_accepted=True, d0_token_accepted=True,
                         encode_s=0.5, status="ok")
            krows.append(d0row)
            for v in A.VARIANTS:
                key, xn, imn, tokn, injs = series[v]
                meta = dict(stage="dev", d0_key=d0, key=key, variant=v, base_id=bid, family_index=b, base_index=b)
                wr, cr, kf = A.compare(meta, x0, xn, x0, xn, im0, imn, tok0, tokn, True, True, injs,
                                       np.zeros(Wn, bool), np.zeros(Wn, bool))
                wrows += wr
                crows += cr
                krows.append(dict(meta, T=T, W=Wn, x_sha256_ok=True, token_sha256_sealed=sha(tokn.tobytes()),
                                  token_sha256_replay=sha(tokn.tobytes()), token_accepted=True, d0_token_accepted=True,
                                  encode_s=0.25 + 0.01 * len(krows), compare_s=0.125, status="ok", **kf))
                stage_rows += [["dev", "window", key, f"{w}.0"] for w in range(Wn)]
                stage_rows += [["dev", "event", key, ""]]
        write_csv(syn / "manifest.csv", ["key", "split", "module", "family_index", "base_id", "variant", "T",
                                         "n_windows", "x_sha256", "base_index"],
                  [r + [r[3]] for r in man] + [["M-dev-x", "dev", "M", 0, "", "", 4800, 77, "", 0]])
        write_csv(syn / "injections_D.csv", ["key", "variant", "injection_id", "kind", "shape", "mode", "anchor", "start",
                                             "end", "width"], inj)
        write_csv(syn / "events_D.csv", ["key", "variant", "event_id", "start", "end", "length", "width_bin",
                                         "injection_ids", "kind", "overlaps_normal_pulse"], ev)
        # M predictions and receipts
        mrows = []
        for mk in ("M-dev-a", "M-dev-b"):
            for q in range(2):
                for bank in ("bank0", "bank1"):
                    for m in METHODS:
                        mrows.append([mk, q, bank, m, 16, sha(f"{mk}{q}qi".encode()), sha(f"{mk}{q}qt".encode()),
                                      sha(f"{mk}{bank}bi".encode()), sha(f"{mk}{bank}bt".encode()),
                                      sha(f"{mk}{bank}c".encode()), 0, 0, repr(rng.normal())])
        write_csv(pred / "M.csv", list(S.M_KEY) + list(S.M_DIG) + ["z"], mrows)
        seal_files["pred/dev/M.csv"] = sha((pred / "M.csv").read_bytes())
        (pred / "SEAL.json").write_text(json.dumps(dict(stage="dev", files=dict(sorted(seal_files.items()))), indent=1))
        msha = seal_files["pred/dev/M.csv"]
        write_csv(self.pub / "synth" / "m_receipts.csv.gz", ["stage", "M_csv_sha256"] + list(S.M_KEY) + list(S.M_DIG),
                  [["dev", msha] + r[:12] for r in mrows])
        self.m_rows = len(mrows)
        write_csv(self.pub / "synth" / "stages.csv.gz", ["stage", "kind", "key", "window"], stage_rows)
        # audit outputs exactly as run_stage writes them
        out = self.priv / "audit_synth" / "dev"
        out.mkdir(parents=True)
        files = {}
        for name, cols, rows in (("windows", A.WIN_COLS, wrows), ("changes", A.CHG_COLS, crows), ("keys", A.KEY_COLS, krows)):
            A.atomic(out / f"{name}.csv.gz", A.gz(A.csv_bytes(cols, rows)))
            files[f"{name}.csv.gz"] = sha((out / f"{name}.csv.gz").read_bytes())
        self.run = dict(stage="dev", utc_start="2026-12-22T00:00:00+00:00", utc_end="2026-12-22T01:00:00+00:00",
                        command=["audit_synth_windows.py", "dev", "--gpu"], status="OK",
                        seal_sha256=sha((pred / "SEAL.json").read_bytes()),
                        manifest_sha256=sha((syn / "manifest.csv").read_bytes()),
                        injections_sha256=sha((syn / "injections_D.csv").read_bytes()),
                        events_sha256=sha((syn / "events_D.csv").read_bytes()),
                        code=dict(audit=sha((self.w / "code" / "audit_synth_windows.py").read_bytes()),
                                  predict_frozen=sha((self.w / "code" / "predict.py").read_bytes()),
                                  pinned_checked_against_seal=["TRI/x.py"]),
                        environment=dict(device="GPU fixture, 1.0", torch="2.x", numpy=np.__version__, slots=2,
                                         memory_fraction_per_process=0.25, batch=16, dtype="float32", tf32=False),
                        counts=counts_like_run_stage(out),
                        resources=dict(wall_s=3600.5, encode_s=1000.25, compare_s=50.5, gpu_peak_bytes=123456789,
                                       gpu_reserved_bytes=223456789, rss_peak_kb=4567890, resumed_bases=0),
                        files=files, definitions="window w covers [60w, 60w+240)")
        self.write_run()
        # public tree as left by assemble.py
        (self.pub / "freeze.json").write_text(json.dumps(dict(code_sha256={"predict.py": self.run["code"]["predict_frozen"]})))
        self.checks0 = dict(assembled_utc="2026-12-22T00:00:00Z", decision="INCOMPLETE", n_fail=1, stages=["dev"],
                            items=[S.item("tests_latest", "no FAIL among latest results", {"FAIL": 1}, "FAIL",
                                          source="tests.csv"),
                                   S.item("protocol_copy", "x", "x", "PASS", source="$PLAN/protocol.json")])
        (self.pub / "checks.json").write_text(json.dumps(self.checks0, indent=1, sort_keys=True) + "\n")
        self.tests0 = [["test_readout.py", "distance", "{}", "[0]", "[0]", "null", "PASS", "2026-12-21T15:46:51Z",
                        "logs/tests_A.jsonl", "1"],
                       ["test_synth.py", "WORK", "", "", "", "", "FAIL", "", "logs/test_synth_postseal.log", "1"],
                       ["test_synth.py", "WORK", "", "", "", "", "PASS", "", "logs/test_synth_cleanroot.log", "0"],
                       ["orchestrator", "ORCHESTRATOR_NOTE", "", "", "note, with comma", "", "SEE_LOG", "2026", "logs/O.md", "1"]]
        write_csv(self.pub / "tests.csv", S.TEST_COLS, self.tests0)
        self.time0 = [["dev", "key", "predict", "D-dev-b0v0", "D", "360.0", "3.0", "1.5", "", "", "", "", "", "", "", "", "",
                       "one shared encode per series for all four methods (counted once)"]]
        write_csv(self.pub / "time.csv", S.TIME_COLS, self.time0)
        # logs
        L = self.w / "logs"
        j = []
        for run, status in ((1, "FAIL"), (2, "PASS"), (3, "PASS")):
            for t in ("geometry", "renderer_range"):
                st = status if t == "renderer_range" else "PASS"
                j.append(dict(utc=f"2026-12-21T17:0{run}:00+00:00", file="test_audit_windows.py", test=t,
                              param={"t": 1}, expected="x", observed={"o": run}, error=None, status=st))
                if run == 1 and st == "FAIL":
                    break
        (L / "tests_audit_windows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in j))
        (L / "test_replay_public.log").write_text(
            "test_a (test_replay_public.ReplayTest.test_a) ... ok\ntest_b (test_replay_public.ReplayTest.test_b) ... ok\n\n"
            + "-" * 70 + "\nRan 2 tests in 0.389s\n\nOK\n")
        (L / "test_check_release.log").write_text(
            "test_c (__main__.Fixture.test_c) ... ok\n\n" + "-" * 70 + "\nRan 1 test in 1.0s\n\nOK\n")
        (L / "test_synth_postseal.log").write_text(
            "PASS  pulse shape (single point full height, sin profile)\nPASS  dev: counts & generator.json  D=288 M=64\n"
            "    w  +X\nFAIL  WORK dev split == fresh regeneration  AssertionError: private differs: ['generator.json']\n"
            "tests: 2 passed, 1 failed; temp dir removed: True\n")
        (L / "test_synth_cleanroot.log").write_text(
            "PASS  pulse shape (single point full height, sin profile)\nPASS  dev: counts & generator.json  D=288 M=64\n"
            "PASS  WORK dev split == fresh regeneration\ntests: 3 passed, 0 failed; temp dir removed: True\n")

    def write_run(self):
        out = self.priv / "audit_synth" / "dev"
        (out / "run.json").write_text(json.dumps(self.run, indent=1, sort_keys=True) + "\n")

    def rewrite_table(self, name, fn, recount=True):
        """Edit an audit table, then make run.json consistent with it (files digest, optionally counts)."""
        out = self.priv / "audit_synth" / "dev"
        p = out / f"{name}.csv.gz"
        rows = list(csv.reader(io.StringIO(gzip.decompress(p.read_bytes()).decode())))
        rows = [rows[0]] + fn(rows[0], rows[1:])
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rows)
        p.write_bytes(A.gz(buf.getvalue().encode()))
        self.run["files"][f"{name}.csv.gz"] = sha(p.read_bytes())
        if recount:
            self.run["counts"] = counts_like_run_stage(out)
        self.write_run()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="supp_")
        self.env = os.environ.get("WORK")
        os.environ["WORK"] = str(Path(self.tmp) / "wk_fixture_q7z")
        self.f = Fixture(Path(self.tmp) / "wk_fixture_q7z")

    def tearDown(self):
        if self.env is None:
            os.environ.pop("WORK", None)
        else:
            os.environ["WORK"] = self.env
        shutil.rmtree(self.tmp)

    def run_step(self, *args):
        return S.main([*args, "--work", str(self.f.w), "--public", str(self.f.pub)])

    def checks(self):
        return json.loads((self.f.pub / "checks.json").read_text())

    def items(self, step, stage=None):
        return {i["id"]: i for i in self.checks()["items"]
                if i["source"].startswith(f"supplement.py {step} |") and (stage is None or i["stage"] == stage)}

    def no_private(self):
        words = [str(self.f.w), self.f.w.name, socket.gethostname().split(".")[0]]
        for p in self.f.pub.rglob("*"):
            if p.is_file():
                b = p.read_bytes()
                t = (gzip.decompress(b) if p.suffix == ".gz" else b).decode("utf-8", "replace")
                for w in words:
                    self.assertNotIn(w, t, p.name)


class Audit(Base):
    def test_happy_and_rerun(self):
        self.assertEqual(self.run_step("audit", "--stages", "dev,confirm"), 0)
        it = self.items("audit", "dev")
        for k in ("audit_run_status", "audit_files_sha256", "audit_provenance", "audit_counts", "audit_keys_vs_manifest",
                  "audit_token_identity", "audit_joins", "audit_join_stages", "audit_export_public"):
            self.assertEqual(it[k]["status"], "PASS", (k, it[k]["observed"]))
        self.assertEqual(self.items("audit", "confirm")["audit_run_receipt"]["status"], "NOT_RUN")
        src, dst = self.f.priv / "audit_synth" / "dev", self.f.pub / "synth" / "audit" / "dev"
        for n in S.TABLES + ("run.json",):
            self.assertEqual((src / n).read_bytes(), (dst / n).read_bytes(), n)
        self.assertEqual(sorted(p.name for p in dst.iterdir()), sorted(S.TABLES + ("run.json",)))
        items = self.checks()["items"]
        before = {n: (dst / n).read_bytes() for n in S.TABLES}
        self.assertEqual(self.run_step("audit", "--stages", "dev,confirm"), 0)
        self.assertEqual(len(self.checks()["items"]), len(items))
        self.assertEqual(self.items("audit", "dev")["audit_export_public"]["observed"]["action"], "unchanged")
        self.assertEqual(before, {n: (dst / n).read_bytes() for n in S.TABLES})
        old = [i for i in self.checks()["items"] if not i["source"].startswith("supplement.py")]
        self.assertEqual(old, self.f.checks0["items"])           # earlier items untouched, earlier FAIL kept
        self.assertEqual(self.checks()["n_fail"], 1)
        self.no_private()

    def test_private_path_in_run_json_is_substituted(self):
        self.f.run["command"] = [str(self.f.w / "code" / "audit_synth_windows.py"), "dev", "--gpu"]
        self.f.write_run()
        self.assertEqual(self.run_step("audit", "--stages", "dev"), 0)
        e = self.items("audit", "dev")["audit_export_public"]
        self.assertTrue(e["observed"]["run_json_substituted"])
        pub = json.loads((self.f.pub / "synth/audit/dev/run.json").read_text())
        self.assertEqual(pub["command"][0], "$WORK/code/audit_synth_windows.py")
        self.assertEqual(pub["files"], self.f.run["files"])
        self.no_private()

    def test_tampered_table_never_published(self):
        p = self.f.priv / "audit_synth/dev/windows.csv.gz"
        p.write_bytes(A.gz(gzip.decompress(p.read_bytes()).replace(b",1,", b",0,", 1)))
        self.assertEqual(self.run_step("audit", "--stages", "dev", "--allow-not-ok"), 1)
        it = self.items("audit", "dev")
        self.assertEqual(it["audit_files_sha256"]["status"], "FAIL")
        self.assertEqual(it["audit_export_public"]["status"], "FAIL")
        self.assertFalse((self.f.pub / "synth/audit/dev").exists())

    def test_status_not_ok(self):
        self.f.run["status"] = "TOKEN_HASH_MISMATCH"
        self.f.write_run()
        self.assertEqual(self.run_step("audit", "--stages", "dev"), 1)
        self.assertFalse((self.f.pub / "synth/audit/dev").exists())
        self.assertEqual(self.run_step("audit", "--stages", "dev", "--allow-not-ok"), 1)
        e = self.items("audit", "dev")["audit_export_public"]
        self.assertEqual((e["status"], e["observed"]["run_status"]), ("FAIL", "TOKEN_HASH_MISMATCH"))
        self.assertTrue((self.f.pub / "synth/audit/dev/run.json").is_file())

    def test_token_identity(self):
        def fn(h, rows):
            i, j = h.index("token_sha256_sealed"), h.index("token_sha256_replay")
            rows[3][i] = rows[3][j] = "f" * 64                   # consistent flags, but not the sealed diag digest
            return rows
        self.f.rewrite_table("keys", fn)
        self.assertEqual(self.run_step("audit", "--stages", "dev"), 1)
        it = self.items("audit", "dev")
        self.assertEqual(it["audit_token_identity"]["status"], "FAIL")
        self.assertIn("token_sha256_sealed_not_diag", it["audit_token_identity"]["observed"]["problems"])
        self.assertFalse((self.f.pub / "synth/audit/dev").exists())

    def test_accepted_flag_inconsistent(self):
        def fn(h, rows):
            rows[2][h.index("token_sha256_replay")] = "e" * 64      # replay differs but token_accepted still 1
            return rows
        self.f.rewrite_table("keys", fn)
        self.assertEqual(self.run_step("audit", "--stages", "dev"), 1)
        self.assertIn("token_accepted_inconsistent",
                      self.items("audit", "dev")["audit_token_identity"]["observed"]["problems"])

    def test_duplicate_and_missing_windows(self):
        self.f.rewrite_table("windows", lambda h, rows: rows + [rows[0]])
        self.assertEqual(self.run_step("audit", "--stages", "dev"), 1)
        self.assertEqual(self.items("audit", "dev")["audit_joins"]["status"], "FAIL")
        self.assertEqual(self.items("audit", "dev")["audit_counts"]["status"], "PASS")

    def test_count_differs_from_run(self):
        self.f.run["counts"]["windows_img_diff"] += 1
        self.f.write_run()
        self.assertEqual(self.run_step("audit", "--stages", "dev"), 1)
        c = self.items("audit", "dev")["audit_counts"]
        self.assertEqual((c["status"], list(c["observed"]["differences"])), ("FAIL", ["windows_img_diff"]))

    def test_change_row_not_injection(self):
        def fn(h, rows):
            rows[0][h.index("end")] = str(int(rows[0][h.index("end")]) + 1)
            return rows
        self.f.rewrite_table("changes", fn)
        self.assertEqual(self.run_step("audit", "--stages", "dev"), 1)
        self.assertEqual(self.items("audit", "dev")["audit_joins"]["status"], "FAIL")

    def test_stages_join(self):
        p = self.f.pub / "synth/stages.csv.gz"
        lines = gzip.decompress(p.read_bytes()).decode().splitlines()
        p.write_bytes(gzip.compress(("\n".join(lines[:-2]) + "\n").encode(), mtime=0))
        self.assertEqual(self.run_step("audit", "--stages", "dev"), 1)
        j = self.items("audit", "dev")["audit_join_stages"]
        self.assertEqual((j["status"], j["observed"]["only_audit"]), ("FAIL", 1))

    def test_provenance_code_changed(self):
        (self.f.w / "code" / "audit_synth_windows.py").write_text("# changed\n")
        self.assertEqual(self.run_step("audit", "--stages", "dev"), 1)
        self.assertEqual(self.items("audit", "dev")["audit_provenance"]["status"], "FAIL")
        self.assertFalse((self.f.pub / "synth/audit/dev").exists())

    def test_existing_different_copy_needs_replace(self):
        dst = self.f.pub / "synth/audit/dev"
        dst.mkdir(parents=True)
        (dst / "keys.csv.gz").write_bytes(b"old")
        self.assertEqual(self.run_step("audit", "--stages", "dev"), 1)
        self.assertEqual((dst / "keys.csv.gz").read_bytes(), b"old")
        self.assertEqual(self.run_step("audit", "--stages", "dev", "--replace"), 0)
        self.assertEqual(self.items("audit", "dev")["audit_export_public"]["observed"]["action"], "replaced")


class MReceipts(Base):
    def go(self):
        return self.run_step("mreceipts", "--m-rows", str(self.f.m_rows))

    def edit(self, fn):
        p = self.f.pub / "synth/m_receipts.csv.gz"
        rows = list(csv.reader(io.StringIO(gzip.decompress(p.read_bytes()).decode())))
        write_csv(p, rows[0], fn(rows[0], rows[1:]))

    def test_happy(self):
        self.assertEqual(self.go(), 0)
        self.assertTrue(all(i["status"] == "PASS" for i in self.items("mreceipts").values()))
        self.assertEqual(self.run_step("mreceipts"), 1)          # default 10240 rows expected
        self.assertEqual(self.items("mreceipts")["m_receipts_rows"]["status"], "FAIL")

    def test_digest_field(self):
        self.edit(lambda h, r: [x[:h.index("bank_tok_sha256")] + ["0" * 64] + x[h.index("bank_tok_sha256") + 1:]
                                if i == 5 else x for i, x in enumerate(r)])
        self.assertEqual(self.go(), 1)
        v = self.items("mreceipts")["m_receipts_vs_sealed_M"]
        self.assertEqual(v["observed"]["field_mismatches"], {"bank_tok_sha256": 1})

    def test_duplicate_row(self):
        self.edit(lambda h, r: r[:-1] + [r[0]])
        self.assertEqual(self.go(), 1)
        it = self.items("mreceipts")
        self.assertEqual(it["m_receipts_unique"]["status"], "FAIL")
        self.assertEqual(it["m_receipts_vs_sealed_M"]["observed"]["missing_in_receipts"], 1)

    def test_sha_column(self):
        self.edit(lambda h, r: [[x[0], "a" * 64] + x[2:] for x in r])
        self.assertEqual(self.go(), 1)

    def test_m_changed_after_seal(self):
        p = self.f.priv / "pred/dev/M.csv"
        p.write_bytes(p.read_bytes() + b"\n")
        self.assertEqual(self.go(), 1)


class Tests(Base):
    def rows(self):
        with open(self.f.pub / "tests.csv", newline="") as f:
            return list(csv.DictReader(f))

    def test_rows_latest_and_rerun(self):
        self.assertEqual(self.run_step("tests"), 0)
        R = self.rows()
        self.assertEqual(R[0]["name"], "distance")
        self.assertEqual(R[1]["name"], "ORCHESTRATOR_NOTE")      # kept rows, order kept
        self.assertEqual(R[1]["observed"], "note, with comma")
        aw = [r for r in R if r["suite"] == "test_audit_windows.py" and r["name"] == "renderer_range"]
        self.assertEqual([(r["status"], r["latest"]) for r in aw], [("FAIL", "0"), ("PASS", "0"), ("PASS", "1")])
        ws = [r for r in R if r["name"] == "WORK dev split == fresh regeneration"]
        self.assertEqual({(r["suite"], r["status"], r["latest"]) for r in ws},
                         {("test_synth.py", "FAIL", "1"), ("test_synth.py[clean_root]", "PASS", "1")})
        self.assertIn("AssertionError", next(r["error"] for r in ws if r["status"] == "FAIL"))
        self.assertFalse(any(r["name"] == "WORK" for r in R))     # assemble's first-word rows replaced
        it = self.items("tests")
        self.assertEqual(it["test_run:test_synth.py"]["status"], "FAIL")
        self.assertEqual(it["test_run:test_synth.py[clean_root]"]["status"], "PASS")
        self.assertEqual(it["test_run:test_audit_windows.py"]["status"], "PASS")
        self.assertEqual(it["test_run:test_audit_windows.py"]["observed"]["earlier_failure_rows_kept"], 2)
        self.assertEqual(it["test_run:test_replay_public.py"]["status"], "PASS")
        self.assertEqual(it["test_run:test_check_release.py"]["status"], "PASS")
        self.assertEqual(it["test_run:test_supplement.py"]["status"], "NOT_RUN")
        self.assertEqual(it["tests_latest_after_supplement"]["status"], "FAIL")
        b = (self.f.pub / "tests.csv").read_bytes()
        self.assertEqual(self.run_step("tests"), 0)
        self.assertEqual((self.f.pub / "tests.csv").read_bytes(), b)

    def test_changed_params_failure_stays_latest(self):
        L = self.f.w / "logs" / "tests_audit_windows.jsonl"
        rows = [json.loads(l) for l in L.read_text().splitlines()]
        for r in rows:
            if r["utc"] > "2026-12-21T17:01:59" and r["test"] == "renderer_range":
                r["param"] = {"t": 1, "noise": 0.003}
        L.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.assertEqual(self.run_step("tests"), 0)
        aw = [r for r in self.rows() if r["name"] == "renderer_range"]
        self.assertEqual([(r["status"], r["latest"]) for r in aw], [("FAIL", "1"), ("PASS", "0"), ("PASS", "1")])
        it = self.items("tests")["test_run:test_audit_windows.py"]
        self.assertEqual((it["status"], it["observed"]["latest_failing"]), ("CHECK", ["renderer_range"]))

    def test_private_path_envified_and_host_refused(self):
        L = self.f.w / "logs" / "tests_audit_windows.jsonl"
        L.write_text(L.read_text() + json.dumps(dict(file="test_audit_windows.py", test="p", status="PASS",
                                                     observed=str(self.f.w / "x"))) + "\n")
        self.assertEqual(self.run_step("tests"), 0)
        self.assertTrue(any(r["observed"] == "$WORK/x" for r in self.rows()))
        self.no_private()
        b = (self.f.pub / "tests.csv").read_bytes()
        L.write_text(L.read_text() + json.dumps(dict(file="t", test="h", status="PASS",
                                                     observed=socket.gethostname().split(".")[0])) + "\n")
        self.assertEqual(self.run_step("tests"), 1)
        self.assertEqual((self.f.pub / "tests.csv").read_bytes(), b)


def run_counts(rows):
    """RUN_SUMMARY rows of parse_jsonl -> [(n tests, status)] in order."""
    out = []
    for r in rows:
        if r["name"] == "RUN_SUMMARY":
            tail = r["observed"].rsplit("): ", 1)[1]
            out.append((sum(int(x.split()[0]) for x in tail.split(", ")), r["status"]))
    return out


class JsonlRuns(unittest.TestCase):
    """Run splitting of tests_audit_windows.jsonl: repeated names (old versions) and the explicit suite start."""

    OLD = ["geometry_affected", "coverage_2400_four_windows", "coverage_first_point_one_window",
           "renderer_pixel_range_within_prediction", "observation_noiseless_simplify_spill", "rows_and_unique_joins",
           "identical_copy_zero_deltas", "D1_four_windows_patch_columns", "D1_window_flags_and_local_token_delta",
           "D7_tail_uncovered_and_first_point", "D2_removal_covered", "token_hash_mismatch_dn_rejected",
           "x_diff_outside_support", "token_and_pixel_stats_recompute", "token_hash_mismatch_d0_rejects_all",
           "part_receipt_and_tamper", "gzip_deterministic"]
    NEW_FRONT = ["x_digest_equals_make_synth_sha", "x_digest_known_vector",
                 "load_x_generator_digest_accepted_raw_rejected", "load_x_rejects_malformed_missing_empty"]

    def parse(self, names_status):
        d = tempfile.mkdtemp(prefix="supp_")
        try:
            p = Path(d) / "tests_audit_windows.jsonl"
            p.write_text("".join(json.dumps(dict(utc=f"2026-12-21T17:{i // 60:02d}:{i % 60:02d}+00:00",
                                                 file="test_audit_windows.py", test=n, param={}, status=s)) + "\n"
                                 for i, (n, s) in enumerate(names_status)))
            return S.parse_jsonl(p, "logs/tests_audit_windows.jsonl")
        finally:
            shutil.rmtree(d)

    def test_four_runs_new_tests_in_front(self):
        run1 = [(n, "FAIL" if i == 3 else "PASS") for i, n in enumerate(self.OLD[:4])]
        run2 = [(n, "PASS") for n in self.OLD[:11]]
        run3 = [(n, "PASS") for n in self.OLD]
        tail = self.OLD[:15] + ["part_receipt_code_digest_and_tamper", "gzip_deterministic"] + \
            [f"verify_or_production_{k}" for k in range(10)]
        run4 = [(n, "PASS") for n in self.NEW_FRONT + tail]
        self.assertEqual(len(run4), 31)
        rows = self.parse(run1 + run2 + run3 + run4)
        self.assertEqual(run_counts(rows), [(4, "FAIL"), (11, "PASS"), (17, "PASS"), (31, "PASS")])
        self.assertEqual([r["name"] for r in rows if r["name"] != "RUN_SUMMARY"],     # no record lost, order kept
                         [n for n, _ in run1 + run2 + run3 + run4])

    def test_old_behaviour_and_marker_first_line(self):
        rows = self.parse([(n, "PASS") for n in self.OLD[:3]] * 2)             # repeated names still split
        self.assertEqual(run_counts(rows), [(3, "PASS"), (3, "PASS")])
        rows = self.parse([(n, "PASS") for n in self.NEW_FRONT + self.OLD])     # marker as the very first record
        self.assertEqual(run_counts(rows), [(21, "PASS")])
        rows = self.parse([(n, "PASS") for n in self.NEW_FRONT + self.OLD] * 2)
        self.assertEqual(run_counts(rows), [(21, "PASS"), (21, "PASS")])


class Time(Base):
    def test_rows_and_rerun(self):
        self.assertEqual(self.run_step("time", "--stages", "dev,confirm"), 0)
        with open(self.f.pub / "time.csv", newline="") as f:
            R = list(csv.DictReader(f))
        self.assertEqual(list(R[0].values()), self.f.time0[0])
        st = [r for r in R if r["phase"] == S.PHASE and r["level"] == "stage"]
        self.assertEqual(len(st), 1)
        self.assertEqual((st[0]["wall_s"], st[0]["gpu_peak_bytes"], st[0]["cpu_s"], st[0]["procs"]),
                         ("3600.5", "123456789", "50.5", "2"))
        self.assertEqual(sum(r["phase"] == S.PHASE and r["level"] == "key" for r in R), 16)
        b = (self.f.pub / "time.csv").read_bytes()
        self.assertEqual(self.run_step("time", "--stages", "dev,confirm"), 0)
        self.assertEqual((self.f.pub / "time.csv").read_bytes(), b)
        self.assertEqual(self.items("time", "confirm")["audit_time"]["status"], "NOT_RUN")


class All(Base):
    def test_all(self):
        self.assertEqual(self.run_step("all", "--stages", "dev", "--m-rows", str(self.f.m_rows)), 0)
        self.assertEqual(self.checks()["n_fail"], 3)   # assemble's tests_latest + test_synth WORK root + latest
        self.no_private()


@unittest.skipUnless(os.environ.get("WORK") and (Path(os.environ["WORK"]) / "logs" / "assembly2.dir").is_file(),
                     "no dry-run assembly copy")
class RealCopy(Base):
    """Tables of the earlier assembly dry run + the real test logs, copied into the temp tree."""

    def setUp(self):
        real = Path(os.environ["WORK"])
        super().setUp()
        dry = Path((real / "logs" / "assembly2.dir").read_text().strip())
        for n in ("tests.csv", "time.csv", "checks.json"):
            shutil.copyfile(dry / n, self.f.pub / n)
        for p in self.f.w.joinpath("logs").iterdir():
            p.unlink()
        for n in ("tests_audit_windows.jsonl", "test_replay_public.log", "test_check_release.log",
                  "test_synth_postseal.log", "test_synth_cleanroot.log"):
            if (real / "logs" / n).is_file():
                shutil.copyfile(real / "logs" / n, self.f.w / "logs" / n)

    def check_last_run(self, log):
        """No record lost; if the newest suite marker (S.RUN_START) exists and the run since it is complete (no test
        name repeats after it, so no later unmarked run), the last RUN_SUMMARY counts exactly the records since
        that marker. Exact per-run sizes are asserted on fixtures (JsonlRuns), not on this mutable log copy."""
        recs = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
        rr = S.parse_jsonl(log, "logs/tests_audit_windows.jsonl")
        self.assertEqual([r["name"] for r in rr if r["name"] != "RUN_SUMMARY"], [r.get("test", "") for r in recs])
        rc = run_counts(rr)
        starts = [i for i, r in enumerate(recs) if r.get("test") in S.RUN_START]
        if not starts:
            return rc, None
        tail = recs[starts[-1]:]
        names = [r.get("test") for r in tail]
        if len(set(names)) != len(names):
            return rc, None
        self.assertEqual(rc[-1], (len(tail), "PASS" if all(r.get("status") == "PASS" for r in tail) else "FAIL"))
        return rc, len(tail)

    def test_last_run_count_after_appended_repeat(self):
        """Temp copy only: append a full repeat of the newest run, then an interrupted one."""
        log = self.f.w / "logs" / "tests_audit_windows.jsonl"
        if not log.is_file():
            self.skipTest("no audit test log copied")
        rc0, n0 = self.check_last_run(log)
        if n0 is None:
            self.skipTest("no complete marked run in the log")
        lines = [l for l in log.read_text().splitlines() if l.strip()]
        tail = lines[-n0:]
        log.write_text("\n".join(lines + tail) + "\n")
        rc1, n1 = self.check_last_run(log)
        self.assertEqual((rc1, n1), (rc0 + [rc0[-1]], n0))
        log.write_text("\n".join(lines + tail + tail[:5]) + "\n")
        rc2, n2 = self.check_last_run(log)
        self.assertEqual((rc2[:-1], rc2[-1][0], n2), (rc1, 5, 5))
        print("APPENDED-REPEAT runs:", rc0[-2:], "->", rc1[-3:], "->", rc2[-3:])

    def test_kept_rows_byte_identical(self):
        orig = {n: (self.f.pub / n).read_bytes() for n in ("tests.csv", "time.csv", "checks.json")}
        h, rows = S.read_rows(self.f.pub / "tests.csv")
        self.assertEqual(S.csv_bytes(h, rows), orig["tests.csv"])            # csv round trip is exact
        self.assertEqual(S.csv_bytes(*S.read_rows(self.f.pub / "time.csv")), orig["time.csv"])
        self.assertEqual(self.run_step("tests"), 0)
        self.assertEqual(self.run_step("time", "--stages", "dev"), 0)
        handled = {"logs/" + p.name for p in (self.f.w / "logs").iterdir()}
        _, new = S.read_rows(self.f.pub / "tests.csv")
        kept = [r for r in rows if r[8] not in handled]
        self.assertEqual([r for r in new if r[8] not in handled], kept)
        self.assertTrue((self.f.pub / "time.csv").read_bytes().startswith(orig["time.csv"]))
        ch = self.checks()
        old = json.loads(orig["checks.json"])
        self.assertEqual([i for i in ch["items"] if not i["source"].startswith("supplement.py")], old["items"])
        it = self.items("tests")
        print("\nREAL-COPY test runs:", {k: (v["status"], v["observed"].get("summary") if isinstance(v["observed"], dict)
                                             else v["observed"]) for k, v in it.items()})
        self.assertEqual(it["test_run:test_synth.py"]["status"], "FAIL")
        self.assertEqual(it["test_run:test_synth.py[clean_root]"]["status"], "PASS")
        real_log = self.f.w / "logs" / "tests_audit_windows.jsonl"
        if real_log.is_file():
            rc, n = self.check_last_run(real_log)
            print("REAL-COPY audit test runs:", rc, "records since newest marker", n)
        aw = it["test_run:test_audit_windows.py"]
        self.assertEqual((aw["status"], aw["observed"]["latest_failing"]),
                         ("CHECK", ["renderer_pixel_range_within_prediction"]))   # old-params FAIL stays latest
        self.assertEqual(it["tests_latest_after_supplement"]["status"], "FAIL")
        self.no_private()


if __name__ == "__main__":
    unittest.main()
