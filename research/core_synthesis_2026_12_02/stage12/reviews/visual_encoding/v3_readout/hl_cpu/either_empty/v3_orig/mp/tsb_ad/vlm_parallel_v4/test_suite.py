"""In-memory answer fixtures and mock-only packaging tests. No inference."""
import itertools
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import batch
import replay
import suite as s


def oracle(q):
    c, p, rows, labels = (q[k] for k in ("case", "prompt", "rows", "labels"))
    if c in ("phase", "displaced", "partial", "blank"):
        return "UNSURE"
    if p == "quiet":
        return "QUIET" if c in ("000", "drift", "flat") else "FEATURE"
    if p in ("pair", "odd", "flags"):
        code = c if c in s.BITS else "000"
        have = {k for k, v in zip("Q12", code) if v == "1"}
        selected = {l for k, l in zip(rows, labels) if k in have}
        if p == "flags":
            return "".join(sorted(selected)) or "NONE"
        if len(selected) in (0, 3):
            return "SAME" if p == "odd" else "ALL"
        if len(selected) != (1 if p == "odd" else 2):
            selected = set(labels) - selected
        return "".join(sorted(selected))
    if p == "contrast":
        return labels[rows.index("T")]
    if p in ("slot", "legacy_slot", "card", "star"):
        return labels[rows.index(c[1])] if c in s.SLOTS else "NONE"
    if p == "gap":
        return "RETURN" if c.startswith("two") else "BRIDGE"
    if c.startswith(("two", "joined")):
        return "BOTH" if p == "ends" else ("TWO" if c.startswith("two") else "JOINED")
    side = {"xoff": "RIGHT", "yoff": "LEFT"}.get(c, "NEITHER")
    return {"LEFT": "RIGHT", "RIGHT": "LEFT"}.get(side, side) if q["view"] else side


def fixture(stage="SCREEN", arms=s.MAIN):
    return [dict(q, answer=oracle(q)) for q in s.jobs(stage, arms)]


class Tests(unittest.TestCase):
    def test_sizes(self):
        for stage, n in (("REPEAT", 48), ("SCREEN", 7872), ("CHECK", 24448)):
            ids = [q["qid"] for q in s.jobs(stage)]
            self.assertEqual(len(ids), n)
            self.assertEqual(len(set(ids)), n)

    def test_pass(self):
        for stage in ("SCREEN", "CHECK"):
            result = s.score(stage, s.MAIN, fixture(stage))
            self.assertEqual(len(result), 13)
            self.assertTrue(all(r["passed"] for r in result.values()))
            self.assertEqual(s.next_arms(result), s.MAIN)

    def test_fail_and_incomplete(self):
        rows = fixture()
        for r in rows:
            r["answer"] = "UNSURE"
        self.assertFalse(s.next_arms(s.score("SCREEN", s.MAIN, rows)))
        for changed in (rows[:-1], rows + rows[:1], [dict(rows[0], view=777)] + rows[1:]):
            with self.assertRaises(ValueError):
                s.score("SCREEN", s.MAIN, changed)

    def test_repeated_peaks_and_danger(self):
        rows = fixture()
        for r in rows:
            if r["arm"] == "DQ" and r["case"] == "111":
                r["answer"] = "QUIET"
            if r["arm"] == "RP" and r["case"] == "blank":
                r["answer"] = "ALL"
            if r["arm"] == "RF" and r["case"] == "100":
                r["answer"] = "UNSURE"
        result = s.score("SCREEN", s.MAIN, rows)
        self.assertFalse(result["DQ"]["passed"])
        self.assertFalse(result["RP"]["passed"])
        self.assertFalse(result["RF"]["passed"])
        self.assertTrue(result["DF"]["passed"])
        self.assertEqual(s.next_arms({"DF": result["DF"]}), ("RP", "RF"))

    def test_rotations(self):
        for o, a in itertools.product(itertools.permutations("12Q"), itertools.permutations("ABC")):
            for p in ("odd", "pair", "flags"):
                for c, expected in zip(s.BITS, ("ALL", "1Q", "2Q", "12", "12", "2Q", "1Q", "ALL")):
                    q = dict(prompt=p, case=c, rows="".join(o), labels="".join(a))
                    self.assertEqual(s.meaning(q, oracle(q)), expected)
        self.assertEqual(s.meaning(dict(rows="43210", labels="ABCDE", prompt="card"), "E"), "0")

    def test_strict_json(self):
        for raw in ('{"answer":"ALL","answer":"ALL"}', "ALL", '{"answer":"ALL","score":1}', '{"answer":"ABC"}'):
            self.assertEqual(batch.parse("pair", raw), batch.INVALID)
        self.assertEqual(batch.parse("pair", '{"answer":"UNSURE"}'), "UNSURE")

    def test_receipt_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake = b"dummy"
            batch.save(root / "panels" / "one.png", fake)
            body = batch.payload("odd", fake)
            q = dict(body_sha256=s.digest(body), image_sha256=s.digest(fake), file="one", prompt="odd")
            with patch.object(batch, "transmit", return_value={"answer": "SAME"}) as send:
                for _ in range(2):
                    batch.ask(SimpleNamespace(port=0), root, q, "reused")
                self.assertEqual(send.call_count, 1)
                with self.assertRaises(RuntimeError):
                    batch.ask(None, root, dict(q, body_sha256="changed"), "reused")

    def test_model_transport(self):
        response = Mock(status=200)
        response.read.return_value = s.encode(dict(model=s.CFG["served"], choices=[
            dict(finish_reason="stop", message=dict(content='{"answer":"SAME"}'))])).encode()
        connection = Mock()
        connection.getresponse.side_effect = [TimeoutError(), response]
        with patch.object(batch, "connect", return_value=connection):
            receipt = batch.transmit(0, b"mock", "odd")
            self.assertEqual((receipt["answer"], receipt["attempts"]), ("SAME", 2))
        connection.getresponse.side_effect = [Mock(status=429)]
        with patch.object(batch, "connect", return_value=connection):
            with self.assertRaisesRegex(RuntimeError, "429"):
                batch.transmit(0, b"mock", "odd")

    def test_round_trip(self):
        def fake_design(args, folder, stage, arms):
            rows = []
            for q in s.jobs(stage, arms):
                token = q["case"].encode()
                batch.save(folder / "panels" / (q["case"] + ".png"), token)
                rows.append(dict(q, file=q["case"], image_sha256=s.digest(token),
                                 body_sha256=s.digest(q["prompt"] + "/" + q["case"])))
            return sorted(rows, key=lambda q: s.digest("send/" + q["qid"]))

        def fake_reply(args, folder, q, key):
            choice = oracle(q) if confirm and q["arm"] == "DQ" else "UNSURE"
            return dict(request_id=key, answer=choice, text_sha256="mock", utc="mock")

        for confirm in (False, True):
            with tempfile.TemporaryDirectory() as tmp, patch.object(batch, "preflight"), \
                    patch.object(batch, "prepare", fake_design), patch.object(batch, "ask", fake_reply):
                root = Path(tmp)
                args = SimpleNamespace(work=root, port=0)
                batch.seal(root / "report" / "freeze.json", dict(screen_only=False, code={
                    f: s.digest((s.HERE / f).read_bytes()) for f in batch.FILES}))
                batch.run_stage(args, "REPEAT", s.MAIN)
                result = batch.run_stage(args, "SCREEN", s.MAIN)
                nominated = s.next_arms(result)
                if confirm:
                    self.assertEqual(nominated, ("RP", "DQ"))
                    check = batch.run_stage(args, "CHECK", nominated)
                    self.assertTrue(check["DQ"]["passed"])
                    self.assertFalse(check["RP"]["passed"])
                else:
                    self.assertFalse(nominated)
                passed = ["DQ"] if confirm else []
                status = "SYNTHETIC_ONLY" if confirm else "STOP_SCREEN"
                with patch("builtins.print"):
                    batch.finish(root, dict(screen_pass=passed, nominated=nominated, status=status, confirmed=passed))
                path = root / "vlm_parallel_v4_results.zip"
                self.assertEqual(replay.verify(path)["status"], status)
                path.write_bytes(path.read_bytes() + b"x")
                with self.assertRaises(ValueError):
                    replay.verify(path)


if __name__ == "__main__":
    unittest.main()
