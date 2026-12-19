"""Offline regression: launch gate, retry, then cache the successful result."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import sys

with tempfile.TemporaryDirectory() as tmp:
    base = Path(__file__).resolve().parent
    for name in ("a1_worker.py", "A1/order.csv"):
        shutil.copy(base/name, tmp)
    sys.path.insert(0, tmp)
    import a1_worker as w
    import a1_queue as q
    sys.path.pop(0)


class GateTest(unittest.TestCase):
    def test_release_only_rejected_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"B1"
            (folder/"inputs").mkdir(parents=True)
            done, sid = w.IDS[:2]
            sha = w.digest(b"x")
            (folder/"ready.json").write_text(json.dumps({done:sha, sid:sha}))
            (folder/"inputs"/(sid+".npz")).write_bytes(b"x")
            prior = folder/"shards"/done
            prior.mkdir(parents=True)
            (prior/"done").write_bytes(b"prior")
            response = json.dumps(dict(host="kuo", code=1, sha=sha, gate=w.SHARE))
            with patch.multiple(q, ROOT=root, STOP=root/"STOP"), \
                    patch.object(q, "fetch_result", return_value=response), \
                    patch.object(q, "pause", side_effect=SystemExit):
                with self.assertRaises(SystemExit):
                    q.worker("kuo")
                self.assertEqual(q.claim("lab")[1], sid)
                self.assertEqual((prior/"done").read_bytes(), b"prior")

    def test_retry(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(w, "HERE", Path(tmp)):
            sid = w.IDS[0]
            job = w.HERE/"jobs"/sid
            (job/"input").mkdir(parents=True)
            (job/"input"/(sid+".npz")).write_bytes(b"x")
            sha = w.digest(b"x")
            script = w.HERE/"a1_job.sh"
            script.write_text("""mkdir "$(dirname "$0")/jobs/$2/output" || exit 2
echo '  File "/x/encode_s7_tokens.py", line 159, in assert_runtime_gate'
echo 'RuntimeError: host available memory 17 GiB is below 20 GiB'
exit 1
""")
            w.run("lab2", sid, sha)
            status = json.loads((job/"status").read_text())
            self.assertTrue(q.retry_gate(status, "lab2", sha))
            for change in ({"sha":"bad"}, {"host":"lab"}, {"gate":"scoring failed"}, {"code":2}):
                with self.assertRaises(ValueError):
                    q.retry_gate({**status, **change}, "lab2", sha)
            (job/"output"/"partial").touch()
            self.assertIsNone(w.resource_gate(job))
            (job/"output"/"partial").unlink()
            script.write_text('mkdir "$(dirname "$0")/jobs/$2/output"\n')
            w.run("lab2", sid, sha)
            w.run("lab2", sid, sha)
            self.assertEqual(json.loads((job/"status").read_text())["code"], 0)
