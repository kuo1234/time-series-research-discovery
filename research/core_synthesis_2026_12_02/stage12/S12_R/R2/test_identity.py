import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from identity import checked, fingerprint, fused, short, cpu, sha
from engine import diagnose
from provenance import record


class Identity(unittest.TestCase):
    def test_provenance(self):
        info = record("evaluate.py",["B0","G60/mean","G60/max"])
        self.assertEqual(info["entrypoint_sha"],short.sha_file(Path("evaluate.py")))
        self.assertNotEqual(info["entrypoint_sha"],record("primary.py",["B0","G120/mean"])["entrypoint_sha"])
        self.assertTrue(all(p["num_threads"]==1 for p in info["runtime"]["blas"]))
        self.assertEqual(info["parameters"]["nms_min_distance"],120)

    def test_followup(self):
        n = 600
        grid = np.arange(0,n-120+1,30)
        local = np.sin(np.arange(n)*.1).astype("f")
        m = short.fingerprint("toy",120,grid,np.ones(n))
        m.update(T=n,n_views=len(grid),points_sha256=sha(local),usable_ref=1,
                 n_on=len(grid),n_extra=0,system="G120",coverage_test=1.,legal_test_lt3=0)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"toy").mkdir()
            def save(**updates):
                np.savez(root/"toy/G120.npz",points=local,coverage=np.ones(n,bool),
                         meta_json=json.dumps(dict(m,**updates)))
            def load(z):
                return checked(root,"toy","toy",n,240,sha(z),"G120",120,30)
            save()
            cpu.gpu_branch(root,"toy","toy","G120",n)
            with self.assertRaisesRegex(ValueError,"input_sha256"):
                load(np.zeros(n))
            load(np.ones(n))
            for key, value in [("encoder","other"),("train_end",241),("usable_ref",0),
                               ("legal_test_lt3",1),("coverage_test",0.)]:
                save(**{key:value})
                with self.assertRaisesRegex(ValueError,{"legal_test_lt3":"usable_ref","coverage_test":"coverage"}.get(key,key)):
                    load(np.ones(n))

    def test_final(self):
        base = np.linspace(-1,1,600,dtype=np.float32).astype(float)
        local = np.sin(np.arange(600)*.1).astype("f").astype(float)
        for pts,usable,why in [(local,1,""),(np.ones(600),1,"local_prefix"),(local,0,"unusable_reference")]:
            hashes = set()
            for name,signal,reason in fused(base,pts,240,"G120",dict(usable_ref=usable)):
                item = fingerprint(signal,base,sha(pts.astype("f")),reason)
                self.assertEqual(reason,why)
                self.assertEqual(item["signal_sha"] == item["base_points_sha"],bool(why))
                hashes.add(item["signal_sha"])
            self.assertEqual(len(hashes),1 if why else 2)
        local[300] = np.nan
        for _,signal,_ in fused(base,local,240,"G120",dict(usable_ref=1)):
            self.assertEqual(signal[300],cpu.calibrate(base,240)[300])
        self.assertEqual(fingerprint(local,base,"","")["missing"],1)

    def test_suppression(self):
        grid = np.arange(0,421,60)
        means = np.array([9.,8.,1.,2.,3.,4.,7.,6.])
        events = [(240,241),(600,601),(700,701)]
        d = list(diagnose(np.zeros(730),grid,means,[0,360],0,events,[False]*3))
        self.assertEqual([r["status"] for r in d],["nms","budget","uncovered"])
        self.assertEqual((d[0]["rank"],d[0]["blocked_by"]),(2,0))


if __name__ == "__main__":
    unittest.main()
