"""CPU-only replay of the shell orchestration and calibration contract."""
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
import metrics as M


class Replay(unittest.TestCase):
    def test_clean(self):
        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            d = Path(tmp)
            (d/'run.sh').write_bytes((root/'run.sh').read_bytes())
            (d/'env.sh').write_text('''py=bash
date(){ :; }
flock(){ :; }
pgrep(){ return 1; }
nvidia-smi(){ :; }
awk(){ :; }
sha256sum(){ :; }
''')
            (d/'test_prefix.py').touch()
            (d/'prefix.py').write_text('touch main_done')
            (d/'calib_fix.py').write_text('test -f main_done && mkdir calib_fix && touch calib_fix/005.npz')
            (d/'metrics.py').write_text('test -f calib_fix/005.npz || exit 3; echo "$1" >>calls')
            subprocess.run(['bash','run.sh'], cwd=d, check=True, stdout=subprocess.DEVNULL)
            self.assertEqual((d/'calls').read_text().split(), ['score','check'])
            self.assertIn("grep -q '^CALIB_GPU_RELEASED'", (root/'run_f2pref.sh').read_text())

    def test_nonzero_constant(self):
        x = np.r_[np.full(1811, 0.123), np.ones(100)]
        self.assertTrue(M.prefix_flags(x,1811)['const_prefix'])
        self.assertFalse(M.K.level_expert(x,1811).any())

    def test_metadata(self):
        sid = next(iter(M.TARGETS))
        base = dict(F1=np.zeros(10), F1_prefix=np.ones(540))
        rec = dict(first=6,calib_points_new=540,calib_points_old=540,F1_recompute_maxdiff=0.)
        data = dict(sid=sid, cut=594, version=M.CALIB_VERSION, positions=np.arange(540),
                    legal_counts=[2,1,0,0,1,2],F1_prefix=np.ones(540),F1_recomputed=np.zeros(10))
        def validate(x):
            return M.validate_file(sid,594,x,base,rec,M.CALIB_VERSION)
        self.assertEqual(validate(data)['max_abs'],0.)
        for key, bad in dict(sid='bad',cut=595,version='old',positions=np.arange(540)+1,
                             legal_counts=[1]*6,F1_recomputed=np.ones(10)*1e-12).items():
            with self.assertRaises(M.CalibrationError):
                validate({**data,key:bad})


if __name__ == '__main__':
    unittest.main()
