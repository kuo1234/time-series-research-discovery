"""Exercise the actual real-data NPZ field names without any real examples."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import s,np,check_bank
from archive21 import compute,RealBank

class Archive(unittest.TestCase):
    def test_contract(self):
        rng=np.random.default_rng(2101)
        for n in (1001,120):
            local=n==120
            widths=s.ZOOM if local else s.GLOBAL
            data={}
            bank={}
            for w in widths:
                t=data[f"t{w}"]=s.starts(n,w)
                z={l:rng.random((len(t),15,30),dtype=np.float32) for l in s.LAYERS}
                bank[w]=t,z
                data.update({f"w{w}_l{l}":v for l,v in z.items()})
            if local:
                data.update({f"dup{l}":bank[60][1][l][np.arange(25)%3] for l in s.LAYERS})
            log={"log":{"bank":check_bank(bank,n,local)}}
            view=RealBank(data,local)
            self.assertEqual(set(view),set(data))
            for w in widths:
                for l in s.LAYERS:
                    self.assertIs(view[f"w{w}_{l}"],data[f"w{w}_l{l}"])
            with self.assertRaises(ValueError):
                RealBank(dict(data,w60_4=data["w60_l8"]),local)
            with self.assertRaises(ValueError):
                compute("z1" if local else "global",log,dict(data,w60_l4=data["w60_l8"]))
            actual=compute("z0" if local else "global",log,data)
            curves,masks=s.read(n,bank,local)
            for k,v in dict(curves,**{f"dual{w}":m for w,m in masks.items()}).items():
                self.assertEqual((v.shape,v.dtype,v.tobytes()),
                                 (actual[k].shape,actual[k].dtype,actual[k].tobytes()))

if __name__=="__main__":
    unittest.main()
