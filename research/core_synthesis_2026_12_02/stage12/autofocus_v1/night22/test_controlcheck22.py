import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from controlcheck22 import np,s,digest,phase_check,TAGS

class Check(unittest.TestCase):
    def test_paired_frame(self):
        rng=np.random.default_rng(78)
        n=1440
        z,bank,logs={},{},{}
        for w in s.GLOBAL:
            axis=bank[f't{w}']=s.starts(n,w)
            t=z[f't{w}']=axis[sorted({0,len(axis)//2,len(axis)-1})]
            desc=[]
            for l in s.LAYERS:
                for tag in TAGS:
                    v=rng.random((len(t),15,30),dtype='f')
                    if tag.endswith('dup'):
                        v=z[tag.replace('dup','base')+f'{w}_{l}'].copy()
                    z[tag+f'{w}_{l}']=v
                desc.append(digest(np.concatenate([z[tag+f'{w}_{l}'] for tag in TAGS])))
            e=bank[f'energy{w}']=rng.random((len(axis),15,30),dtype='f')
            e[np.searchsorted(axis,t)]=z[f'axis_base{w}_4']
            logs[str(w)]=dict(axis=digest(t),real=8*len(t),pad=32-8*len(t),max_abs=0.,
                              image='1'*64,token=['0'*64]*3,descriptor=desc)
        self.assertEqual(phase_check(n,z,bank,logs)['frames'],8)
        z['plain_dup240_4'][0,0,0]+=1
        with self.assertRaises(AssertionError):phase_check(n,z,bank,logs)
        z['plain_dup240_4']=z['plain_base240_4'].copy()
        logs['60']['descriptor'].reverse()
        with self.assertRaises(AssertionError):phase_check(n,z,bank,logs)

if __name__=='__main__':unittest.main()
