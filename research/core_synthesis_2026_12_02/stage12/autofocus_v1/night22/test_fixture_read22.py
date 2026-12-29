import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fixture_read22 import readout,s,np,CROPS,controls

def sample(n):
    z={}
    gen=np.random.default_rng(22)
    parts=[('',n,w) for w in s.GLOBAL]
    if n==1440:
        parts.extend((f'z{a}_',120,w) for a in CROPS for w in (15,30))
    for key,size,w in parts:
        t=z[f'{key}t{w}']=s.starts(size,w)
        x=z[f'{key}energy{w}']=gen.random((1,len(t),15,30),dtype='f')
        z[f'{key}signed{w}']=x-.5
    return z

class Synthetic(unittest.TestCase):
    def test_short(self):
        z=sample(1440)
        d=readout(z,0,1440)
        bank={w:(z[f't{w}'],{l:z[f'energy{w}'][0] for l in s.LAYERS}) for w in s.GLOBAL}
        ref=s.read(1440,bank)[0]
        for a in ('P','T'):
            np.testing.assert_array_equal(d['energy_'+a],ref[a+'21'])
        self.assertFalse(d['signed_penalty_64'].any())
        self.assertEqual(d['signed_z600_both'].shape,(120,))
        with self.assertRaises(KeyError):controls(z,[0],{})
        z['t60'][0]+=1
        with self.assertRaises(AssertionError):readout(z,0,1440)

    def test_stress(self):
        z=sample(11520)
        d=readout(z,0,11520)
        for cap in (8,16,64):
            self.assertEqual(d[f'count60_{cap}'].max(),cap)
            self.assertTrue((d[f'signed_penalty_{cap}']>=0).all())
        z['signed960'][0,0,0,0]=np.nan
        with self.assertRaises(AssertionError):readout(z,0,11520)

if __name__=='__main__':unittest.main()
