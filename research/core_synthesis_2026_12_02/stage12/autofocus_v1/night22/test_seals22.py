import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import read22 as r
from common22 import np,s,digest
from seals22 import verify_rank,verify_decisions,keys
from payment22 import l
from common22 import save,write,load,encode,sha
import window22 as w
import tempfile
from unittest.mock import patch

class Blind(unittest.TestCase):
    def test_roster(self):
        keys(['x','y'],['y','x'])
        for items in (['x','x'],['x'],['z','y']):
            with self.assertRaises(AssertionError):keys(['x','y'],items)

    def test_inconsistent_grid(self):
        n=11007
        gen=np.random.default_rng(57)
        bank={w:(t,gen.normal(size=(len(t),15,30)).astype('f')) for w in s.GLOBAL for t in [s.starts(n,w)]}
        j=gen.random(n)
        curves,aux=r.compute(j,bank,'R22')
        records={k:digest(v) for k,v in curves.items()}
        verify_rank(j,curves,aux,records,'R22')
        for name in ('count240A','third60B','view960A'):
            bad=aux.copy()
            bad[name]=aux[name].copy()
            bad[name].flat[0]=-3
            with self.assertRaises(AssertionError):verify_rank(j,curves,bad,records,'R22')
        bad=dict(curves,R22=np.roll(curves['R22'],1))
        with self.assertRaises(AssertionError):
            verify_rank(j,bad,aux,{k:digest(v) for k,v in bad.items()},'R22')

    def test_quotas(self):
        starts=(0,61,122,183,244)
        f=l.File(305,starts,tuple(a+i for a in starts for i in (4,14,24,34,44)))
        marks=list(f.original)
        d={k:marks for k in ('O','LC1','equal_random')}
        verify_decisions(f,d)
        wrong=sorted(marks[1:]+[70])
        with self.assertRaises(AssertionError):verify_decisions(f,dict(d,LC1=wrong))
        with self.assertRaises(AssertionError):verify_decisions(f,dict(d,equal_random=sorted(marks[1:]+[8])))
        with self.assertRaises(AssertionError):verify_decisions(f,dict(d,LC1=[True,*marks[1:]]))

    def test_window_archive(self):
        with tempfile.TemporaryDirectory() as t:
            h=Path(t)
            for folder in ('geometry','windows','joint_cache/k','W22'):
                (h/folder).mkdir(parents=True)
            starts=[200,0,400,100,300]
            marks=sorted(a+i for a in starts for i in (4,14,24,34,44))
            v=dict(o=dict(starts=starts,marks=marks),case=dict(anchors=[390,70]),ctx=starts+[539])
            d=dict(n=600,signal='s',geometry=write(h/'geometry/k.json',v))
            joint=save(h/'joint_cache/k/maps.npz',{a:np.zeros((5,61)) for a in ('z21','z15')})
            name=digest(encode(['s',480]))
            bank={f't{a}':s.starts(120,a) for a in s.ZOOM}
            gen=np.random.default_rng(1)
            for a in s.ZOOM:
                for j in s.LAYERS:
                    bank[f'w{a}_l{j}']=gen.random((len(bank[f't{a}']),15,30),dtype='f')
            data=save(h/'windows'/(name+'.npz'),bank)
            log=dict(real=25,pad=7,descriptor=[digest(np.concatenate([bank[f'w{a}_l{j}'] for a in s.ZOOM])) for j in s.LAYERS])
            pin=write(h/'windows'/(name+'.json'),dict(log=log,pin='r',job=['k',480],signal='s',out=data))
            with patch.dict(vars(w),dict(idx={'k':d},OLD=h,JOINT=h/'joint_cache',src=h/'windows',root=h/'W22',
                                        joint={'k':dict(maps=joint)},files={name:pin},recipe='r')):
                receipt=w.one('k')
                self.assertEqual(w.one('k'),receipt)
                row=load(h/'W22/k.json',receipt)
                self.assertEqual(row['W22']['marks'],marks)
                self.assertEqual(sha(h/'W22/k.npz'),row['views'])
                with np.load(h/'W22/k.npz',allow_pickle=False) as z:
                    self.assertEqual(z['539'].shape,(2,61))
                w.files[name]='0'*64
                with self.assertRaises(ValueError):w.one('k')

if __name__=='__main__':unittest.main()
