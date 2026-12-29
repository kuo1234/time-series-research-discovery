"""Small exhaustive oracle for the fixed-window solver. No experiment inputs."""
from itertools import product
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'night22_plan'))
from legal import File,Edit,slate,trace
import numpy as np
from capacity22 import solve,options
from verify_capacity22 import inspect

class Example:
    def __init__(self,y):
        self.ids=y*np.cumsum(np.diff(y.astype(int),prepend=0)>0)
        self.size=np.bincount(self.ids,minlength=1)
        self.targets=set(np.flatnonzero(y & (self.size[self.ids]==1)))
        self.seen=set()
        self.initial=set()

class Capacity(unittest.TestCase):
    def setUp(self):
        starts=tuple(range(0,305,61))
        self.f=File(305,starts,tuple(a+i for a in starts for i in (4,14,24,34,44)))
        self.empty={a:[] for a in starts}

    def test_joint_not_union(self):
        f=self.f
        y=np.zeros(f.length,bool)
        y[[8,18]]=True
        e=Example(y)
        pool=dict(self.empty)
        pool[0]=[Edit(0,8,14,4),Edit(0,18,14,24)]
        ans=solve(f,e,pool,1)
        for row in ans.values():
            self.assertEqual((row['forced'],row['upper']),(2,1))
        inspect(f,e,pool,1,ans)
        ans['cost']['value']=2
        with self.assertRaises(AssertionError):
            inspect(f,e,pool,1,ans)

    def test_seam_and_protection(self):
        f=self.f
        pool=dict(self.empty)
        pool[0]=[Edit(0,60,44,34)]
        pool[61]=[Edit(61,61,65,75)]
        y=np.zeros(305,bool)
        y[60]=True
        y[4]=True
        y[44:46]=True
        e=Example(y)
        ans=solve(f,e,pool,1)
        self.assertEqual(ans['free']['combinations'],3)
        self.assertEqual(ans['free']['value'],2)
        self.assertEqual(ans['all']['value'],1)
        inspect(f,e,pool,1,ans)

    def test_long_edge(self):
        # P0 still covers the removed point's intervals; the original window loses its edge.
        f=File(305,self.f.starts,self.f.original,(90,))
        y=np.zeros(305,bool)
        y[44:109]=True
        y[8]=True
        pool=dict(self.empty)
        pool[0]=[Edit(0,8,44,4)]
        e=Example(y)
        ans=solve(f,e,pool,1)
        self.assertEqual(ans['free']['value'],1)
        self.assertEqual(ans['long']['value'],0)
        inspect(f,e,pool,1,ans)
        ans['long']=ans['free']
        with self.assertRaises(AssertionError):
            inspect(f,e,pool,1,ans)

    def test_empty_quota_and_tied_scores(self):
        f=File(305,self.f.starts,tuple(61+i*9 for i in range(25)))
        e=Example(np.zeros(305,bool))
        pool={a:[edit for edit,bad,_ in trace(f,a,[0.]*61) if not bad] for a in f.starts}
        ans=solve(f,e,pool)
        self.assertEqual(ans['cost']['choices'][0],1)
        self.assertEqual(ans['cost']['witness'],[[]])
        inspect(f,e,pool,1,ans)

    def test_exhaustive(self):
        rng=np.random.default_rng(22061)
        for it in range(10):
            f=self.f
            y=rng.random(305)<.17
            y[50:77]=True
            if it%2:
                y[101:202]=True
            e=Example(y)
            e.initial=set(e.ids[::13])-{0}
            e.seen={int(e.ids[110])}-{0}
            pool={}
            for a in f.starts:
                candidates=[b for b,bad,_ in trace(f,a,[0.]*61) if not bad]
                pool[a]=[candidates[i] for i in rng.choice(len(candidates),2,replace=False)]
            limit=1+it%2
            ans=solve(f,e,pool,limit)
            inspect(f,e,pool,limit,ans)
            def metrics(pts):
                normal=sum(not y[p] for p in pts)
                hit={e.ids[p] for p in pts}-{0}
                edges={(a,e.ids[p]) for a in f.starts for p in pts if a<=p<a+61 and y[p] and e.size[e.ids[p]]>=61}
                repeats=[25-normal-len(hit-u) for u in (e.seen,set(),e.initial)]
                local=25-normal-sum(len({e.ids[p] for p in pts if a<=p<a+61}-{0}) for a in f.starts)
                return hit,edges,(normal,*repeats,local)
            orig,edges,before=metrics(f.original)
            rows={g:[] for g in ans}
            for parts in product(*(options(f,pool[a],limit) for a in f.starts)):
                pts=slate(f,sum(parts,()),limit=limit)
                if pts is None:
                    continue
                hit,now,cost=metrics(pts)
                for level in rows:
                    if level!='free' and not edges<=now:
                        continue
                    if level not in ('free','long') and not orig<=hit:
                        continue
                    n={'cost':4,'strict':5}.get(level,0)
                    if any(a>b for a,b in zip(cost[:n],before)):
                        continue
                    rows[level].append((e.targets.intersection(pts),cost))
            for key,r in ans.items():
                goals,cost=min(rows[key],key=lambda row:(-len(row[0]),row[1]))
                self.assertEqual((r['value'],tuple(r['cost'])),(len(goals),cost))
                self.assertEqual(r['forced'],len(set.union(*(g for g,_ in rows[key]))))
                self.assertEqual(r['combinations'],len(rows[key]))

if __name__=='__main__':unittest.main()
