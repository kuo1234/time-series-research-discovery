from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from payment22 import l,proposals,choose,np
from test_capacity22 import Example
import location22 as loc

class Location(unittest.TestCase):
    def setUp(self):
        starts=tuple(range(0,305,61))
        self.f=f=l.File(305,starts,tuple(a+i for a in starts for i in (4,14,24,34,44)))
        self.z=z={k:np.zeros((5,61)) for k in ('z21','z15')}
        z['z21'][0,[18,8,28]]=[1,3,2]
        z['z15'][0,[18,8]]=[3,1]
        rows={}
        for i,a in enumerate(starts):
            v,u=z['z21'][i].tolist(),z['z15'][i].tolist()
            rows[a]=proposals(f,a,v,u,v,u,'k')
        arms={name:list(choose(f,rows,name)) for name in rows[0]['offer']}
        rows[0]['all']['active']=rows[0]['all']['fixed']
        self.pay=dict(arms=arms,windows={
            str(a):{field:{key:[list(vars(edit).values()) for edit in group]
                           for key,group in row[field].items()} for field in ('offer','approve','all')}
            for a,row in rows.items()})

    def test_capacity_chain(self):
        pools=loc.pools(self.f,self.pay,self.z)
        self.assertEqual(len(pools['fixed'][0]),2)
        self.assertGreater(len(pools['L3b'][0]),2)
        self.assertEqual(len(pools['paid_subset'][0]),1)
        y=np.zeros(305,bool)
        y[[4,8,18]]=True
        e=Example(y)
        results=loc.bounds(self.f,e,pools)
        self.assertEqual(results['L3b']['strict']['value'],2)
        self.assertEqual(results['fixed']['strict']['value'],1)
        self.assertEqual(results['fixed']['free']['forced'],3)
        self.assertEqual(results['paid_subset']['free']['value'],1)
        reasons=loc.reasons(self.f,e,self.z,pools)
        self.assertEqual(sum(reasons['pair'].values()),1525)
        self.assertEqual(sum(reasons['point'].values()),305)
        self.assertEqual(reasons['miss']['paid'],1)
        flow=loc.opportunities(e,self.f,self.pay,pools)
        self.assertEqual((flow['LC1']['offered'],flow['LC1']['paid']),(2,1))
        self.assertEqual(flow['L3a']['missed_targets'],1)
        self.pay['windows']['0']['all']['active'].pop()
        with self.assertRaises(AssertionError):loc.pools(self.f,self.pay,self.z)

    def test_net_gain_hides_loss(self):
        f=self.f
        y=np.zeros(305,bool)
        y[[4,8,14,75]]=True
        e=Example(y)
        e.initial={int(e.ids[4])}
        groups={'connected':[{int(e.ids[i]) for i in (4,14)}]}
        old=dict(starts=list(f.starts),marks=list(f.original))
        new=dict(old,marks=sorted(set(f.original)-{4}|{8}))
        v=loc.guard(e,old,new,groups)
        self.assertEqual(v['exact_gain'],v['exact_loss'])
        self.assertEqual(v['union_lost'],0)
        self.assertEqual(v['full_dense_lost'],1)
        self.assertEqual(v['safe'],0)
        self.assertEqual(loc.guard(e,old,old,groups)['safe'],1)

if __name__=='__main__':unittest.main()
