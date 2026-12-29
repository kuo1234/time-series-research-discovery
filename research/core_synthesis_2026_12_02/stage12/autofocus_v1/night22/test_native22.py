"""Isolated VP4 receipt tests. No private evaluator, labels, or SSH required."""
import sys,unittest,tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import np,digest,write,load

metrics=['VUS-PR','AP','Standard-F1']
with patch.dict(sys.modules,{'native21':NS(m=None,endpoint=None,native20=None,prev=None,METRICS=metrics)}):
    import native22 as n

class Scoring(unittest.TestCase):
    def setUp(self):
        self.y=np.array([0,0,1,1])
        self.j=np.arange(4,dtype=float)
        self.v=self.j-0.1
        self.x=dict(R22=self.v,R22_WRONG=self.v.copy(),R22_240=self.j.copy())
        self.val=dict.fromkeys(metrics,.5)
        files={k:dict(pins=dict(J14=digest(self.j))) for k in 'ab'}
        parent=NS(host=dict(files=files),vis={k:dict(fields={}) for k in files},repeat={'a'},
                  previous=lambda k:dict(seconds=1),ranks=lambda k:{},
                  previous_curves=lambda k:(self.y,11,dict(J14=self.j)))
        self.b=NS(prev=parent,keys=list(files),base=['J14'],arms=list(self.x),
            items={k:dict(truth='truth'+k,n=4) for k in files},owners={k:[0] for k in files},
            books={'R22':{k:dict(fields={a:digest(x) for a,x in self.x.items()}) for k in files}},
            old_rank=lambda k:dict(values=dict(J14=self.val),errors=dict(J14=0.)),
            ranking=lambda k:self.x,labels=lambda k:(self.y,11),pin='opening',
            audit=dict(environments={'0':'verified'}))

    def test_same_file_and_reverse(self):
        jobs,shared=n.allocation(self.b)
        self.assertEqual([k for k,a,*_ in jobs if a=='R22'],['a','b'])
        self.assertEqual(shared['a'],dict(R22_WRONG='R22',R22_240='J14'))
        self.assertEqual([a for k,a,*_ in jobs if a.startswith('repeat-')],
                         ['repeat-R22_240','repeat-R22_WRONG','repeat-R22','repeat-J14'])
        self.b.books['R22']['a']['fields']['J14']='changed'
        with self.assertRaises(AssertionError):n.allocation(self.b)

    def test_join_and_reject(self):
        jobs,shared=n.allocation(self.b)
        self.override={}
        def receipt(root,k,name,pin,work,truth,h):
            self.assertIn((k,name,h,1),jobs)
            self.assertEqual((truth,pin,work),('truth'+k,'opening','work'))
            r=dict(peer=0,env='verified',metrics=self.val,opt=.5,seconds=1)
            r.update(self.override.get(name,{}))
            return r,name
        ref=NS(score_receipt=receipt,match=lambda r,x,y:self.assertEqual(x.tobytes(),y.tobytes()),
               rank19=NS(validate_metrics=lambda v,opt,*a:[abs(v['VUS-PR']-opt)]))
        basic=NS(basic_metricor=lambda:NS(metric_PointF1=lambda y,z,preds:.5))
        engine=NS(normalized=lambda x:x,cache=NS(basic_metrics=basic),prior=NS(write=write))
        with tempfile.TemporaryDirectory() as tmp,patch.dict(vars(n),dict(
                b=self.b,work=dict(jobs=jobs,shared=shared),workpin='work',m=engine,prev=ref,H=Path(tmp))):
            (Path(tmp)/'rank').mkdir()
            self.override['R22']=dict(peer=1)
            with self.assertRaises(AssertionError):n.reconcile('a')
            self.override.clear()
            self.override['repeat-R22']=dict(metrics=dict(self.val,AP=.5+2e-9))
            with self.assertRaises(AssertionError):n.reconcile('a')
            self.override.clear()
            self.override['repeat-R22']=dict(opt=.5+8e-10)
            self.override['R22']=dict(opt=.5-8e-10)
            with self.assertRaises(AssertionError):n.reconcile('a')
            self.override.clear()
            _,h=n.reconcile('a')
            r=load(Path(tmp)/'rank/a.json',h)
            self.assertEqual(len(r['receipts']),5)
            self.assertEqual(r['data']['shared'],shared['a'])
            self.assertEqual(n.reconcile('a'),('a',h))
            self.b.labels=lambda k:(self.y,10)
            with self.assertRaises(AssertionError):n.reconcile('b')

if __name__=='__main__':unittest.main()
