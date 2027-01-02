import sys,unittest,tempfile,csv
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report22 as r
from report22 import np

class Reporting(unittest.TestCase):
    def test_complete(self):
        groups=np.array(['b','a','b','a'])
        x={a:np.array([.6,.7,.8,.9]) for a in ('J14','M2','R_FLOOR','P21','T21','R22','R22_WRONG')}
        x['R22']=np.array([.6,.71,.82,.87])
        data={f:x for f in r.METRICS}
        tables=defaultdict(list)
        rows=r.ranking(tables,'probe',groups,data,['R22','R22_WRONG'])
        self.assertEqual(len(tables['ranking']),7)
        point=rows['probe','R22','J14','VUS-PR']
        self.assertEqual((point['wins'],point['ties'],point['losses']),(2,1,1))
        self.assertEqual(sum(z['units'] for z in tables['clusters'] if z['arm']=='R22'
                            and z['reference']=='J14' and z['metric']=='AP'),4)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'paired.csv'
            r.save(path,tables['paired'])
            with path.open() as fd:
                self.assertEqual(len(list(csv.DictReader(fd))),len(rows))
            with self.assertRaises(FileExistsError):r.save(path,tables['paired'])
        x['R22']=x['R22'][:-1]
        with self.assertRaises(AssertionError):r.ranking(defaultdict(list),'probe',groups,data,['R22','R22_WRONG'])

    def test_reject_unsafe_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            for k,wrong in enumerate([dict(private='foo'),dict(key='k'),dict(total=np.nan),dict(units=0)]):
                row=dict(r.head('probe','R22','summary',4),**wrong)
                with self.assertRaises(AssertionError):r.save(Path(tmp)/str(k),[row])

    def test_capacity_witness(self):
        proof=dict(value=1,upper=1,forced=2,gap=0,combinations=3,cost=[21,0,0,0,0],
                   status='OPTIMAL',witness=[[],[]],choices=[2,2,1,1,1])
        rows=[dict(capacity={'L3b':{'strict':proof}},paid={'O':dict(single=0)}) for _ in range(4)]
        checks=[dict(checked={'L3b':2}) for _ in rows]
        tables=defaultdict(list)
        r.capacity(tables,rows,checks,[np.array([0,1]),np.array([2,3])])
        result,=tables['capacity']
        self.assertEqual((result['joint'],result['forced'],result['leave_min']),(4,8,2))
        self.assertEqual(result['reachable'],0)
        with self.assertRaises(AssertionError):
            r.capacity(tables,rows,checks,[np.arange(3),np.array([2])])
        proof['gap']=1
        with self.assertRaises(AssertionError):
            r.capacity(tables,rows,checks,[np.arange(4)])

    def test_paid(self):
        arms=['LC1','O','L0',*r.CONTROLS]
        rows=[]
        for i in range(4):
            paid={a:dict(paid=25,windows=5,single=3 if a=='LC1' else 0,normal=20,new=3,
                         repeat_global=2,gain_single=3 if a=='LC1' else 0,lost_single=0,
                         edits=0 if a=='O' else 3) for a in arms}
            guard={a:dict(safe=1,long_edges_lost=0,full_dense_lost=0,union_dense_lost=0) for a in arms}
            rows.append(dict(paid=paid,guard=guard))
        def check():
            t=defaultdict(list)
            g=r.paid(t,'probe',rows,[np.array([i]) for i in range(4)])
            self.assertEqual(len(t['source']),4*len(arms))
            return g
        self.assertTrue(all(check().values()))
        rows[2]['guard']['LC1']['safe']=0
        self.assertFalse(check()['safe'])
        rows[2]['paid']['equal_V']['edits']=1
        with self.assertRaises(AssertionError):check()

if __name__=='__main__':unittest.main()
