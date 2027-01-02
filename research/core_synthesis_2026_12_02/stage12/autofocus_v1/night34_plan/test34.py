import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np

from common34 import read,write,digest,top,masks,runs
from multiscale import scan
from diag34 import geometry,trace
from pulse34 import nominate,separate,strata,peaks,SHORT
from eval34 import evaluate
from dispatch34 import decide,ready
from context34 import dwell,requests,refine,supported_pairs
from guard34 import same
from overlay34 import overlay


def fixture(n=3600):
    rng=np.random.default_rng(34)
    d=dict(n=np.int64(n))
    for j in (0,1):
        d[f'phase{j}']=rng.random((3,max(0,(n-j*120)//240),15,30),dtype=np.float32)
    pulse=np.zeros(n)
    for i in (176,432,712,1040):
        pulse[i:i+8]=1
    base=dict(res=rng.random(n),j14=rng.random(n),pulse=pulse)
    for k in ('res','j14'):
        base[k][pulse>0]=0.
    return base,d


def metrics(points,hit):
    return dict(points=points,single=hit,short=hit,normal=points-hit,
                outside_normal=points-hit,runs=int(points>0))


def receipt():
    data=dict(scope='U350',root='a'*64,trunk_intact=True,coordinates_ok=True,branches={})
    for branch in ('S','P','Z'):
        rows=[]
        for i in range(350):
            if branch=='S':
                r={k:metrics(8,int(k=='DOT' and i<174)) for k in SHORT}
                r['funnel']={k:metrics(8,int(i<174)) for k in ('raw','whole','interior')}
                r['CENTER']=metrics(1,0)
            elif branch=='P':
                r=dict(raw=metrics(8,int(i<174)),matched=metrics(8,int(i<174)),
                       controls=[metrics(8,0)]*32)
            else:
                r=dict(CENTER=metrics(1,0),W90=metrics(1,int(i<174)),MIRROR=metrics(1,0),
                       lost_long=0,lost_medium=0)
            rows.append(dict(slot=i,source=i%23,result=r))
        data['branches'][branch]=dict(verified=True,rows=rows,inputs=768)
    return data


class Test34(unittest.TestCase):
    def test_geo_uses_true_coordinates(self):
        x=np.arange(609,dtype=float)
        r=geometry(x)
        self.assertEqual(r['GEO'][0],7.5)
        self.assertEqual(r['GEO'][120],(119.5+127.5)/2)
        self.assertEqual(r['GEO_MAX'][120],(127+135)/2)
        self.assertEqual(r['coverage'][479],2)
        self.assertEqual(r['coverage'][480],1)
        self.assertFalse(r['coverage'][600:].any())
        self.assertFalse(r['GEO'][600:].any())

    def test_trace(self):
        _,d=fixture(1023)
        r=trace(d)
        np.testing.assert_array_equal(r['STATE_JOINT'],scan(d,'STATE')['score'])
        np.testing.assert_array_equal(r['coverage'],geometry(np.ones(1023))['coverage'])
        self.assertTrue(all(np.isfinite(v).all() for k,v in r.items() if k!='parent'))

    def test_floor_early(self):
        np.testing.assert_array_equal(np.flatnonzero(top(np.ones(306))),[0,1,2])

    def test_controls(self):
        b,_=fixture(20000)
        r=nominate(b)
        a,j,p=masks(b)
        sid=strata(len(p),peaks(b['res'],a)+peaks(b['j14'],j))
        self.assertGreater(len(r['matched']),0)
        np.testing.assert_array_equal(r['raw'],runs(p&~(a|j)))
        np.testing.assert_array_equal(nominate(b)['controls'],r['controls'])
        for group in r['controls'].T:
            v=np.zeros(len(p),bool)
            for (l,h),z in zip(r['matched'],group):
                half=(h-l-1)//2
                self.assertNotEqual(l,z)
                self.assertEqual((l%8,sid[l+half]),(z%8,sid[z+half]))
                v[z:z+h-l]=True
            self.assertFalse((v&(a|j)).any())
            self.assertEqual(len(runs(v)),len(group))

    def test_missing_opportunity(self):
        b,d=fixture(100)
        r=separate(b,d)
        self.assertEqual(len(r['DOT']),0)
        self.assertEqual(requests(r).shape,(0,2))
        self.assertEqual(nominate(b)['controls'].shape,(0,32))

    def test_row_agreement(self):
        b,d=fixture()
        for j in (0,1):
            x=d[f'phase{j}']
            x.fill(0)
            for pos,row,val in [(176,0,2.),(432,1+j,3.)]:
                u=pos-120*j
                x[:,u//240,(u%240)//16,row]=val
        s=separate(b,d)
        self.assertEqual(s['DOT'][0],176)
        self.assertEqual(s['MAG'][0],432)
        self.assertTrue(all(len(s[k])==len(s['DOT']) for k in SHORT))
        self.assertEqual(digest(b),s['parent'])

    def test_held_event_not_recounted(self):
        b,d=fixture()
        s=separate(b,d)
        y=np.ones(len(b['res']),dtype=int)
        m=evaluate(b,dict(y=y,alarm=y),s,'separate')
        self.assertEqual(m['DOT']['long'],0)
        self.assertEqual(m['DOT']['normal'],0)
        with self.assertRaises(ValueError):
            evaluate(dict(b,res=b['res']+1),dict(y=y,alarm=y),s,'separate')

    def test_no_replacement(self):
        b,d=fixture()
        n=len(b['res'])
        x=dict(res=b['res'],j14=b['j14'],m2=np.zeros(n,bool),locks=np.zeros(n,bool),
               boxes=np.empty((0,2),int),primary=np.zeros(0),secondary=np.zeros(0),o=np.zeros(1))
        self.assertEqual(same(x,dict(x)),digest(x))
        with self.assertRaises(ValueError):
            same(x,dict(x,res=x['res'].astype(np.float32)))
        s=separate(b,d)
        x['m2'][s['DOT'][0]:s['DOT'][0]+8]=True
        r=overlay(x,s)
        self.assertEqual(r['hints'][0,0,2],1)
        self.assertEqual(r['hints'][0,1,2],-1)

    def test_w90(self):
        b,d=fixture()
        s=separate(b,d)
        a=requests(s)
        self.assertTrue((a[:,1]-a[:,0]==3).all())
        packet=dict(parent=np.array(digest(s)),starts=a,views=np.zeros((len(a),2,3,15,30)))
        r=refine(s,packet)
        np.testing.assert_array_equal(r['CENTER'],r['W90'])
        with self.assertRaises(ValueError):
            refine(s,dict(packet,starts=a+1))

    def test_triplets(self):
        n=180
        v=np.eye(900)[np.arange(n)%3]
        v[2::12]=np.eye(900)[4]
        data=dict(cuts=np.arange(n+1)*3,mean=v)
        r=dwell(data)
        for i,group in zip(r['segment'],r['refs']):
            for ix in group:
                if ix[0]>=0:
                    self.assertTrue((abs(i-ix)>=3).all() and (np.diff(ix)>=3).all())
        self.assertTrue(np.isfinite(r['tails'][:,3]).any())
        y=np.zeros(n*240,int)
        self.assertEqual(supported_pairs(data,r,y.astype(float),y).shape,(0,2))

    def test_gate(self):
        data=receipt()
        permits,_=decide(data,data['root'])
        self.assertTrue(all(permits[k] for k in ('P','S','BUY','Z')))
        self.assertFalse(permits['T'])
        data['branches']['S']['rows'][1]['result']['DOT']['points']=7
        permits,_=decide(data,data['root'])
        self.assertTrue(permits['P'])
        self.assertFalse(any(permits[k] for k in ('S','BUY','Z')))
        data['trunk_intact']=False
        with self.assertRaises(ValueError):
            decide(data,data['root'])

    def test_closed_ceiling(self):
        data=receipt()
        for r in data['branches']['S']['rows']:
            r['result']['CENTER']=metrics(1,r['result']['DOT']['single'])
        flags,_=decide(data,data['root'])
        self.assertTrue(flags['S'])
        self.assertFalse(flags['BUY'] or flags['Z'])

    def test_pending(self):
        data=receipt()
        done=['B34','S34','L34','ES34','GS']
        del data['branches']['S']
        self.assertEqual(ready(done,*decide(data,data['root']))['ZU'],'WAIT_RECEIPT')
        data['branches']['S']=dict(verified=True,state='INCOMPLETE',reason='missing views')
        self.assertEqual(ready(done,*decide(data,data['root']))['ZU'],'NOT_RUN')

    def test_seat_audit(self):
        b,d=fixture()
        s=separate(b,d)
        y=np.zeros(3600,bool)
        y[s['DOT']]=True
        t=dict(y=y,alarm=y)
        m=evaluate(b,t,s,'separate')
        self.assertEqual(m['DOT']['new_alarm_short'],0)
        self.assertEqual(m['funnel']['interior']['single'],len(s['DOT']))
        with self.assertRaises(ValueError):
            evaluate(b,t,dict(s,pool=s['pool'][:-1]),'separate')
        r=nominate(b)
        evaluate(b,t,r,'nominate')
        r['controls'][0,0]=r['matched'][0,0]
        with self.assertRaises(ValueError):
            evaluate(b,t,r,'nominate')

    def test_dispatch(self):
        for i in range(16):
            flags=dict(P=bool(i&1),S=bool(i&2),T=bool(i&4),BUY=bool(i&8 and i&2),Z=False)
            done={}
            while 'F34' not in done:
                next_jobs=ready(list(done),flags)
                self.assertTrue(next_jobs)
                done.update(next_jobs)
            self.assertEqual(len(done),34)
            self.assertEqual(done['VR']=='READY',flags['P'] or flags['S'])
            self.assertEqual(done['ZU']=='READY',flags['BUY'])
            self.assertEqual(done['ZR'],'NOT_RUN')
        self.assertEqual(ready(['B34','S34','L34','ES34','GS'])['ZU'],'WAIT_RECEIPT')

    def test_pairing(self):
        from paired34 import paired,holm
        r=paired([1,1,1,-1],[0,0,0,1])
        self.assertEqual(r['file']['value'],.5)
        self.assertEqual(r['equal']['value'],0.)
        np.testing.assert_allclose(holm([.05,1,.01,.04]),[.12,1,.04,.12])

    def test_tokens(self):
        from context34 import token_confirmation
        v=dict(cuts=np.arange(8)*3,mean=np.ones((7,900)))
        t=dict(cuts=v['cuts'],mean=v['mean'][:,:896])
        self.assertFalse(np.isfinite(token_confirmation(v,t)['tails']).any())
        with self.assertRaises(ValueError):
            token_confirmation(v,dict(t,cuts=t['cuts']+1))

    def test_zoom_expansion(self):
        flags,_=decide(receipt(),'a'*64)
        done={}
        while 'F34' not in done:
            done.update(ready(list(done),flags))
        self.assertEqual(done['ZR'],'READY')

    def test_npz(self):
        b,_=fixture()
        with TemporaryDirectory() as d:
            p=Path(d)/'base.npz'
            write(p,dict(b,y=np.zeros(3600)))
            with self.assertRaises(ValueError):
                read(p,'res j14 pulse')
            with self.assertRaises(FileExistsError):
                write(p,b)
