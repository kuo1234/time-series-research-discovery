"""Small deterministic software fixtures only. No series data, inference or TSB scores."""
import csv
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import boundary29 as b
import depth29 as g
import field29 as f
import oracle29 as p
import pack29 as z
import points29 as s
import run29 as r


def grid_fixture():
    n=1440
    data={'n':np.array(n)}
    for w in f.WIDTHS:
        for j in range(2):
            a=np.arange(j*(w//2),n-w+1,w)
            data[f'starts{w}_{j}']=a
            data[f'cols{w}_{j}']=np.zeros((len(a),15,30))
    return data


class Field(unittest.TestCase):
    def test_span_cdf(self):
        for size in range(1,10):
            for k in range(1,size+1):
                spans=[x[-1]-x[0]+1 for x in combinations(range(size),k)]
                for h in set(spans):
                    self.assertAlmostEqual(np.exp(-f.confinement(size,k,h)),
                                           sum(t<=h for t in spans)/len(spans))

    def test_same_count(self):
        x=np.zeros((12,15),int)
        x[:3,:]=1
        x[[3,7,11],:]=2
        a=f.one_code(x,np.arange(12))
        self.assertEqual(a[1,0,0],a[1,3,0])
        self.assertGreater(a[0,0,0],a[0,3,0])
        np.testing.assert_equal(a[0],a[3])

    def test_one_frame_one_vote(self):
        a=np.zeros((6,15),int)
        a[0]=1
        z=f.one_code(a,np.arange(6))
        self.assertAlmostEqual(z[1,0,0],np.log(6))
        self.assertEqual(z[2,0,0],0)

    def test_flat(self):
        scores=r.execute('F',grid_fixture())
        np.testing.assert_equal(scores['field'],.5)
        self.assertTrue((scores['count']>0).all())

    def test_invalid(self):
        x=grid_fixture()
        x['starts60_1']-=30
        with self.assertRaises(ValueError):
            r.execute('F',x)
        with self.assertRaises(ValueError):
            r.execute('F',dict(grid_fixture(),labels=[1]))
        with self.assertRaises(ValueError):
            f.Grid(180,60,np.array([0,61]),np.zeros((2,15,30)))

    def test_supported(self):
        x=np.array([9,2,8,2,9,1,3])
        ok=np.ones(len(x),bool)
        ok[1]=False
        y=f.soft_order(x,np.arange(len(x)),ok)
        np.testing.assert_equal(np.sort(y),np.sort(x))
        np.testing.assert_equal(x==9,y==9)
        self.assertEqual(x[1],y[1])
        np.testing.assert_equal(x,f.soft_order(x,x*0,ok))

    def test_blind_cli(self):
        z0=grid_fixture()
        z0['cols60_0'][3,4,:]=2
        with tempfile.TemporaryDirectory() as tmp:
            inp,out=Path(tmp)/'a.npz',Path(tmp)/'b.npz'
            np.savez(inp,**z0)
            r.run('F',inp,out)
            with np.load(out,allow_pickle=False) as q:
                self.assertTrue(np.isfinite(q['F29_DIRECT']).all())
                self.assertGreater(np.ptp(q['F29_DIRECT']),0.)
                x=np.arange(1440)
                y=r.execute('R',dict(WIDE_RX=x,field=q['field'],count=q['count']))
                np.testing.assert_equal(np.sort(y['R29_FIELD']),x)
            with self.assertRaises(FileExistsError):
                r.run('F',inp,out)


class Boundary(unittest.TestCase):
    def test_peaks(self):
        self.assertEqual(b.peaks([0,.9,.9,.4,.7,0],.6).tolist(),[1,4])
        self.assertEqual(b.peaks([np.nan,1.,np.nan],.5).tolist(),[])

    def test_two_phases(self):
        a=(np.array([5,10,18]),np.array([.95,.98,.94]))
        v=(np.array([6,15]),np.array([.98,.91]))
        x,q=b.align(a,v,1)
        self.assertEqual(x.tolist(),[5])
        self.assertEqual(q[5],.95)
        self.assertEqual(b.align(v,a,1)[1],q)

    def test_return(self):
        a=np.zeros((10,15,30))
        a[4:6]=1
        m=b.Means(f.Grid(600,60,np.arange(0,600,60),a))
        self.assertEqual(m.margin(240,360),1)
        self.assertIsNone(m.margin(0,120))
        self.assertIsNone(m.margin(240,242))

    def test_interval(self):
        box=b.Box(12,11,17,60,.9)
        for mode in ('center','edge','mirror'):
            q=b.variant([box],30,mode)[0]
            self.assertTrue(q.right-q.left==6 and q.left<=12<q.right)
        x=np.arange(30)
        y,log=b.local(x,[box,box])
        self.assertEqual(len(log),1)
        np.testing.assert_equal(x,np.sort(y))
        np.testing.assert_equal(x[:9],y[:9])
        np.testing.assert_equal(x[19:],y[19:])

    def test_two_edges_full_path(self):
        views=grid_fixture()
        n=int(views.pop('n'))
        for i in (0,1):
            a=views['starts60_'+str(i)][:,None]+np.arange(15)*4+2
            views['cols60_'+str(i)][(a>=460)&(a<804)]=1
        x=np.arange(n)
        d=dict(views,W_RX=x,anchors=np.array([571]))
        out=r.execute('B',d)
        self.assertEqual(out['boxes'].shape,(1,5))
        t,l,h,w,q=out['boxes'][0]
        self.assertTrue(t==571 and w==60 and abs(l-460)<=2 and abs(h-804)<=2 and q>0)
        a,_,_,e=out['applied_edge'][0]
        y=out['R29_EDGE']
        self.assertTrue(np.any(x!=y))
        np.testing.assert_equal(x,np.sort(y))
        np.testing.assert_equal(x[:a],y[:a])
        np.testing.assert_equal(x[e:],y[e:])
        d['starts60_1']-=30
        with self.assertRaises(ValueError):
            r.execute('B',d)

    def test_shifted_cells(self):
        first=np.arange(20)//4
        second=(np.arange(20)+2)//4
        second[:2]=-1
        k=np.vstack((first,second))
        q=np.array([[.1,.8,.2,.9,.3][i] for i in first])
        v=np.array([[np.nan,.3,.9,.1,.2,.1,.4][i+1] for i in second])
        d=dict(q60=np.vstack((q,v)),key60=k,S=np.arange(20.),u=np.linspace(1.,0.,20))
        out=r.execute('S',d)
        self.assertGreater(len(out['cells_either']),len(out['cells_both']))
        for mode in ('R29_MICRO','MICRO_BOTH','MICRO_U'):
            np.testing.assert_equal(np.sort(out[mode]),d['S'])
            self.assertEqual(out[mode][-1],19.)
        self.assertTrue((out['cells_either'][:,1]-out['cells_either'][:,0]<=2).all())
        with self.assertRaises(ValueError):
            r.execute('S',dict(d,source=1))

    def test_no_edges(self):
        data=grid_fixture()
        x=np.arange(int(data.pop('n')))
        a=r.execute('B',dict(data,W_RX=x,anchors=np.array([4,90])))
        np.testing.assert_equal(x,a['R29_EDGE'])
        self.assertEqual(a['boxes'].shape,(0,5))

    def test_plateau(self):
        keys=np.tile(np.repeat(np.arange(5),4),(2,1))
        q=np.tile(np.repeat([.1,.8,.2,.9,.3],4),(2,1))
        x=np.arange(20.)/21
        data=s.cells(q,keys,x)
        self.assertEqual([z[2] for z in data],[15,7])
        base=x[::-1].copy()
        y,swaps=s.micro(base,data)
        self.assertEqual(len(swaps),2)
        np.testing.assert_equal(np.sort(y),np.sort(base))
        np.testing.assert_equal(y[0],base[0])
        self.assertEqual(s.cells(np.full_like(q,np.nan),np.full_like(keys,-1),x),[])
        keys[:,10]=0
        with self.assertRaises(ValueError):
            s.cells(q,keys,x)

    def test_depth(self):
        u=np.ones((1,15,15,896),dtype=np.float32)
        a=g.read_layers(dict.fromkeys(g.LAYERS,u),dict.fromkeys(g.LAYERS,u[0]))
        self.assertEqual(a['turn8'].shape,(1,15))
        np.testing.assert_equal(a['turn12'],0)
        np.testing.assert_equal(g.calibrated(np.zeros((4,15))),.5)

    def test_oracle(self):
        y=[0,1,1,1,0,0,0,0,0]
        args=(y,[1,3,6],[1,3,6],[2,4,7],[.9,.8,.7])
        c=p.cohort(*args,one=True)
        self.assertEqual(len(c),1)
        self.assertEqual(len(p.cohort(*args,keep_false=True)),3)
        self.assertEqual(len(p.cohort(*args)),2)
        sizes=[]
        for arm in ('00','10','01','11'):
            out,cover=p.paint(np.zeros(len(y)),c,arm)
            sizes.append(int(cover.sum()))
            np.testing.assert_equal(cover>0,out>0)
        self.assertEqual(sizes,[3,2,4,3])
        m,n,i=p.attribution(1,2,3,5)
        self.assertEqual((m+n,i),(4,1))


class Transport(unittest.TestCase):
    def setUp(self):
        data=dict.fromkeys(z.TEXT,b'software fixture')
        data['manifest.json']=json.dumps(dict(line='night29',deployment=False,exposed=True,
            privacy_reviewed=True,zero_shot=True,family=z.MAIN)).encode()
        data['locks.json']=b'{"fixture":true}'
        for table,heads in z.TABLE.items():
            file=StringIO()
            writer=csv.DictWriter(file,z.BASE+heads.split())
            writer.writeheader()
            for arm in sorted(z.MAIN if table in ('ranking','paired') else
                              z.JOBS if table=='jobs' else ['sample']):
                row=dict.fromkeys(heads.split(),'0')
                row.update(version='29.1',job=arm if table=='jobs' else 'E29',
                           panel='All870',arm=arm,scope='primary',cell='floor',protocol='META',
                           expected=870,units=870,missing=0,status='OK',reason='')
                if table in ('ranking','paired'):
                    row.update(protocol='NATIVE',base=z.MAIN[arm])
                if table=='paired':
                    row.update(p=1.,exceed=10000,holm4=1.)
                if table=='oracle':
                    row.update(protocol='LABEL_DIAGNOSTIC',domain='all',metric='vus')
                if table in ('boundary','events'):
                    row.update(band='61+')
                if table=='gpu':
                    row.update(scheduled=3,completed=3,reused=1,fresh=2)
                writer.writerow(row)
            data[table+'.csv']=file.getvalue().encode()
        self.data=data

    def test_zip(self):
        self.assertEqual(z.MAIN,r.PRIMARY)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'stage'
            root.mkdir()
            for name,item in self.data.items():
                (root/name).write_bytes(item)
            path=z.build(root,Path(tmp)/'dist')
            z.verify(path)
            path.with_suffix('.zip.sha256').write_text('changed')
            with self.assertRaises(ValueError):
                z.verify(path)

    def test_missing_primary(self):
        data=self.data.copy()
        for name in ('ranking.csv','paired.csv'):
            rows=list(csv.DictReader(StringIO(data[name].decode())))
            first=rows[0]
            first.update(status='NOT_RUN',units='0',missing='870',reason='fixture')
            stream=StringIO()
            writer=csv.DictWriter(stream,fieldnames=list(first))
            writer.writeheader()
            writer.writerows(rows)
            data[name]=stream.getvalue().encode()
        z.check(data)
        with self.assertRaises(ValueError):
            z.check(dict(data,**{'ranking.csv':self.data['ranking.csv']}))

    def test_reject(self):
        z.check(self.data)
        for name,old,new in [('oracle',b'LABEL_DIAGNOSTIC',b'BLIND'),
                             ('paired',b'10000',b'5000'),
                             ('ranking',b'F29_DIRECT',b'R29_EDGE'),
                             ('gpu',b'3,3,1,2',b'3,3,1,1'),
                             ('boundary',b'61+,0,0,0',b'61+,1,0,0')]:
            key=name+'.csv'
            with self.assertRaises(ValueError):
                z.check({**self.data,key:self.data[key].replace(old,new)})
        with self.assertRaises(ValueError):
            z.check(dict(self.data,private=b'secret'))


if __name__=='__main__':
    unittest.main()
