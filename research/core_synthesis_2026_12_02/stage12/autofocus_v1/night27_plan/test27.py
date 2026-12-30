"""Small, constructed interface tests. No project data, renderer, model or official metric."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

import core27 as c
import patches27 as v
import swap27 as s
import audit27 as e
import pack27 as p


class Blind(unittest.TestCase):
    def test_cutoffs(self):
        self.assertEqual([c.top(np.ones(199),u).sum() for u in c.SIX],[1,2,1,2,1,4])
        self.assertEqual(c.top(np.ones(99)).sum(),0)
        self.assertEqual(c.four(np.ones(199)).all(0).sum(),0)
        np.testing.assert_equal(c.mid([1,1,1]),[.5,.5,.5])

    def test_projection(self):
        j = np.arange(200.)
        wide = -j
        wide[1] = 0
        z,a = c.projection(wide,j,j,j)
        self.assertTrue(a["cap_conflict"])
        self.assertTrue(c.locked(j,z["OUT"]))
        self.assertGreater(z["SPLIT"][1],z["SPLIT"][0])
        with self.assertRaises(ValueError):
            c.projection(wide,wide,j,j)

    def test_route(self):
        x = np.zeros(200)
        x[[50,150]] = [3,2]
        tracks = {k:x for k in ["W_RX","RX","RMS","MORPH","S","RES"]}
        y = np.zeros((2,200))
        key = np.tile(np.arange(200)//32,(2,1))
        self.assertEqual(c.route(tracks,(y,key),(y,key))[0],"S")
        y[:,16:80] = .75
        self.assertEqual(c.route(tracks,(y,key),(y,key))[0],"RX")
        self.assertEqual(c.route(tracks,(y,key),(y,key),"binary")[0],"RES")
        y[:,150] = np.nan
        key[:,150] = -1
        self.assertEqual(c.route(tracks,(y,key),(y,key))[0],"RES")
        y[:] = np.nan
        key[:] = -1
        self.assertEqual(c.route(tracks,(y,key),(y,key))[0],"W_RX")
        with self.assertRaises(ValueError):
            c.route(tracks,(y,key+1),(y,key))

    def test_footprint(self):
        lo = np.arange(140)*2
        hi = lo+5
        for i,refs in enumerate(v.neighbors(lo,hi)):
            r = refs[refs>=0]
            self.assertTrue(((hi[r]<=lo[i])|(hi[i]<=lo[r])).all())
            self.assertEqual(len(set(r)),96)
        t = v._triple(np.arange(9.),np.arange(9),lo,hi)
        self.assertEqual(t,[0,3,6])

    def test_grid(self):
        z = np.ones((8,15,15))
        z[2,:,:] += 1
        obj = v.Grid(480,60,np.arange(8)*60,z)
        ok,vals,l,r = obj.describe(np.array([90,120,360]),120)
        self.assertEqual(ok.tolist(),[True,True,False])
        self.assertEqual((l[0],r[0]),(60,240))
        self.assertAlmostEqual(np.linalg.norm(vals[0]),1)
        np.testing.assert_equal(vals[0,0],0)
        np.testing.assert_equal(vals[0,3],0)
        with self.assertRaises(ValueError):
            v.Grid(480,60,np.arange(8)*61,z)

    def test_scan(self):
        # Tiny hand-specified column fixture solely for control-flow and dimensions.
        views = {}
        for w in (60,240):
            for phase in (0,1):
                starts = np.arange(phase*w//2,4801-w,w)
                y = np.ones((len(starts),15,15))
                y[:,:,0] = np.arange(len(starts))[:,None]+1
                y[1::2,:,1] = 4
                views[w,phase] = v.Grid(4800,w,starts,y)
        q,m = v.scan(views,120)
        self.assertTrue(m["sampled"]>0)
        self.assertEqual(len(q),5)
        self.assertTrue(all(len(u)>0 for u in q.values()))
        self.assertTrue(len(v.pick(q["joint"]))<=4)
        views[240,0] = v.Grid(4800,240,[],np.empty((0,15,15)))
        self.assertEqual(v.scan(views,120)[1]["complete"],0)

    def test_b(self):
        x = np.arange(400.)
        q = v.Segment(280,120,.99,(.1,0.,0.,0.))
        z,log,back = v.interior(x,[q])
        self.assertTrue(c.locked(x,z) and not back)
        self.assertEqual(list(map(len,log)),[0,3])
        self.assertFalse(np.array_equal(z,x))
        np.testing.assert_equal(v.interior(x,[q],caps=(0,0))[0],x)
        self.assertEqual(v.pick([q,q]),[q])
        self.assertTrue(v.match([q],[q],x,"random")[1])
        self.assertFalse(v.match([], [q],x,"baseline")[1])

    def test_a(self):
        x = np.arange(400.)
        empty = np.zeros(400,bool)
        q = v.Segment(0,120,.99,(.1,0.,0.,0.))
        z,log = v.discover(x,x,empty,empty,[q])
        self.assertEqual(log,[(29,396,"paid")])
        self.assertTrue(c.top(z)[29] and not c.top(z)[396])
        np.testing.assert_equal(np.sort(z),x)
        np.testing.assert_equal(v.discover(x,x,empty,~empty,[q])[0],x)
        np.testing.assert_equal(v.discover(x,x,~empty,empty,[q])[0],x)

    def test_enclave_subsets(self):
        x = np.arange(400.)
        m = np.zeros(400,bool)
        r = list(e.action_subsets(x,m,m,[1,11,21,31]))
        self.assertEqual(len(r),16)
        np.testing.assert_equal(r[0][1],x)
        self.assertTrue(c.top(r[15][1])[1])
        with self.assertRaises(ValueError):
            list(e.action_subsets(x,m,m,[1,2,3,4,5]))

    def test_edge(self):
        x = np.arange(600.)
        m = np.zeros(600,bool)
        m[594] = True
        self.assertEqual(s.donors(x,x,m,~m,True).size,0)
        self.assertEqual(s.donors(x,x,m,m,True).size,0)
        self.assertEqual(s.donors(x,x,m,m,False).tolist(),[595])
        with self.assertRaises(ValueError):
            s.score_swaps(x,m,m,[1,1])

    def test_attrition(self):
        x = np.arange(400.)
        m = np.zeros(400,bool)
        m[0] = True
        a,paid,steps = s.exchange(c.top(x),m,[0,1,2,3],[396,397],1)
        self.assertEqual([k for i,k in steps],["locked","paid","trimmed","exhausted"])
        self.assertEqual(len(paid),1)
        self.assertEqual(a.sum(),4)
        self.assertEqual(e.trace_singles([1,0,1,0],steps)["trimmed"],1)
        self.assertEqual(s.exchange(c.top(x),m,[2],[])[2][0][1],"no_donor")

    def test_matched(self):
        x = np.arange(400.)
        fixed = np.zeros(400,bool)
        fixed[0] = True
        a = {(w,k):[1,2] for w in (15,30,60) for k in ("image","old","shift")}
        a[60,"shift"] = [0,2]
        r = s.zoom_replay(x,x,fixed,a)
        self.assertEqual({len(v[1]) for v in r["all_nine"].values()},{1})
        self.assertEqual(r["same_centers"][15,"image"][1],[(396,2)])
        self.assertEqual(s.zoom_votes([1,2],[0,2],400)[1].tolist(),[False,True])

    def test_payment(self):
        x = np.arange(400.)
        m = np.zeros(400,bool)
        z,b,null = s.factorial(x,x,m,m,[30,100],np.array([False,True]))
        self.assertEqual(len(z),4)
        self.assertEqual({len(v[1]) for v in [*b.values(),*null.values()]},{1})
        self.assertEqual(s.regions([x]*4,x)[0].tolist(),[399])

    def test_gross(self):
        y = np.zeros(100,int)
        y[[0,2,3]] = 1
        y[20:81] = 1
        a,b = np.zeros((2,100),bool)
        a[[0,2,21,22]],b[[3,21,6,7]] = True,True
        z = e.ledger(y,a,b)
        self.assertEqual((z["dense_lost"],z["decline"],z["1"]["lost"]),(1,1,1))
        self.assertEqual(list(e.best_bands(y,-np.arange(100)))[0],("1",0,1))

    def test_stats(self):
        x = np.arange(16.)[:,None]*np.ones((1,3))
        np.testing.assert_allclose(e.causes(x)[0][:,0],[1,2,4,8])
        with self.assertRaises(ValueError):
            e.causes(x[1:])
        self.assertEqual(e.holm(dict(A27=.01,B27=.04,R27=1))["B27"],.08)
        self.assertIsNone(e.paired([0,0],[1,1])["drop2"])


class Adapter(unittest.TestCase):
    def test_sealed_inputs(self):
        import run27
        x = np.arange(400.)
        m = np.zeros(400,bool)
        q = np.zeros((2,400))
        k = np.zeros((2,400),int)
        data = {s:x for s in ("W_RX","J14","RMS","MORPH","RX","RES","S","CROSS","HALF_SET","HALF_WIDE")}
        data.update(fixed=m,parents=m,historical_lock=m,q240=q,q960=q,key240=k,key960=k)
        for w in (15,30,60):
            for arm in ("image","shift","old"):
                data[f"z{w}_{arm}"] = np.array([0,70])
        for w in (60,240,960):
            for a in (0,1):
                data[f"start{w}_{a}"] = np.empty(0,int)
                data[f"l4_{w}_{a}"] = np.empty((0,15,15))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"in.npz"
            for task in run27.TASKS:
                dst = Path(tmp)/(task+".npz")
                np.savez(src,**{key:data[key] for key in run27.inputs(task)})
                run27.run(task,src,dst)
                with np.load(dst,allow_pickle=False) as res:
                    self.assertTrue(json.loads(res["private_log"].tobytes()))
                    for name in res.files:
                        if name!="private_log":
                            self.assertEqual(res[name].shape,(400,))
            np.savez(src,labels=x)
            with self.assertRaises(ValueError):
                run27.run("R27",src,dst)

    def test_cutoff_fallback(self):
        x = np.zeros(400)
        x[:3] = [4,3,2]
        z = np.zeros(400,bool)
        out,log = s.score_swaps(x,z,z,[110])
        np.testing.assert_equal(out,x)
        self.assertEqual(log[0][-1],"no_strict_donor")


class Packaging(unittest.TestCase):
    def setUp(self):
        self.files = {k:b"fixture" for k in p.TEXT}
        self.files.update({"manifest.json":json.dumps(dict(line="night27",exposed=True,
                          deployment=False,privacy_reviewed=True)).encode(),"locks.json":b'{"v":1}'})
        for name,keys in p.TABLES.items():
            stream = io.StringIO()
            writer = csv.DictWriter(stream,p.BASE+keys.split())
            writer.writeheader()
            jobs = sorted(p.JOBS) if name=="jobs" else (
                ["A27","B27","R27"] if name=="ranking" else ["P27_BASE"])
            for job in jobs:
                writer.writerow(dict(version="27.1",job=job,panel="All870",arm=job,
                                 scope="primary",cell="all",protocol="NATIVE",expected=870,
                                 missing=870,units=0,status="NOT_RUN",reason="fixture"))
            self.files[name+".csv"] = stream.getvalue().encode()

    def test_funnel_and_payments(self):
        def write_row(table, arm, scope, protocol, values):
            stream = io.StringIO()
            w = csv.writer(stream)
            w.writerow(p.BASE + p.TABLES[table].split())
            job = "P27_Z" if table=="zoom_funnel" else "D27_Z"
            w.writerow(["27.1",job,"All870",arm,scope,"floor",protocol,
                        870,870,0,"OK",""]+values)
            self.files[table+".csv"] = stream.getvalue().encode()
        write_row("zoom_funnel","W30","within","LABEL_DIAGNOSTIC",[194,10,12,14,130,28])
        write_row("swap","D27_Z","matched","SHADOW",[10,10,1,1,0,2,3,5,2,0,0])
        p.check(self.files)
        write_row("swap","D27_Z","matched","SHADOW",[10,10,1,2,0,2,3,5,2,0,0])
        with self.assertRaises(ValueError):
            p.check(self.files)
        write_row("swap","D27_Z","matched","SHADOW",[10,10,1,1,0,2,3,5,2,0,0])
        write_row("zoom_funnel","W30","within","LABEL_DIAGNOSTIC",[194,10,12,14,129,29])
        with self.assertRaises(ValueError):
            p.check(self.files)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            stage = Path(d)/"stage"
            stage.mkdir()
            for k,v in self.files.items():
                (stage/k).write_bytes(v)
            z = p.build(stage,Path(d)/"dist")
            z.with_suffix(".zip.sha256").write_text("bad")
            with self.assertRaises(ValueError):
                p.verify(z)

    def test_reject(self):
        p.check(self.files)
        for key,value in [("id.csv",b"leak"),("swap.csv",b"wrong"),
                          ("ranking.csv",self.files["ranking.csv"].replace(b"A27",b"B27"))]:
            with self.assertRaises(ValueError):
                p.check({**self.files,key:value})


if __name__=="__main__":
    unittest.main()
