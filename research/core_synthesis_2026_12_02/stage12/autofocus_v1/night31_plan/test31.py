"""Small constructed examples only, no corpus or model."""
import csv
import unittest as ut
from pathlib import Path
import numpy as np
from fusion31 import bridge, rank, nominate, stack, decide, pct, WIDTHS
from view31 import geometry, axis_images, choose, offsets
import contract31 as ct


def inputs(n=120):
    return dict(res=np.arange(n,dtype=float),short=np.arange(n)[::-1],
                point=np.arange(n)[::-1],q=np.ones((2,n)),freq=np.zeros((2,n)),lock=np.zeros(n,bool))


class Ranking(ut.TestCase):
    def test_same_inputs_same_rule(self):
        a=inputs()
        for w in WIDTHS:
            r=rank(w,**a)
            np.testing.assert_equal(r['score'],rank(60,**a)['score'])
            self.assertTrue(np.any(r['moved']))
            self.assertTrue((r['route'][:12]==1).all())

    def test_lock_and_ties(self):
        a=inputs()
        a['res'][-3:]=120
        a['lock'][0]=True
        r=rank(90,**a)
        self.assertEqual(r['score'][0],0)
        np.testing.assert_equal(r['score'][-3:],120)
        np.testing.assert_equal(np.sort(r['score']),a['res'])

    def test_no_data_identity(self):
        a=inputs()
        a['q'][0]=np.nan
        np.testing.assert_equal(rank(120,**a)['score'],a['res'])

    def test_long_conflict(self):
        a=inputs()
        a['freq'][:,:33]=.9
        r=rank(120,**a)
        self.assertTrue(r['held'][:33].all())
        self.assertEqual(r['route'][0],4)
        self.assertEqual(r['route'][32],3)
        np.testing.assert_equal(r['score'][:33],a['res'][:33])

    def test_short_not_long(self):
        a=inputs()
        a['freq'][:,:32]=.99
        self.assertFalse(rank(90,**a)['held'].any())

    def test_no_s(self):
        a=inputs()
        np.testing.assert_equal(rank(60,**a,ablate="no_s")['score'],a['res'])

    def test_u_branch(self):
        a=inputs()
        a['short']=a['res']
        self.assertEqual(rank(120,**a)['route'][0],2)
        np.testing.assert_equal(rank(120,**a,ablate="no_u")['score'],a['res'])

    def test_not_finite(self):
        a=inputs()
        a['q'][0,0]=np.inf
        with self.assertRaises(ValueError): rank(60,**a)

    def test_invalid_geometry(self):
        for w in (30,89,240,True):
            with self.assertRaises(ValueError): rank(w,**inputs())

    def test_drop_entrance(self):
        a=inputs()
        a['point']=None
        self.assertTrue(rank(60,**a,ablate="drop_point")["moved"].any())

    def test_control_shift(self):
        a=inputs()
        a["q"][:,:20]=np.nan
        a["short"]=a["point"]=np.roll(a["short"],30)
        b=rank(120,**a,ablate="shift")
        self.assertEqual(b["route"][80],1)
        self.assertEqual(b["route"][30],0)
        self.assertEqual(b["route"][0],5)
        np.testing.assert_equal(a["q"][:,20:],1)

    def test_relax_lock(self):
        a=inputs()
        a['lock'][1]=True
        r=rank(90,**a,ablate="top_relax")
        self.assertTrue(r["fixed"][1])
        self.assertFalse(r["fixed"][-1])
        self.assertFalse(a["lock"][-1])

    def test_point_only(self):
        a=inputs()
        r=rank(60,**a,ablate="p_only")
        self.assertEqual(r["route"][0],2)

    def test_midrank(self):
        np.testing.assert_equal(pct(np.ones(40)),.5)


class Bridge(ut.TestCase):
    def case(self):
        x=np.arange(100,dtype=float)
        x[[90,99,10,80]]=x[[10,80,90,99]]
        e=np.zeros((3,100))
        e[:,50]=1
        r=dict(score=x,valid=np.ones(100,bool),fixed=np.zeros(100,bool))
        return r,np.arange(100)<81,e
    def test_trade_in_gap(self):
        r,s,e=self.case()
        b=bridge(r,s,e)
        self.assertTrue(b["changed"][50])
        self.assertFalse(b["changed"][~b["gap"]].any())
        self.assertGreater(b["score"][50],50)
    def test_missing_keeps(self):
        r,s,e=self.case()
        e[0,50]=np.nan
        r["fixed"][52]=True
        self.assertFalse(bridge(r,s,e,drop=0)["changed"].any())
    def test_no_right_anchor(self):
        r,s,e=self.case()
        s[80]=False
        self.assertFalse(bridge(r,s,e)["gap"].any())
    def test_out_of_range(self):
        r,s,e=self.case()
        e[0,30]=1.01
        with self.assertRaises(ValueError): bridge(r,s,e)


class Action(ut.TestCase):
    def setUp(self):
        self.z=np.zeros(100)
        self.z[[24,32,70]]=[3,2,4]
        self.old=np.zeros(100,bool)
        self.old[5:44]=True
        self.new=np.zeros(100,bool)
        self.new[21:36]=True
        self.new[69:73]=True
        self.must=np.zeros(100,bool)
        self.must[24]=True
        self.stay=np.zeros(100,bool)
        self.seats=np.array([70,32,18,-1])
    def do(self,**kw):
        return decide(self.z,self.old,self.new,self.must,self.stay,self.seats,**kw)

    def test_no_hallucinated_box(self):
        a=self.do()
        np.testing.assert_equal(a['boxes'],[[21,36]])
        self.assertEqual(a['reason'][0],2)
        self.assertEqual(a['secondary'][0],32)

    def test_admit(self):
        r=self.do(admit=self.new)
        np.testing.assert_equal(r['boxes'],[[21,36],[69,73]])
        self.assertEqual(r['admitted'],70)
        np.testing.assert_equal(r['reason'],[5,0,2,1])

    def test_no_merge(self):
        self.new[44:70]=True
        self.assertEqual(self.do(admit=self.new)['admitted'],-1)

    def test_immutable(self):
        self.must[6]=True
        self.stay[42]=True
        np.testing.assert_equal(self.do()['boxes'],[[6,43]])

    def test_no_lock(self):
        self.must[:]=False
        with self.assertRaises(ValueError): self.do()

    def test_no_duplicate_seat(self):
        self.seats[3]=32
        with self.assertRaises(ValueError): self.do()

    def test_no_valley(self):
        self.z[24:33]=3
        self.assertEqual(self.do()['reason'][1],4)

    def test_empty(self):
        self.old[:]=False
        self.assertEqual(self.do()['boxes'].shape,(0,2))

    def test_handoff(self):
        a=inputs(100)
        a['lock']=self.must.copy()
        e=np.zeros((3,2,100))
        e[:,:,32]=1
        seen=[]
        def recut(z):
            seen.append(z)
            return self.new
        r=stack(90,a,e,recut,self.old,self.must)
        self.assertEqual(len(seen),1)
        np.testing.assert_equal(r['score'],seen[0])
        self.assertTrue(r['mask'][24])
        self.assertEqual(r['seats'][0],32)

    def test_hidden_input(self):
        a=inputs(100)
        a['label']=np.zeros(100)
        with self.assertRaises(ValueError): stack(60,a,np.zeros((3,2,100)),lambda x:self.new,self.old,self.must)

    def test_pre_veto(self):
        e=np.zeros((3,2,12))
        e[:,:,2]=1
        e[:,:,5]=.8
        q=np.ones((2,12))
        q[0,2]=.74
        self.assertEqual(nominate(e,q,np.arange(12))[0],5)
        self.assertEqual(nominate(e,q,np.arange(12),veto=False)[0],2)


class Views(ut.TestCase):
    def test_count(self):
        for w in WIDTHS:
            self.assertEqual(axis_images(2*w,w),3)
            self.assertEqual(axis_images(w-1,w),0)
    def test_fixed_four(self):
        for w,want in zip(WIDTHS,[9,7,5]):
            _,_,c=geometry(300,w,150,"FOUR")
            self.assertEqual(len(set(map(tuple,c.T))),want)
    def test_full(self):
        for w in WIDTHS:
            _,_,c=geometry(300,w,150,"FULL")
            self.assertEqual(len(set(map(tuple,c.T))),9)
            self.assertEqual(len(c),w//15)
    def test_edge(self):
        with self.assertRaises(ValueError): geometry(200,120,139,"FULL_REPEAT")
    def test_tie(self):
        x=np.zeros(300)
        for w in WIDTHS:
            for name,v in offsets(w).items():
                ans=choose(x,x>0,w,150,name,np.ones((len(v),13)))
                self.assertEqual(ans[:2],(146,9))
    def test_empty(self):
        x=np.ones(300)
        self.assertEqual(choose(x,x>0,90,150,"PAIR",np.ones((2,13))),(-1,0,0))


class Contract(ut.TestCase):
    def setUp(self):
        with Path(__file__).with_name("matrix_template.csv").open() as f:
            self.m=list(csv.DictReader(f))
        for r in self.m:
            r.update(finished='870',missing='0',state='OK',reason='',bundle=r['width'][0]*64)
        self.s=[dict(dict.fromkeys(ct.SUMMARY,"1"),width=str(w),files='870',bundle=str(w)[0]*64)
                for w in WIDTHS]
        self.d=[dict(selected='W120',bundle='1'*64,deployed='0',reason='tie')]
    def result(self):
        return ct.decide(self.m,self.s,self.d)
    def test_tie(self):
        self.assertEqual(self.result(),"W120")
    def test_missing_width(self):
        self.m.pop()
        with self.assertRaises(ValueError):self.result()
    def test_undisclosed_arm(self):
        self.m.append(dict(self.m[0],arm="ALT"))
        with self.assertRaises(ValueError):self.result()
    def test_mixed_denominator(self):
        for w in WIDTHS:
            self.m.append(dict(self.m[0],arm="extra",scope="toy",width=str(w),
                               expected=str(w),finished=str(w)))
        with self.assertRaises(ValueError):self.result()
    def test_cross_bundle(self):
        self.s[0]['bundle']='f'*64
        with self.assertRaises(ValueError):self.result()
    def test_cost_first(self):
        self.s[2]['cold_gpu_ms']='12'
        self.d[0].update(selected="W90",bundle="9"*64)
        self.assertEqual(self.result(),"W90")
    def test_core_must_finish(self):
        next(r for r in self.m if r["arm"]=="NO_Q").update(state="STOP",reason="fixture")
        with self.assertRaises(ValueError):self.result()

    def test_local_stop_allowed(self):
        for row in self.m:
            if row["arm"].startswith("Z_") or row["arm"]=="STACK_Z":
                row.update(state="STOP",reason="fixture",finished="0",missing="870",bundle="")
        self.assertEqual(self.result(),"W120")

    def test_fallback(self):
        for s in self.s:s.update(events_ok='0',reviewable='0')
        self.d[0].update(selected='KEEP',bundle='BASELINE')
        self.assertEqual(self.result(),"KEEP")
    def test_false_pass(self):
        self.s[1].update(alarms_ok='0')
        with self.assertRaises(ValueError):self.result()

if __name__=="__main__":ut.main()
