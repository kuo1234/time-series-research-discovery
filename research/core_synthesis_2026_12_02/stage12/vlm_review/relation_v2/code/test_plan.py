"""T0 for the original machine. No model calls."""
import unittest
from itertools import combinations
from audit import exact, inspect_gap
from blind import cover, factorial, full, protected
from effects import decompose
from legacy import events, score, supply
from visual import point_status
from twins import groups


class Plan(unittest.TestCase):
    def test_interaction(self):
        y = {f"{x:03b}":int(x==7) for x in range(8)}
        b = decompose(y)
        self.assertEqual((b["total"],b["BGP"],b["mean_G"]),(1,1,.25))
        self.assertEqual(sum(b[k] for k in ("B","G","P","BG","BP","GP")),0)

    def test_interval_certificate(self):
        for n in range(2,10):
            for w in range(2, n+2):
                for x,y in combinations(range(n),2):
                    for h in range(n):
                        actual = all(any(i<=p<j for p in (x,y)) for i in range(h+1)
                                     for j in range(h+1,n+1) if j-i>=w)
                        self.assertEqual(cover(n,h,[x,y],w),actual)
        self.assertTrue(cover(200,91,[60,121]))
        self.assertFalse(cover(200,91,[60,122]))

    def test_rollback(self):
        parents = [[0,100,1],[100,200,121]]
        self.assertEqual(protected(200,parents,{0:50,1:140},{0:94,1:159}),{0:50,1:159})

    def test_point(self):
        orders = [[0,1,2,3,4],[2,3,4,0,1],[4,3,2,1,0],[2,1,0,4,3]]
        for i in range(5):
            self.assertEqual(point_status([("ABCDE"[o.index(i)],o) for o in orders]),(i,"agree"))
        def result(a,b):
            return point_status(list(zip((a,b),orders)))[1]
        self.assertEqual(result("A","A"),"disagree")
        self.assertEqual(result("NONE","NONE"),"abstain_NONE")
        self.assertEqual(result("A","NONE"),"mixed")
        self.assertEqual(result("MULTIPLE","UNSURE"),"abstain_mixed")

    def test_orthogonal(self):
        plan = supply([1.0]*500,[[i,i+100,i+40] for i in range(0,500,100)])
        v = {i:dict(true=None,sham=None,plain=None,offset=[2,2]) for i in range(5)}
        v[4]["true"] = ["NEW","NEW"]
        arms,_ = factorial(plan,v)
        self.assertEqual(set(arms["true_100"]),{0,1,2,4})
        self.assertEqual(arms["true_111"],arms["true_101"])
        self.assertEqual(arms["true_tie_off"],arms["true_001"])
        self.assertNotEqual(arms["true_111"],arms["true_100"])
        v[4]["true"] = ["SAME","NEW"]
        arms,_ = factorial(plan,v)
        self.assertNotEqual(arms["true_111"],arms["true_101"])
        self.assertEqual(arms["true_001"],arms["true_011"])
        empty,_ = factorial(supply([1.0],[]),{})
        self.assertTrue(all(x=={} for x in empty.values()))

    def test_matching(self):
        # Mandatory short can move to another parent. Long edge must stay in its own.
        y = [0]*180
        y[4:6] = [1,1]
        y[9:12] = [1]*3
        y[27:88] = [1]*61
        ids,lens = events(y)
        parents = [[0,10,0],[10,20,19],[20,180,21]]
        h = {0:9,1:15,2:28}
        xs = {0:{9,4},1:{10,15},2:{28,95}}
        b = exact(ids,lens,parents,h,xs,{2},{1},False)
        self.assertEqual(b["achieved"],[1])
        self.assertEqual(b["witness"],{0:4,1:10,2:28})
        self.assertEqual(exact(ids,lens,parents,h,xs,{99},{1},False)["status"],"infeasible")

    def test_difference(self):
        # One common-grid singleton already hit by SEC_MAX, one outside, one MICRO gain.
        par = []
        for i in (0,20,40):
            vals = dict(HEIGHT=[i+2],ADD1=[i+5])
            for name,v in zip(("MICRO","SEC_MAX","CENTER","MIRROR"),(5,5 if i==0 else 7,6,7)):
                vals["EXTRA_"+name]=[] if i==20 else [i+v]
            par.append(dict(b=[i,i+20,i+1],extras=vals))
        parents,arms = full(dict(parents=par),60)
        ids,lens = events([int(j in (5,25,45)) for j in range(60)])
        hits = {a:score(ids,lens,parents,x)[1] for a,x in arms.items()}
        gap = inspect_gap(ids,lens,parents,arms,hits)
        self.assertEqual(gap["micro"],[3])
        self.assertEqual([v["already"] for v in gap["diff"]],[True,False])

    def test_long_conflict(self):
        y = [0]*180
        y[23:84] = [1]*61
        y[105] = 1
        ids,lens = events(y)
        res = exact(ids,lens,[[0,180,3]],{0:55},{0:{55,105}},set(),{2},False)
        self.assertEqual(res["achieved"],[])
        self.assertEqual(res["witness"],{0:55})

    def test_siblings(self):
        rows=list(groups(4218432,1))
        self.assertEqual(len(rows),96)
        for ix in range(0,len(rows),4):
            a,b,c,d=rows[ix:ix+4]
            self.assertEqual(a[2],b[2])
            self.assertEqual(sum(a[1]!=b[1]),a[3]["gap"])
            self.assertEqual(len({v[0] for v in (a,b,c,d)}),4)


if __name__=="__main__":
    unittest.main()
