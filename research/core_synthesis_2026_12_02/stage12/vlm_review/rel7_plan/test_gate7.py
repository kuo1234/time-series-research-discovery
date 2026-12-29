import unittest
import json
from gate7 import (File, Edit, Reply, KEYS, views, parse, vote, decide, schedule)


def reply(word):
    return Reply(json.dumps({"state":word}), "stop", True)


def answers(p="DEPARTURE",d="USUAL"):
    return {k: reply(p if k[0]=="p" else d) for k in KEYS}


class TestGate(unittest.TestCase):
    def setUp(self):
        self.a = (0,61,123,186,250)
        self.o = tuple(a+i for a in self.a for i in (5,15,25,35,45))
        self.f = File(311,self.a,self.o,(5,))
        self.slots = {a: [] for a in self.a}
        self.slots[0] = [Edit(0,30,15,25),Edit(0,50,35,45)]
        self.v = {a: [0.]*61 for a in self.a}
        self.v[0][30] = self.v[0][50] = 1.
        self.u = {a:[0.]*61 for a in self.a}
        self.rec = {(0,0):answers(), (0,1):answers()}

    def run_arm(self, arm="E7"):
        return decide(self.f,self.slots,self.v,self.u,self.rec,arm)

    def test_schedule(self):
        self.assertEqual(sum(dict(schedule()).values()),9312)

    def test_flip(self):
        self.assertEqual(list(dict(views(Edit(61,61,121,90))).values()),[0,60,60,0])

    def test_semantics(self):
        for text in ('{"state":"DEPARTURE","state":"USUAL"}',
                     '{"state":"USUAL","x":1}','[]','{}','{"state":2}',
                     '{"state":["USUAL"]}', ' ```json\n{"state":"USUAL"}\n```'):
            self.assertEqual(parse(Reply(text,"stop",True)),"INVALID")
        self.assertEqual(parse(Reply(reply("USUAL").text,"length",True)),"INVALID")
        self.assertEqual(parse(Reply(reply("USUAL").text,"stop",False)),"INVALID")

    def test_full_pair(self):
        self.assertTrue(vote(answers()))
        for k in KEYS:
            for bad in (reply("UNSURE"),None,reply("USUAL" if k[0]=="p" else "DEPARTURE")):
                self.assertFalse(vote({**answers(), k:bad}))
        self.assertFalse(vote(answers(d="DEPARTURE")))
        self.assertTrue(vote(answers(d="DEPARTURE"),"P_ONLY"))
        self.assertTrue(vote(answers(p="USUAL"),"D_ONLY"))
        with self.assertRaises(ValueError):
            vote({})

    def test_one_swap(self):
        self.assertEqual(set(self.run_arm()),set(self.o)-{15}|{30})
        self.assertEqual(self.run_arm("VIS"),self.o)
        self.assertEqual(self.run_arm("E7_VIS"),self.o)
        self.rec[0,0] = answers(d="UNSURE")
        self.assertEqual(set(self.run_arm()),set(self.o)-{35}|{50})
        self.rec[0,1] = answers(p="USUAL")
        self.assertEqual(self.run_arm(),self.o)

    def test_boundary_conflict(self):
        self.slots[0] = [Edit(0,60,35,45)]
        self.slots[61] = [Edit(61,61,76,66)]
        self.v[0][60] = self.v[61][0] = 1.
        self.rec = {(0,0):answers(), (61,0):answers()}
        self.assertEqual(set(self.run_arm()),set(self.o)-{35}|{60})

    def test_structural(self):
        for e in (Edit(0,30,5,25),Edit(0,30,15,35),Edit(0,31,15,None),
                  Edit(0,50,15,45),Edit(0,29,15,25)):
            self.slots[0][0] = e
            with self.assertRaises(ValueError):
                self.run_arm()
        del self.rec[0,0]
        with self.assertRaises(ValueError):
            self.run_arm()


if __name__ == '__main__':
    unittest.main()
