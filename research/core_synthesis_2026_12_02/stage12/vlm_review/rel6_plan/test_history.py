import unittest
from history6 import ARMS, join, transitions
from schema6 import history


class History(unittest.TestCase):
    def setUp(self):
        self.plan = {0:("p", 4, False, "base"), 1:("p", 4, True, "base")}
        self.rows = [dict(qid=i, arm=a, start=4, reverse=bool(i), fingerprint="base",
                          receipt=str(i)+a, schema=history() if a=="ON" else None,
                          cached=False, status=200, finish="stop",
                          text='{"kind":"none","ids":[]}' if a!="ON" else
                               '{"kind":"points","ids":[30]}') for i in range(2) for a in ARMS]

    def test_semantics(self):
        answer = join(self.rows, self.plan)
        self.assertEqual(answer["p","ON"]["common"], (34,))
        self.assertEqual(transitions(answer)["changed"], 1)
        self.assertEqual(transitions(answer, "OFF_REPEAT")["changed"], 0)

    def test_failure(self):
        for k,v in (("fingerprint","moved"),("cached",True),("schema",history())):
            with self.assertRaises(ValueError):
                join([dict(self.rows[0], **{k:v})]+self.rows[1:], self.plan)
        with self.assertRaises(ValueError):
            join(self.rows[:-1], self.plan)


if __name__ == "__main__":
    unittest.main()
