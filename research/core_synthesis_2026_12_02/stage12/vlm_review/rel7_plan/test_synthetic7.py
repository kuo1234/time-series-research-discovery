import unittest
from synthetic7 import check_arms, STATES
from test_gate7 import answers


class TestCounterfactuals(unittest.TestCase):
    def setUp(self):
        words = ("USUAL","DEPARTURE")
        self.visible = {i:{s: answers(*(words[int(v)] for v in s))
                           for s in STATES} for i in range(60)}
        self.blank = {i:{s:answers("UNSURE","UNSURE") for s in STATES} for i in range(60)}

    def test_gate(self):
        self.assertTrue(check_arms(self.visible,self.blank)["pass"])
        self.assertFalse(check_arms(self.blank,self.blank)["pass"])
        self.assertFalse(check_arms(self.visible,self.visible)["pass"])

    def test_bad_donor(self):
        for i in range(7):
            self.visible[i]["11"]=answers()
        self.assertFalse(check_arms(self.visible,self.blank)["pass"])

    def test_missing(self):
        self.visible[0].pop("10")
        with self.assertRaises(ValueError):
            check_arms(self.visible,self.blank)

    def test_failed_calls_are_not_rejections(self):
        for i in range(4):
            self.blank[i]["00"]["d","forward"]=None
        self.assertFalse(check_arms(self.visible,self.blank)["pass"])


if __name__ == "__main__":
    unittest.main()
