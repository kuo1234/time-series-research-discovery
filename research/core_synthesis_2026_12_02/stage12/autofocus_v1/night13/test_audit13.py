import unittest
from audit13 import harm, source_groups, private_counts


class Audit(unittest.TestCase):
    def test_redacted_tail(self):
        row = harm(dict(length=119,old=59,new=0,drop_fraction=59/119,key='secret',event=30))
        self.assertEqual(row['length_bin'],'61_120')
        self.assertEqual(row['lost'],1)
        self.assertEqual(set(row),{'length_bin','lost','fraction_pp'})

    def test_small_groups(self):
        self.assertEqual(source_groups(['a','a','b','c'],{'a':'s1','b':'s2','c':'s3'}),
                         ['s1','s1','pooled','pooled'])

    def test_receipt_counts(self):
        self.assertEqual(private_counts()['quick'],350)
        self.assertEqual(private_counts()['vus'],5250)
