import unittest,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify_public as v

class Public(unittest.TestCase):
    def test_replica_history(self):
        rows={k:dict(utc=i+1,sha256='a'*64) for i,k in enumerate(
            ('S0','device22','probe','bank1_request','hold1_json','queue1_json','queue2_json',
             'queue3_json','resume1_request','bank_done_json','resume1_json','directbank1','bank','S1','S2'))}
        v.timeline(rows)
        for key in ('resume1_json','S1','bank_done_json','directbank1'):
            with self.assertRaises(AssertionError):v.timeline(dict(rows,**{key:rows['hold1_json']}))

    def test_link_groups(self):
        rows=[dict(group='0',units='2'),dict(group='1',units='3')]
        v.same_groups(rows,rows)
        with self.assertRaises(AssertionError):
            v.same_groups(rows,[dict(rows[0],units='3'),dict(rows[1],units='2')])

    def test_membership(self):
        row=dict(arm='LC1',units='822',positions='10',common='10',extra='0',absent='0',
                 offered='6',feasible='5',paid='1',windows='9')
        v.flow(row,10)
        for change in (dict(absent='1'),dict(common='11'),dict(paid='6'),dict(units='821')):
            with self.assertRaises(AssertionError):v.flow(dict(row,**change),10)

    def test_denominators(self):
        rows=[dict(group='0',units='2'),dict(group='1',units='3')]
        self.assertEqual(v.counts(rows,5).tolist(),[2,3])
        with self.assertRaises(AssertionError):v.counts(rows,4)
        with self.assertRaises(AssertionError):v.counts(rows[::-1],5)
        with self.assertRaises(AssertionError):v.index(rows+rows,'group')
        self.assertEqual(v.interval(v.np.array([2,3]),v.np.array([0.,0.]))['p'],1.)
        self.assertEqual(v.interval(v.np.array([2]),v.np.array([.8]))['lo'],None)

    def test_integrity(self):
        data={'a':b'one','b':b'two'}
        listing=''.join(hashlib.sha256(x).hexdigest()+'  '+k+'\n' for k,x in data.items()).encode()
        v.integrity(data,listing)
        for changed in (dict(data,a=b'bad'),{'a':b'one'}):
            with self.assertRaises(AssertionError):v.integrity(changed,listing)
        with self.assertRaises(AssertionError):v.integrity(data,listing+listing)
        with self.assertRaises(AssertionError):v.parse('join',b'version,panel,panel,arm,scope,units,missing,status\n22.1,a,a,b,c,1,0,OK\n')

    def test_bounds(self):
        base=dict(units='4',joint='5',upper='5',net='2',forced='6',gap='0',infeasible='0',unresolved='0',
                  unchanged='2',one='1',multiple='1',leave_min='0',sources_positive='1',scope='strict',reachable='0')
        rows=[dict(group='0',units='2',joint='2',forced='3',net='0'),
              dict(group='1',units='2',joint='3',forced='3',net='2')]
        v.bound(base,rows,3)
        for change in (dict(gap='1'),dict(joint='6'),dict(reachable='1'),dict(forced='5')):
            with self.assertRaises(AssertionError):v.bound(dict(base,**change),rows,3)

    def test_parse(self):
        header=b'version,panel,arm,scope,units,missing,status,reason\n'
        self.assertEqual(len(v.parse('join',header+b'22.1,All870,LC1,join,870,0,OK,NA\n')),1)
        for tail in (b'0,0,OK,NA',b'1,1,OK,NA',b'870,870,NOT_RUN,NA',b'1,0,OK,=unsafe'):
            with self.assertRaises(AssertionError):v.parse('join',header+b'22.1,All870,LC1,join,'+tail+b'\n')
