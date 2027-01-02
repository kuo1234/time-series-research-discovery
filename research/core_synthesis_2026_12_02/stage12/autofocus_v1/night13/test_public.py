import unittest
from verify_public import safe, check_rows, check_events, verify_devices, check_full, check_cuts, check_delta
from pathlib import Path


class Public(unittest.TestCase):
    def test_sensitive_fields(self):
        for v in ['1.1','-0.03','not_available','ALPHA_0.1','M2','NO_CLASS']:
            safe(v)
        for v in ['a'*32,'abc\\folder','/data/path','[0,2,4]','nan','inf','=2+2']:
            with self.assertRaises(ValueError):
                safe(v)

    def test_no_partial_official(self):
        rows = [dict(arm='M2',policy='native250',n='349',status='OK',vus='0.69',max_error='0')]
        with self.assertRaises(ValueError):
            check_rows(rows)

    def test_event_account(self):
        r = dict(old=8,hit=10,kept=7,gain=3,lost=1,net=2)
        check_events(r)
        for k in r:
            with self.assertRaises(AssertionError):
                check_events(dict(r,**{k:12}))

    def test_cpu_and_gpu(self):
        root = Path(__file__).resolve().parent
        if not (root/'cuda').exists():
            root = root.parents[1]
        if not (root/'cuda/receipt.json').exists():
            self.skipTest('requires public receipts')
        verify_devices(root)

    def test_auxiliary_full(self):
        row = dict(n='350',status='OK',AP='.56',max_check='0',max_diff='0',
                   **{'AUC-PR':'.56','VUS-PR':'.8','Standard-F1':'.61'})
        rank = dict(vus='.8',AP='.56',standard='.61')
        check_full(row,rank)
        for k in ('n','AP','max_check','max_diff','VUS-PR','Standard-F1','AUC-PR'):
            with self.assertRaises(AssertionError):
                check_full(dict(row,**{k:'1'}),rank)

    def test_exchange_missing(self):
        with self.assertRaises(AssertionError):
            check_cuts([],[])

    def test_direction_and_baseline(self):
        table = {'LOCAL':{'AP':.65},'R7':{'AP':.68}}
        r = dict(arm='LOCAL',reference='R7',metric='AP',baseline=.68,mean=.65,
                 delta=-.03,direction='down',status='OK',n=350)
        check_delta(r,table)
        for bad in [dict(delta=0), dict(direction='up'), dict(baseline=.65), dict(n=349)]:
            with self.assertRaises(AssertionError):
                check_delta({**r,**bad},table)
