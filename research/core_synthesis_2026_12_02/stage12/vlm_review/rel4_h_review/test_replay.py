"""Public contract fixtures only. No input from the real model."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import replay as r
import gate

fence = r.FENCE
pilot = r.pilot


def wrapped(*indices):
    return fence+'json\n'+json.dumps(dict(kind='points',ids=indices))+'\n'+fence


def view(*indices):
    return 'stop',r.unwrap('stop',wrapped(*indices))


def make_fixture(root):
    """Exercise the complete 960-receipt path with temporary digests."""
    private,pos,nxt,rel3 = (root/t for t in ('private','pos','next','rel3'))

    def write(path,x):
        path.parent.mkdir(parents=True,exist_ok=True)
        b = r.encode(x)
        path.write_bytes(b)
        return r.sha(b)

    sizes = [1]*23
    sizes[17:20] = [18,2,13]
    sizes[0] += 822-sum(sizes)
    roster = {f'f{i}_{j}':f'S{i:02d}' for i,n in enumerate(sizes) for j in range(n)}
    focus,rest,cal = pilot.sample_h(roster)
    rows = pilot.plan_h(roster)
    model = dict(model='fixture')
    starts = [70*i for i in range(5)]
    old = [a+p for a in starts for p in [3,16,28,42,57]]
    windows = [dict(start=a,positions=list(range(a,a+61)),values=dict(ri=list(range(61)))) for a in starts]
    b = dict(windows=windows,original=dict(O=old),n=341)
    slate = dict(d0=dict(p0=old))
    offers = {a:[[p+3,p+16] for p in starts] for a in r.ARMS}
    reg = dict(schedule=rows,files={},model=model,cal=cal)
    for k in focus+rest:
        f = k+'.json'
        bpin = write(pos/'private/blind'/f,b)
        seq = write(rel3/'private/slates'/f,slate)
        prev = dict(parents=[bpin,seq],offers=offers,
                    paid={v+a+'2':old for a in r.ARMS for v in ('far_','any_')})
        ppin = write(nxt/'private/blind'/f,prev)
        reg['files'][k] = dict(starts=starts,blind=bpin,previous=ppin,panel='H33' if k in focus else 'B39')
    pins = dict(registry=write(private/'registry.json',reg))
    tasks = {q:dict(task=t) for q,t,*_ in rows}
    queue = write(private/'queue.json',dict(order=list(tasks),tasks=tasks))
    pins['freeze'] = write(private/'freeze.json',dict(queue=queue,model=model,registry=pins['registry'],utc=1))
    records = {}
    for q,task,k,j,rev,dot in rows:
        path = private/'receipts'/q
        meta = dict(q=q,freeze=pins['freeze'],**tasks[q])
        write(path.with_suffix('.attempt'),dict(start=2,meta=meta))
        ids = [dot] if task=='read' else [8,20][:j%3]
        if rev:
            ids = [60-p for p in ids[::-1]]
        text = wrapped(*ids) if ids else fence+'json\n{"kind":"none","ids":[]}\n'+fence
        usage = dict(completion_tokens=18)
        reply = dict(message=dict(content=text),finish_reason='stop')
        raw = write(path.with_suffix('.raw'),dict(model='fixture',id=q,usage=usage,choices=[reply]))
        rec = dict(**meta,status=200,start=2,end=3,raw=raw)
        write(path.with_suffix('.json'),rec)
        records[q] = dict(finish='stop',text=text,usage=usage,rid=q,record=rec)
    pairs,_ = r.decode_all(reg,records,False)
    decisions = {}
    for k in reg['files']:
        strict = r.decide(k,reg,pairs,b,prev,old)
        decisions[k] = write(private/'decisions'/(k+'.json'),strict)
    pins.update(raw=r.sha(r.encode(records)),decisions=r.sha(r.encode(decisions)))
    pins['answers'] = write(private/'answers.json',dict(freeze=pins['freeze'],decisions=decisions,
                                                       raw=pins['raw'],utc=4))
    return (private,pos,nxt,rel3),pins,reg


class TestReplay(unittest.TestCase):
    def test_positions(self):
        for j in range(61):
            self.assertEqual(pilot.combine(100,view(j),view(60-j))['common'],(100+j,))
        pair = pilot.combine(0,view(13,7),view(53,47))
        self.assertEqual(pair['common'],(13,7))
        self.assertTrue(pair['same_set'] and not pair['same_order'])
        self.assertEqual(pilot.combine(0,view(4,6),view(56,17))['common'],(4,))
        self.assertEqual(pilot.combine(0,view(4),view(4))['common'],())

    def test_reject(self):
        good = wrapped(0)
        for x in [good+good,'explanation '+good,good+' tail',good.replace('json','JSON'),
                  good.replace('\n',''),wrapped(61),wrapped(-1),wrapped(0,0),wrapped(False),
                  wrapped(1.0),wrapped('2'),wrapped(0,1,2),
                  good.replace('{','{"kind":"none",'),good.replace('{','{"extra":0,')]:
            self.assertEqual(r.unwrap('stop',x),x)
            self.assertEqual(pilot.ctl.decode(0,False,'stop',x),('invalid',()))
        self.assertEqual(r.unwrap('length',good),good)
        self.assertEqual(pilot.ctl.decode(0,False,'length',good),('technical',()))
        self.assertEqual(pilot.ctl.decode(0,False,'stop',good),('invalid',()))

    def test_cross_panel_gate(self):
        base = dict(valid_h=157,valid_b=186,exact=114,active_empty=18,active_fresh=16,hits=[9,2,1],
                    tails=[.05,.04,.03],upper=468,at_optimum=1,gains=[8,1,1],
                    safe_h=True,safe_b=True,beats=True)
        self.assertTrue(gate.decision(**base)['all_research_checks'])
        for key,v in dict(valid_h=156,valid_b=185,exact=113,active_empty=19,active_fresh=15,hits=[10,0,0],
                          tails=[.01,.05,.051],upper=467,at_optimum=0,gains=[9,1,0],safe_h=False,
                          safe_b=False,beats=False).items():
            self.assertFalse(gate.decision(**{**base,key:v})['all_research_checks'],key)
        self.assertTrue(gate.decision(**{**base,'safe_b':False})['proposal'])
        with self.assertRaises(ValueError):
            gate.decision(**{**base,'hits':[63,6,3]})

    def test_seam_counts(self):
        # Each window can pick its inner site OR the near-seam site.
        # At least one cross-product choice conflicts, though the top-ranked pair is legal.
        starts = [61*i for i in range(5)]
        old = [a+p for a in starts for p in (3,16,28,42,57)]
        ink = {p:i for i,p in enumerate(old)}
        def check(a,b):
            return pilot.ctl.shadow(starts,old,[[a],[b],[],[],[]],old,305,ink,True)[2]
        self.assertEqual(check(8,69),'ok')
        self.assertEqual(check(60,61),'seam_fallback')
        self.assertEqual(sum(check(a,b)!='ok' for a in [8,60] for b in [69,61]),1)

    def test_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args,pins,reg = make_fixture(root)
            out = root/'posthoc'
            with patch.object(r,'PINS',pins):
                r.run(*args,out)
                summary = r.read(out/'blind.json')
                self.assertEqual(len(summary['decisions']),72)
                correct = 0
                for k,pin in summary['decisions'].items():
                    d = r.read(out/'decisions'/(k+'.json'),pin)
                    correct += sum(t['correct'] for t in d['cal'])
                    self.assertEqual(d['offers']['model'],[[],[78],[148,160],[],[288]])
                    self.assertEqual([len(ps) for ps in d['offers']['same_V']],[0,1,2,0,1])
                    self.assertEqual(len(d['paid']['far_model']),25)
                    self.assertEqual(len(d['attempts']['far_model']['swaps']),3)
                    self.assertEqual(d['paid']['far_V'],d['paid']['O'])
                self.assertEqual(correct,120)
                with self.assertRaises(ValueError):
                    r.run(*args,out)
                q = reg['schedule'][0][0]
                raw = args[0]/'receipts'/(q+'.raw')
                raw.write_bytes(raw.read_bytes()+b' ')
                with self.assertRaises(ValueError):
                    r.run(*args,root/'tamper')
                raw.unlink()
                with self.assertRaises(FileNotFoundError):
                    r.run(*args,root/'missing')
                self.assertFalse((root/'tamper').exists() or (root/'missing').exists())


if __name__=='__main__':
    unittest.main()
