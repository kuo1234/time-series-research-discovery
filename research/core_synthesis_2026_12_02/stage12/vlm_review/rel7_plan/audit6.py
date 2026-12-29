"""Reproduce public REL6 arithmetic, without importing the archive's checker."""
import csv
import io
import json
import sys
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
from math import comb, isclose

PIN = '7272e60c0154de7ad709a63cf49e1db625423c7a683fbb4c2724f5ecb9bbf87e'
PREFIX = 'vlm_rel6_review_v1/'


def exact(gain, loss):
    n = gain+loss
    return min(1., 2*sum(comb(n, i) for i in range(min(gain, loss)+1))/2**n)


def read(path):
    data = Path(path).read_bytes()
    assert sha256(data).hexdigest() == PIN
    with ZipFile(io.BytesIO(data)) as z:
        assert len(z.namelist()) == len(set(z.namelist())) == 29 and z.testzip() is None
        assert all(n.startswith(PREFIX) for n in z.namelist())
        items = {n[len(PREFIX):]: z.read(n) for n in z.namelist()}
    checks = items.pop("SHA256SUMS").decode()
    assert checks == ''.join(sha256(items[k]).hexdigest()+'  '+k+'\n' for k in sorted(items))
    locks = json.loads(items['locks.json'])
    meta = json.loads(items['manifest.json'])
    assert meta['deployment'] is False and meta['joint'] == 'NOT_RUN'
    for line in ('H Hpost first last F1 independent open', 'T Tpost firstT last F1',
                 'LC pool join CAP F1', 'H Hpost LC T Tpost F1'):
        ts = [locks[k]['utc'] for k in line.split()]
        assert all(t < u for t, u in zip(ts, ts[1:]))
    assert locks['independent']['utc'] < locks['open']['notice_utc'] < locks['open']['utc']
    for k, v in meta['tables'].items():
        assert sha256(items[k+'.csv']).hexdigest() == v
    return {k[:-4]:list(csv.DictReader(io.StringIO(v.decode())))
            for k,v in items.items() if k.endswith('.csv')}


def validate(tables):
    def group(name, panel=None, arm=None, scope=None, units=None):
        q = dict(panel=panel, arm=arm, scope=scope, units=units)
        return [r for r in tables[name] if all(v is None or r[k]==v for k,v in q.items())]

    def one(*args, **kw):
        r, = group(*args, **kw)
        return r

    def nums(r, fields):
        return [int(r[k]) for k in fields.split()]

    def total(rows, k):
        return sum(int(r[k]) for r in rows)

    join = one("join", "all", "LC1", "independent")
    assert nums(join,"files windows pairs offset_nonzero drift roster_gap") == [120,600,183000,575,0,0]
    for k in ("files","windows","pairs","quota","score_values"):
        assert total(group("join",scope="verified"),k) == int(join[k])
    jobs = tables['jobs']
    calls = [total(jobs,k) for k in ('sent','input_tokens','output_tokens','http_errors')]
    assert calls == [7080, 6107460, 129445, 0]
    assert all(one('jobs','GPU',a)['status']=='NOT_RUN' for a in
               ('OLD_T0','REAL','FINAL_AC','T1_A','T1_C','T1_Z'))
    print('calls/input/output/httpErrors', calls)
    for arm in ('OFF','ON','OFF_REPEAT'):
        view = group('format',arm=arm,scope='H_PAIR')
        cal = int(one('format','CAL',arm,'H_PAIR')['exact'])
        find = one('history','H33',arm,'FIND')
        bg = one('history','B39',arm,'FIND')
        paid = one('paid','H33',arm+'_far_model')
        guard = one('guard','H33',arm+'_far_model')
        m = group('source','H33',arm,units='H_PAIR')
        assert total(m,'hits') == int(find['exact_M'])
        assert total(m,'single') == int(paid['single']) == 410+int(paid['gain_single'])-int(paid['loss_single'])
        direct = total(view,'direct')
        assert total(view,'views') == 960
        two = sum(int(one('history','B39',arm,'direction_'+str(d))['two']) for d in (0,1))
        # Each of 195 windows has two directions. 195-182 are not all-normal.
        lower = max(0, two-195-(195-182))
        print(arm,'direct/valid/cal/M/bg/paid/unsafe',direct,total(view,'valid'),cal,
              find['exact_M'],bg['active_empty'],paid['single'],guard['unsafe'],
              'B39 two views',two,'min empty with two per direction',lower)
        if arm != 'OFF':
            tr = group('transitions',arm=arm,scope='H_view')
            print(' changed/valid',total(tr,'changed'),total(tr,'common_valid'))
            print(' CAL vs FIND changes', [(total([r for r in tr if (r['panel']=='CAL')==sel], 'changed'),
                   total([r for r in tr if (r['panel']=='CAL')==sel], 'common_valid')) for sel in (True,False)])
            u = one('transitions','CAL',arm,'CAL_full')
            win,loss,both,neither = nums(u,'gain loss both neither')
            assert win+loss+both+neither == 120 and both+win == cal and both+loss == 97
            assert isclose(exact(win,loss), float(u['p']))
    assert [int(one('transitions','H33',a,'H_valid')['changed_common'])
            for a in ('ON','OFF_REPEAT')] == [80,37]
    tests = []
    for row in tables['controls_xy']:
        new, old = row['arm'].split('-')
        g,l,b,n = nums(row,'gain loss both neither')
        assert g+l+b+n == 120
        assert [b+g,b+l] == [int(one('rows',row['panel'],a)['exact']) for a in (new,old)]
        assert isclose(exact(g,l),float(row['p']))
        tests.append((exact(g,l),row['panel'],row['arm'],float(row['holm'])))
    adj=0
    for i,(p,task,contrast,stored) in enumerate(sorted(tests)):
        adj = max(adj,min(1.,(len(tests)-i)*p))
        assert isclose(adj,stored)
        print('Holm',task,contrast,round(adj,8))
    for task in 'AC':
        for arm in ('R0','R1','R2','R3'):
            row=one('rows',task,arm)
            codes=[one('symbols',task,arm,'code_'+v+'_ONLY') for v in 'XY']
            gaps=[one('symbols',task,arm,'gap_'+str(i)) for i in range(4)]
            assert total(codes,'correct') == total(gaps,'correct') == int(row['right_symbols'])
            print(task,arm,row['exact'],'errors X/Y, four gaps',
                  [int(r['wrong']) for r in codes],[int(r['wrong']) for r in gaps])
    z=one('rows','Z','primary')
    zerr=[int(one('symbols','Z','primary','code_'+x)['wrong']) for x in 'ABCDE']
    assert sum(zerr)==int(z['failed'])==23
    print('Z errors A-E',zerr,'distinct failed bases',z['failed'])
    q=one('synthetic','B','B','T1')
    assert nums(q,'invalid abstain valid')==[0,0,120]
    for state in (0,1):
        both=int(q['state'+str(state)])
        correct=int(one('synthetic','B','B','state_'+str(state))['correct'])
        mixed=correct-2*both
        bad=60-both-mixed
        assert min(mixed,bad)>=0
        if state==0:
            assert bad==int(q['false_event'])
        print('B',state,'both correct, discordant, both wrong',both,mixed,bad)
    x,y,z=nums(q,'state0 state1 both_exact')
    print('B paired pass both / normal only / event only / neither',z,x-z,y-z,60-x-y+z)
    for arm in ('geom','r','r_all_fixed','L1','LC1','L3b','five','E4','V','KE','late','time_rev'):
        src=sorted(group('source','H33',arm,units='capacity'),key=lambda r:r['scope'])
        assert len(src)==3
        gains=[int(r['single'])-int(r['base']) for r in src]
        joint=one('joint','H33',arm,'capacity')
        cap=one('capacity','H33',arm,'LC1')
        assert 410+sum(gains)==int(cap['upper'])==int(joint['upper'])
        assert total(src,'normal')==int(cap['normal'])==int(joint['normal'])
        assert int(joint['joint'])==int(sum(gains)>=10 and min(gains)>0 and total(src,'normal')<280)
        assert not any(nums(cap,'gap infeasible unresolved'))
        print('protected ceiling',arm,cap['upper'],gains,'normal',cap['normal'])
    for panel in ('H33','B39','X48'):
        for p in group('paid',panel,scope='LC1'):
            assert total([p],'single') == int(one('paid',panel,'O','LC1')['single'])+int(p['gain_single'])-int(p['loss_single'])
            assert sum(nums(p,'single short2 long normal repeat'))==25*int(p['files'])
            assert int(p['short2']) == int(one('paid',panel,'O','LC1')['short2'])+int(p['gain_short2'])-int(p['loss_short2'])
    actual=group('paid','H33',scope='LC1')
    for p in actual:
        arm=p['arm']
        src=group('source','H33',arm,units='paid')
        assert len(src)==3 and all(total(src,k)==int(p[k]) for k in ('single','normal','repeat'))
        g=one('guard','H33',arm,'LC1')
        if arm != 'O':
            assert int(g['unsafe'])>0 and int(one('source','H33',arm,'S19','paid')['gain'])<=0
        if arm in ('LC1','L1','L3a','V','KE','L0'):
            print('blind',arm,nums(p,'edits gain_single loss_single single normal incoming_normal'),
                  'guard lost/unsafe',nums(g,'lost_single lost_short2 lost_long unsafe'))
    print('S19 no positive raw net for',len(actual)-1,'non-O rows (includes repeated controls)')
    q=group('paid',arm='LC1',scope='LC1')
    assert len(q)==3
    print('empty-window edits/all',total(q,'empty_changed'),total(q,'edits'))
    a,b=[one('movement','H33','LC1','slot_'+s) for s in '12']
    assert int(a['adopted'])+int(b['adopted'])==int(one('paid','H33','LC1','LC1')['edits'])
    print('supported/adopted by slot',nums(a,'supported adopted'),nums(b,'supported adopted'))
    assert total(group('flow',arm='LC1',scope='LC1'),'offers')==1006
    for arm in ('LC1','five','V','KE','E4','r','r_all_fixed'):
        s = one('source','H33',arm,'S19','capacity')
        print('S19',arm, 'miss_hit/offers/net',nums(s,'miss_hit offers gain'))
    v = group('flow',arm='V',scope='LC1')
    assert [nums(one('flow',x,'V','LC1'),'offers approved') for x in ('H33','B39','X48')] == [
        [255,181],[343,261],[410,292]]
    print('V offers and approved',total(v,'offers'),total(v,'approved'))
    for panel in ('H33','B39','X48'):
        o = one('paid',panel,'O','LC1')
        a = one('paid',panel,'LC1','LC1')
        # Incoming and outgoing are point counts, distinct from event gains.
        incoming = int(a['incoming_normal'])
        outgoing = incoming+int(o['normal'])-int(a['normal'])
        assert int(a['empty_changed'])<=min(incoming,outgoing)<=max(incoming,outgoing)<=int(a['edits'])
        print(panel,'LC1 normal incoming/outgoing, normal difference',incoming,outgoing,incoming-outgoing)
    for arm in ('LC1','V','L1'):
        s=group('source','H33',arm,units='paid')
        g=one('guard','H33',arm,'LC1')
        a=one('paid','H33',arm,'LC1')
        assert total(s,'gain')==int(a['net'])
        print(arm,'leave largest gain out',int(a['net'])-max(int(r['gain']) for r in s),
              'short2 gross vs paid gain',g['added_short2'],a['gain_short2'])
    print('PASS public arithmetic only')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    validate(read(sys.argv[1]))
