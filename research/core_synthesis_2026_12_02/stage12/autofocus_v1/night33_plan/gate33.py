"""Pilot expansion only. The trusted evaluator attests roster and raw receipts."""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from experts33 import check

BRANCHES = ('MIX', 'NEST', 'CONTEXT', 'HIGH60', 'SPLIT')
COST_FIELDS = ('real', 'pad', 'white', 'repeat')
EFFECT_FIELDS = ('gain', 'lost', 'long_lost', 'short_lost', 'normal_before', 'normal_after')


def marks(score, centers):
    # One seat per requested atom, tie closest to the middle, then earlier.
    offsets = np.array([-1,0,-2,1,-3,2,-4,3])
    ix = centers[:,None]+offsets
    return centers+offsets[score[ix].argmax(axis=1)]


def count(r, key):
    n = r[key]
    check(type(n) is int and n >= 0, key)
    return n


def number(r, key):
    v = r[key]
    check(type(v) in (float,int) and math.isfinite(v) and abs(v) <= 1, key)
    return v


def slots(bill):
    check(set(bill) == set(COST_FIELDS), 'bill fields')
    return sum(count(bill,k) for k in COST_FIELDS)


def assess(r, seats, cost, base_cost):
    for k in EFFECT_FIELDS:
        count(r,k)
    check(r['gain']+r['normal_after'] <= seats and r['lost']+r['normal_before'] <= seats
          and max(r[k] for k in EFFECT_FIELDS) <= seats, 'marker overcount')
    net = r['gain']-r['lost']
    rate = 1000*net/cost if cost else None
    dv, dap = number(r,'dv'), number(r,'dap')
    guard = (r['long_lost'] == r['short_lost'] == 0 and
             r['normal_after'] <= r['normal_before'])
    price = .1 * cost / base_cost
    return dict(slots=cost, net=net, net_per_1000=rate, dv=dv, required_dv=price,
                hint=bool(cost and guard and rate >= 2),
                rank=bool(cost and guard and net >= 0 and dv >= price and dap >= 0))


def lane(arm, r, base_cost):
    check(r['verified'] is True, 'unsealed result')
    if arm in ('MIX','NEST'):
        dv, dap, equal = (number(r,k) for k in ('dv','dap','equal_dv'))
        rank = dv >= .003 and dap >= 0 and equal > 0
        if arm == 'MIX':
            return dict(allow=rank, dv=dv)
        check(count(r,'extra_images') == 0, 'NEST cannot buy images')
        h = r['cells']
        seats = count(h,'seats')
        check(count(h,'files') == 350 and seats <= 4*350, 'cell denominator')
        short = h['short']
        check(set(short)=={'MIX','NEST','INTRA_ONLY','SHIFT_CHILD'} and
              all(count(short,k) <= 8*seats for k in short), 'short counts')
        check(count(h,'gain') <= short['NEST'] and count(h,'lost') <= short['MIX']
              and h['gain']-h['lost']==short['NEST']-short['MIX'], 'paired counts')
        check(count(h,'positive_sources') <= min(h['gain'],23)
              and count(h,'long_lost') <= 2*seats and
              max(count(h,'normal_before'),count(h,'normal_after')) <= 8*seats,
              'cell receipts')
        hint = (short['NEST'] > max(short[k] for k in short if k!='NEST')
                and h['positive_sources'] >= 2 and h['long_lost'] == 0
                and h['normal_after'] <= h['normal_before'])
        return dict(allow=rank or hint, rank=rank, hint=hint, dv=dv,
                    net=h['gain']-h['lost'])
    seats = count(r,'seats')
    cap = 4 if arm == 'CONTEXT' else 2
    check(seats <= cap*350 and count(r['pair'],'real') == seats*2, 'paired images')
    cost = slots(r['pair'])
    check(seats or not cost, 'empty charge')
    added = 0
    if arm == 'SPLIT':
        added = slots(r['third'])
        check(count(r['third'],'real') <= seats and
              (r['third']['real'] or not added), 'third images')
    total = assess(r['total'], seats, cost+added, base_cost)
    refs = ['mirror','W90','W120','W180'] if arm == 'CONTEXT' else ['mirror','HIGH90']
    check(set(r['refs']) == set(refs), 'controls')
    # Compare fixed controls at matched seats. For SPLIT the additional payment
    # is separately tested against the unmodified two-view parent.
    for ref in refs:
        c = r['refs'][ref]
        check(count(c,'exact') <= seats, 'reference count')
        total['hint'] &= r['total']['gain']-r['total']['lost']+count(r,'old_exact') > c['exact']
        total['rank'] &= total['dv'] > number(c,'dv')
    check(count(r,'old_exact') <= seats and r['total']['lost'] <= r['old_exact']
          and r['total']['gain'] <= seats-r['old_exact'], 'exact conservation')
    if arm == 'SPLIT':
        step = assess(r['step'], r['third']['real'], added, base_cost)
        final_exact = r['old_exact'] + total['net']
        check(r['step']['gain'] <= final_exact and r['step']['lost'] <= seats-final_exact,
              'third conservation')
        total['step'] = step
        for key in ('hint','rank'):
            total[key] &= step[key]
    total['allow'] = total['hint'] or total['rank']
    return total


def decide(data, root):
    check(re.fullmatch('[a-f0-9]{64}',root) and data['root'] == root, 'pilot root')
    check(data['scope'] == 'U350' and data['files'] == 350 and
          data['protocol'] == 'TSB_AD_1.5_NONE_opt250' and
          abs(number(data,'res_rx')-.717790778948982) < 1e-9, 'U350 baseline')
    base_cost = slots(data['base'])
    check(0 < data['base']['real'] < 280131 and data['verified'] is True, 'W240 receipt')
    check(set(data['branches']) <= set(BRANCHES), 'unknown branch')
    result = {}
    for arm in BRANCHES:
        row = data['branches'].get(arm)
        if row is None:
            result[arm] = dict(allow=False,reason='NO_RECEIPT')
            continue
        try:
            result[arm] = lane(arm, row, base_cost)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            result[arm] = dict(allow=False,reason='INVALID '+str(exc))
    return result


def ready(done, permits):
    import csv
    with Path(__file__).with_name('jobs.csv').open() as f:
        jobs = list(csv.DictReader(f))
    dependencies = {j['job']:set(filter(None,j['needs'].split('|'))) for j in jobs}
    check(len(set(done)) == len(done) and set(done) <= dependencies.keys(), 'jobs')
    check(len(dependencies)==len(jobs) and len({j['artifact'] for j in jobs})==len(jobs),
          'duplicate job or artifact')
    seen = set()
    while seen != dependencies.keys():
        nxt = {k for k,v in dependencies.items() if k not in seen and v <= seen}
        check(nxt, 'invalid dependencies')
        seen.update(nxt)
    check(all(dependencies[k] <= set(done) for k in done), 'incomplete prerequisites')
    actions = {}
    for j in jobs:
        key, requires = j['job'], j['permit']
        if key in done or not dependencies[key] <= set(done):
            continue
        if not requires:
            actions[key] = 'READY'
        elif permits is None:
            actions[key] = 'WAIT_RECEIPT'
        elif any(permits[a]['allow'] for a in requires.split('|')):
            actions[key] = 'READY'
        else:
            actions[key] = 'NOT_RUN'
    return actions


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('done', nargs='*', help='accepted or terminal job receipts')
    p.add_argument('--receipt', type=Path)
    p.add_argument('--root')
    a = p.parse_args()
    check(bool(a.receipt)==bool(a.root), 'receipt and root together')
    result = decide(json.loads(a.receipt.read_text()),a.root) if a.receipt else None
    print(json.dumps(dict(root=a.root, decisions=result, actions=ready(a.done,result)),indent=2))
