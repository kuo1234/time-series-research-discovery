"""Private score side only. Accept an independently recorded seal digest."""
import csv
import gzip
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path as P
import numpy as np
from scipy.special import ndtri

from seal import ARMS, N, PILOT, validate, code
from base import array, read, get, put, file, sha
from evaluate import evaluate, _bi
from locate import score
from stats10 import edges, paired

VP = P('../vit_parallel2')
SC = P('../scorecache02')
CONTROL = {'R0':'M2', 'R1':'W2_L4'}


def preflight(pin):
    s = get('sealed.json', pin)
    freeze = get('freeze.json', s['freeze'])
    assert freeze['code'] == code() and freeze['at'] <= s['at'] <= time.time()
    manifest = get('manifest.json', freeze['manifest'])
    assert s['files'].keys() == manifest['files'].keys() and s['replay'] == len(s['files']) == 350
    for k, row in s['files'].items():
        assert set(row['loc']) == {'W2', 'L6', 'L7', 'S6', 'S7'}
        assert file(P('blind')/f'{k}.npz') == manifest['files'][k]
        validate(array(P('pred')/f'{k}.npz', row['sha']))
    return s, manifest


def historical():
    tab = get(VP/'out/REAL_rank.json', 'b9363c0efdf7db2fd46358ff9d97e63dbd69322424130479811625392d019c13')
    reports = {}
    for i, h in enumerate(tab['shards']):
        root = VP/'private/REAL/jobs'/str(i)/'rank'
        rec = get(root/'receipt.json', h)
        assert rec['status'] == 'DONE' and not rec['errors']
        for k, digest in rec['files'].items():
            assert k not in reports
            reports[k] = (root/k/'result.json.gz', digest)
    return reports


def compare(a, curve, rank, events, tables):
    name = CONTROL[a]
    [prev] = [r for r in tables['files'] if r['arm'] == name and r['smooth'] == 'NONE']
    assert prev['status'] == 'OK' and prev['hash'] == sha(curve.astype('<f8').tobytes())
    for alpha, vals in zip(('0.1','0.01','0.001'), events, strict=True):
        [old] = [r for r in tables['alarms'] if r['arm'] == name and r['smooth'] == 'Bi'
                 and r['alpha'] == alpha]
        assert [old[k] for k in ('tp','fp','fn','tp11','fp11','fn11')] == vals
    return max(abs(rank[t] - prev[k]) for t, k in
               [('fast250','VUS-PR'), ('AP','AP'), ('standard','Standard-F1')])


def compute(y, w, curves, store, opening, grader, tables):
    row = dict(rank={}, events={}, cache=Counter(), error=0.)
    for family in ('R','U'):
        group = {f'R{i}': curves[f'R{i}' if i < 2 else family+str(i)] for i in range(8)}
        for policy, records in evaluate(y, group).items():
            row.setdefault(policy, {}).update({family+a[1]: v for a, v in records.items()
                                              if family == 'R' or a not in CONTROL})
    for a, x in curves.items():
        metric, status, _ = store.score(x, y, w, opening)
        assert metric and status in ('HIT','MISS')
        row['cache'][status] += 1
        z = (x-x.min()) / np.ptp(x) if np.ptp(x) else np.zeros_like(x)
        bi = _bi(x)
        masks = [bi > bi.mean() + ndtri(1-alpha) * bi.std() for alpha in (.1,.01,.001)]
        events = [edges(y, v) for v in masks]
        alarm = row['alpha'][a]
        assert events[0][1] == alarm['empty'] and np.count_nonzero(masks[0]) == alarm['points']
        tp = alarm['points'] - alarm['normal']
        rank = dict(metric, standard=float(grader.metric_PointF1(y, z, preds=None)),
                    point_fixed=float(2*tp / (y.sum()+alarm['points'])))
        if a in CONTROL:
            row['error'] = max(row['error'], compare(a, x, rank, events, tables))
        row['rank'][a], row['events'][a] = rank, events
    assert row['error'] <= 1e-9
    return row


def aggregate(rows):
    out = dict(files=len(rows), sources=len({r['source'] for r in rows}), rank=paired(rows))
    for p in ('alpha','pts','fp','locations'):
        out[p] = {}
        for a in rows[0][p]:
            counts = Counter()
            for r in rows:
                counts.update(r[p][a])
            out[p][a] = dict(counts)
    out['steps'] = {a: dict(Counter(str(r['steps'][a]) for r in rows)) for a in rows[0]['steps']}
    return out


def main(pin):
    s, m = preflight(pin)
    opening = put('opened.json', dict(sealed=pin, at=time.time()))
    links = get('links.json', get('stage.json', m['stage'])['links'])
    assert links.keys() == s['files'].keys()
    pilot = get(N/'sealed.json', PILOT)
    metadata = read('../vec870/private/list.csv', '438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe')
    meta = {r['key']: r for r in csv.DictReader(io.StringIO(metadata.decode('utf-8-sig'))) if r['scope']=='old'}
    assert len(meta) == 350 and set(meta) == {r['key'] for r in links.values()}
    truth = get(VP/'out/REAL_opened.json', '15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887')['truth']
    tables = historical()
    sys.path.insert(0, str(SC.resolve()))
    import cache
    assert file(cache.__file__) == 'f0c31b4201bb88f11f2fb66aa0b1d9eaf83ed770b7a0210aec60ba3a13338ca6'
    store = cache.Store('quick')
    grader = cache.basic_metrics.basic_metricor()
    rows, counts = {}, Counter()
    for token, link in links.items():
        item = s['files'][token]
        k = link['key']
        labels = array(VP/'private/REAL/labels'/f'{k}.npz', truth[k])
        y, w = labels['y'].astype(int), int(labels['w'])
        assert w == labels['w'] and np.array_equal(y, labels['y']) and 0 < y.sum() < len(y)
        curves = array(P('pred')/f'{token}.npz', item['sha'])
        boxes = array(P('blind')/f'{token}.npz', m['files'][token])['boxes']
        if link['pilot']:
            j = link['pilot']
            saved = pilot['files'][j]
            orig = array(N/'pred'/f'{j}.npz', saved['scores'])
            assert all(np.array_equal(curves[a], v) for a, v in orig.items())
            assert item['loc'] == get(N/'pred'/f'{j}.json', saved['points'])
        ref = json.loads(gzip.decompress(read(*tables[k])))['tables']
        row = compute(y, w, curves, store, opening, grader, ref)
        row.update(source=meta[k]['source'], outside=not int(meta[k]['overlap']),
                   pilot=bool(link['pilot']), steps=item['steps'],
                   locations=score(y, boxes, link['D'], item['loc']))
        counts.update(row['cache'])
        rows[token] = row
        if len(rows) % 25 == 0:
            print('FILES', len(rows), dict(counts))
    store.close()
    assert len(rows) == 350 and sum(counts.values()) == len(ARMS)*350
    paths = put('rows.json', rows)
    allrows = list(rows.values())
    panels = dict(U350=aggregate(allrows), U279=aggregate([r for r in allrows if r['outside']]),
                  OMIT30=aggregate([r for r in allrows if not r['pilot']]))
    assert [p['files'] for p in panels.values()] == [350,279,320]
    summary = put('summary.json', dict(panels=panels, cache=counts, max_error=max(r['error'] for r in allrows)))
    print('SCORED', put('receipt.json', dict(opening=opening, rows=paths, summary=summary, at=time.time())), summary)


if __name__ == '__main__':
    main(sys.argv[1])
