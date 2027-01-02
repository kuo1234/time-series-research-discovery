"""Offline aggregate consistency checks. Does not require the private label store."""
import json
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(p, pin=None):
    raw = (HERE/p).read_bytes()
    if pin:
        assert hashlib.sha256(raw).hexdigest() == pin
    return json.loads(raw)


def check(p):
    alarms, reviews = p['alarms'],p['reviews']
    assert len(alarms) == 32 and len(reviews) == 9
    b = alarms['M2']
    for a,r in alarms.items():
        assert all(type(v) is int and v >= 0 for v in r.values())
        assert r['boxes'] == r['hit_boxes']+r['empty'] == r['peak_hits']+r['peak_normal']
        assert r['points'] == r['normal']+r['tp_points']
        assert r['tp11']+r['fp11'] == r['boxes']
        assert r['tp11'] <= r['hit_boxes'] <= r['edges']
        assert r['tp11']+r['fn11'] == r['truth_long']+r['truth_short'] == r['long']+r['short']+r['missed']
        assert r['max_lost_long'] <= r['lost_long_points']
        assert r['lost_files_long'] <= r['lost_long'] and 61*r['lost_long'] <= r['lost_long_points']
        assert r['lost_long'] <= r['lost_long_covered'] <= r['lost_long_points']
        for g in ('short','single','long'):
            assert r[g] == b[g]+r['gain_'+g]-r['lost_'+g]
            assert r['peak_'+g] <= r[g] <= r['truth_'+g] == b['truth_'+g]
        if a.startswith('X'):
            assert r['hit_boxes'] == b['hit_boxes']+r['added_hit']-r['removed_hit']
            assert r['added_hit'] <= r['added_boxes'] <= r['changed']
            assert r['points'] <= b['points']
        if a.startswith('Y_') or a.startswith('X') and a != 'Xdrop':
            assert r['boxes'] == b['boxes']
        if a.startswith(('P_','Y_')) or a.startswith('X') and a not in ('Xshort','Xdrop'):
            assert r['points'] == b['points']
        if a.startswith('F_'):
            assert r['normal'] == b['normal']
        if 'paired' in p:
            s = p['paired']['alarm'][a]
            assert abs(s['precision']['mean']-r['hit_boxes']/r['boxes']) < 1e-12
            assert abs(s['recall']['mean']-(r['long']+r['short'])/(r['truth_long']+r['truth_short'])) < 1e-12
    assert alarms['Xpoints']['changed'] == alarms['Xw2']['changed']
    for a,r in reviews.items():
        if a == 'funnel':
            continue
        assert r['sent'] == r['ref_sent'] == r['normal']+r['center_hit'] == r['empty']+r['hit5']
        assert r['sent'] == sum(r[t] for t in ('total','extension','repeat','D_repeat','normal'))
        assert r['D_lost_total'] == 0 and r['D_sent'] == reviews['L6']['D_sent']
        assert r['normal'] >= r['empty'] and 5*r['empty'] <= r['normal5'] <= 5*r['sent']
        for g in ('short','single','long','total'):
            assert r[g] == reviews['L6'][g]+r['gain_'+g]-r['lost_'+g]
            assert r[g] == r['ref_'+g]+r['w2_gain_'+g]-r['w2_lost_'+g]
        if a in ('fill','neighbor'):
            assert r['lost_total'] == 0 and r['sent'] >= reviews['L6']['sent']
    assert reviews['W2']['sent'] == reviews['equal']['sent'] == reviews['L6']['sent']
    for f in (reviews['funnel'],p['both_zero'],p['idle']):
        if not f:
            continue
        assert sum(v for k,v in f.items() if k.startswith('stage_')) == f['files']
        assert f['first_rejected']+f['first_sent'] == f['stage_first']
        for g in ('total','short','single','long'):
            assert f['remaining_'+g] >= f['geom_'+g] >= f['pool_'+g] >= f['first_'+g]
            assert f['first_'+g] == f['gate_'+g]+f['rejected_'+g]


def main():
    receipt = read('receipt.json')
    s = read('summary.json',receipt['summary'])
    native = read('native.json',receipt['native'])
    audit = read('audit.json',receipt['audit'])
    follow = read('follow.json',receipt['follow'])
    fs = read('follow_seal_public.json')
    assert audit['receipt'] == s['receipt'] and fs['prior_summary'] == receipt['summary']
    assert follow['seal'] == fs['decisions']
    for row,name in [(audit,'audit11.py'),(native,'native11.py'),(s,'tables11.py'),(follow,'follow11.py')]:
        assert row['code'] == hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    old = read('../night10/universe/summary.json','2b16f18823b091a96c3fb6c35c57d9a08bbb5b60c9d81379ac3664d78590dc02')
    assert s['cache']['NO_CLASS'] == 128 and sum(s['cache'].values()) == 366*8
    for name,n in [('U350',350),('U279',279),('OMIT30',320),('CLEAN',16)]:
        p = s['panels'][name]
        assert p['files'] == n
        check(p)
        h = follow['panels'][name]
        b,t = p['alarms']['M2'],h['counts']
        assert t['boxes'] == b['boxes'] == t['hit_boxes'] + t['empty']
        assert t['points'] == b['points'] == t['normal'] + t['tp_points']
        for g in ('single','short','long'):
            assert t[g] == b[g]+t['gain_'+g]-t['lost_'+g]
        if name == 'CLEAN':
            continue
        for k,v in h['paired'].items():
            assert abs(v['mean']-v['delta']-p['paired']['alarm']['M2'][k]['mean']) <= 1e-12
        assert abs(h['paired']['precision']['mean']-t['hit_boxes']/t['boxes']) < 1e-12
        assert abs(h['paired']['recall']['mean']-(t['short']+t['long'])/(t['truth_short']+t['truth_long'])) < 1e-12
        for a in ('M2','R1','R6','R7','U2'):
            prev = old['panels'][name]['rank']['R0' if a == 'M2' else a]
            for group,m,v in [('rank','fast250','fast250'),('rank','AP','AP'),('alarm','point','point_fixed'),
                              ('alarm','author','author_fixed'),('alarm','one','one_fixed')]:
                assert abs(p['paired'][group][a][m]['mean']-prev[v]['mean']) < 1e-12
    u = s['panels']['U350']
    assert u['both_zero']['files'] == 197 and u['reviews']['L6']['D_sent'] == 5551
    for a,f in [('all',u['reviews']['funnel']),('both_zero',u['both_zero']),('idle',u['idle'])]:
        v = audit[a]
        assert v['accessible5'] == f['pool_total'] and v['oracle5'] >= f['first_total']
        for k in '135':
            assert v['accessible'+k] >= v['oracle'+k] >= v['equal'+k]
    assert set(native['arms']) == {'U2','N2'}
    for a,v in native['arms'].items():
        assert v['files'] == 350 and v['max_error'] <= 1e-9
        assert abs(v['vus']-u['paired']['rank'][a]['fast250']['mean']) <= 1e-9
    print('Checked 128 alarm, 32 review and 4 follow-up rows, funnels, 75 historical values and two native summaries.')


if __name__ == '__main__':
    main()
