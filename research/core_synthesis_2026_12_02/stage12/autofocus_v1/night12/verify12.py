"""Offline standard-library checks of the anonymous aggregate release."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('assertions required')


def read(name,script=None):
    data = json.loads((ROOT/name).read_bytes())
    if script:
        assert data['code']==sha256((ROOT/script).read_bytes()).hexdigest()
    return data


def check(r,reference):
    assert r['hit']+r['empty']==r['sent']==reference['sent']
    assert 0<=r['normal']<=61*r['sent']
    assert r['multi_single']<=r['multi']<=r['new_windows']<=r['hit']
    assert r['new_single']<=r['new_short']<=r['new_total']==r['new_short']+r['new_long']
    for key in ('short','single','long','total'):
        assert r['new_'+key]==reference['new_'+key]+r['gain_'+key]-r['lost_'+key]
        assert r['anchor_'+key]<=r['new_'+key]


def main():
    s = read('summary.json','tables12.py')
    a = read('audit.json','audit12.py')
    e = read('extra.json','extra12.py')
    lim = read('limits.json','limits12.py')
    seal = read('seal.json')
    assert seal['reverse']==seal['exploratory_reverse']==396 and seal['exposed']
    assert s['receipt']==a['receipt'] and e['seal']==lim['seal']==seal['exploratory_predictions']
    for name,n in [('U350',350),('U279',279),('OMIT30',320),('CLEAN',16)]:
        p = s['panels'][name]
        x = e['panels'][name]
        assert p['base']['files']==n and len(p['arms'])==6
        for t,arms in p['arms'].items():
            assert len(arms)==9
            for r in arms.values():
                check(r,arms['single'])
                assert r['files']==n
                if name=='CLEAN':
                    assert r['normal']==61*r['sent'] and r['hit']==0
        five = p['arms']['k5']
        for k,v in x['base'].items():
            if not k.startswith(('gain_','lost_')):
                assert v==five['m2'][k]
        for arm in ('group','context','strict'):
            r,ref = x[arm],x[arm+'_ref']
            check(r,ref)
            for z in (ref,x[arm+'_extra']):
                assert z['sent']==r['sent']>=x['base']['sent']
                assert z['lost_total']==0 and z['gain_total']==z['new_total']-x['base']['new_total']
        for arm in lim['arms']:
            for k in (1,3,5,10):
                for method in ('ink','uniform','shift'):
                    z = x[f'{arm}_{method}{k}']
                    assert z['normal']+z['hits']==z['marks']==five[arm]['sent']*k
                    assert z['total']==z['short']+z['long']<=z['hits']
                    for key in ('short','single','long','total'):
                        assert z[key]<=five[arm]['new_'+key]
        for pair,table in p.get('paired',{}).items():
            u,v = pair.split('_')
            for k,b in table.items():
                assert b['delta']==five[u][k]-five[v][k]
    p = s['panels']['U350']
    assert [p['first'][k]['hit'] for k in ('peak','width','mid')]==[296,251,252]
    assert p['first']['peak']['normal']==9138 and p['base']['left_total']==13300
    g = a['groups']
    for k,v in g['all'].items():
        assert v==g['dense'][k]+g['other'][k]==sum(g[b][k] for b in ('no_miss','empty_miss','no_empty_miss'))
    for arm,r in p['arms']['k5'].items():
        assert g['all'][arm+'_single']==r['new_single']<=g['all']['shared5']
        assert g['all'][arm+'_shared_single']==r['multi_single']+r['single_extra']
    for arm,r in lim['arms'].items():
        assert r['covered']==g['all'][arm+'_single']
        for k in (1,3,5,10):
            z = e['panels']['U350'][f'{arm}_ink{k}']
            assert z['single']==r[f'hit{k}']<=r[f'spaced{k}']<=r[f'count{k}']<=r['covered']
    print('NIGHT12: four panels, 216 review totals, 192 mark totals and singleton bounds verified')


if __name__ == '__main__':
    main()
