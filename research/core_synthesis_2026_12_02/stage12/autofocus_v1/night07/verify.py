"""Public aggregate audit. No access to labels, per-case predictions or images."""
from pathlib import Path
from math import comb,isfinite
import hashlib,json

def load(name,pin):
    b=Path(__file__).with_name(name+'.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()==pin
    return json.loads(b)

def check(a,d):
    assert len(a['tables'])==12 and len(d)==8
    for key,q in a['tables'].items():
        g,b=key.split(':');n={'REAL':20,'MIX36':36,'MIX10-C':10,'SINGLE10-B':10,'PULSE':16,'CLEAN':16}[g]
        assert len(q)==12
        for m,t in q.items():
            assert t['extra']==(0 if m=='BASE' else min(n,20)*int(b)//5)
            assert t['sent']==2*n+t['extra']==sum(t[f] for f in ['short','long','extension','repeat','normal'])
            assert t['empty']<=t['normal']<=t['normal5']<=5*t['sent'] and t['single']<=t['short']
            for ref in ('RAW','FUSE'):
                for f in ('short','long','single'):
                    assert t[f]>=q['BASE'][f] and t[f]-q[ref][f]==t['gain_'+f+'_'+ref]-t['lost_'+f+'_'+ref]
    for g,z in a['quality'].items():
        assert z['queries']==(40 if g=='real' else 32) and 0<=z['fallback']<=z['queries']
        for w in ('small','wide'):
            assert z[w]['NN']['same_nn']==z['queries']
            for t in z[w].values():assert all(0<=t[f]<=2 and isfinite(t[f]) for f in ['bank','target','residual'])
    v=a['quality']['real'];assert all(v[w]['PIX']['bank']<v[w]['NN']['bank']<v[w]['MID']['bank'] for w in ('small','wide'))
    q=a['tables']['REAL:2'];assert q['FUSE']['short']==q['F_MID']['short']==27 and q['RAW']['short']==26 and q['INK']['short']==28
    assert a['decision']==dict(bank=False,selector=False)
    c=a['cost'];assert c['rendered']==11704 and c['masked']+c['original']+c['replaced']==5956
    for rows in a['stress'].values():
        assert len(rows)==12
        for row in rows.values():assert row['low']<=row['avg']<=row['high'] and row['wins']+row['ties']+row['losses']==100
    n=comb(19,9)
    for m,rows in d.items():
        for f in ('short','single','long'):
            r=rows[f];assert sum(r['hist'].values())==n and sum(int(k)*v for k,v in r['hist'].items())==r['total']
            assert r['wins']<=r['gained']<=n and r['losses']<=r['dropped']<=n and r['wins']+r['losses']<=n
            if f=='long':assert r['total']==d['RAW'][f]['total']+r['gained']-r['dropped']==r['hist'].get('1',0)
    assert d['RAW']['short']['hist']=={'25':4380,'26':58887,'27':28060,'28':934,'29':117}
    assert d['RAW']['long']['total']==13585 and d['FUSE']['long']['dropped']==11390

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    a=load('summary','fcc2a4eb6112f7541d7f4e8fb0aee8c8fedc633b2e1db49724bf0d351bce3d76')
    d=load('splits','b24134bf892380b35601ddee4260580e3033c03946a28fa6c17d60e61401cb2f')
    check(a,d)
    for obj,k in [(a['tables']['REAL:2']['RAW'],'short'),(d['FUSE']['long'],'dropped'),(a['cost'],'masked'),(a['quality']['real']['small']['PIX'],'bank')]:
        orig=obj[k];obj[k]+=1
        try:check(a,d)
        except AssertionError:obj[k]=orig
        else:raise RuntimeError('corruption accepted')
    print('PASS 144 rows, cost, quality, 8 exhaustive comparisons, 4 corruptions rejected')
