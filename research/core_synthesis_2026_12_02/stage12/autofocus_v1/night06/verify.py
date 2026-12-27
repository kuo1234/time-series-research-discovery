"""Offline validation of anonymous summaries only; no data or numpy needed."""
from pathlib import Path
import hashlib,json,math

def read(name,digest):
    b=Path(__file__).with_name(name+'.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest
    return json.loads(b)

def check(a,d,r):
    assert a['decision']=={'gate':False,'cal':False}
    for key,rows in a['tables'].items():
        g,b=key.split(':');n={'MIX10-C':10,'SINGLE10-B':10,'REAL':20,'CLEAN':16,'PULSE':16,'MIX36':36}[g]
        assert len(rows)==8 and rows['G_CAL']['extra']==rows['TRUNC']['extra']
        for mode,t in rows.items():
            assert t['sent']==2*n+t['extra']==sum(t[f] for f in ['short','long','normal','extension','repeat'])
            assert t['empty']<=t['normal']<=t['normal5']<=5*t['sent'] and t['single']<=t['short']
            assert 0<=t['clean_extra']<=t['extra']<=min(n,20)*int(b)//5
            for f in ('short','single','long'):
                assert t[f]>=rows['BASE'][f]
                for ref in ('CAL','RAW'):assert t[f]-rows[ref][f]==t['gain_'+f+'_'+ref]-t['lost_'+f+'_'+ref]
    assert len(a['tables'])==12 and len(a['stress'])==2
    for rows in a['stress'].values():
        for t in rows.values():assert t['low']<=t['avg']<=t['high'] and t['wins']+t['ties']+t['losses']==100
    q=a['tables']['REAL:2'];assert q['RAW']['short']==26 and q['CAL']['short']==23 and a['stress']['2']['CAL']['losses']==100
    assert q['G_CAL']['lost_long_CAL']==1 and q['G_CAL']['lost_short_CAL']==1
    assert d['union_short']==q['RAW']['short']+q['CAL']['gain_short_RAW'] and d['union_long']==1
    assert d['min_extras_union']==d['union_short']+d['union_long']-q['BASE']['short']==7
    assert sum(d['short_hist'].values())==sum(d['long_hist'].values())==math.comb(19,9) and d['short_hist']['29']==117
    assert d['ceiling_short_with_long']==min(d['pool_short'],q['BASE']['short']+7)
    for tag in ('REAL','MIX10-C','SINGLE10-B'):
        for f in ('short','single','long'):
            t=r[tag];assert t[f]==a['tables'][tag+':2']['RAW'][f]+t['gain_'+f]-t['lost_'+f]
    for hist in r['stress'].values():assert sum(hist.values())==100
    def total(f):return sum(int(i)*n for i,n in r['stress'][f].items())
    assert total('short')==round(a['stress']['2']['RAW']['avg']*100)+total('gain_short')-total('lost_short')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    a=read('summary','c42cea67a3b3b1017cf372a7fac1eee71f5075de5097263765908a1e3874efc4')
    d=read('diagnostic','ce02ab2d08b1024367368acc86ae328ca878c42f56de19b97cbca9a56f45a29c')
    r=read('reserve','75c48dd423f24d414e42c5164f98ef8c7195744f99867b188a098794037cf1e4')
    check(a,d,r)
    for obj,k in [(a['tables']['REAL:2']['CAL'],'short'),(d['short_hist'],'29'),(r['REAL'],'lost_single')]:
        obj[k]+=1
        try:check(a,d,r)
        except AssertionError:obj[k]-=1
        else:raise RuntimeError('corruption accepted')
    print('PASS: 96 rows, partition totals, reserve, three corruptions rejected')
