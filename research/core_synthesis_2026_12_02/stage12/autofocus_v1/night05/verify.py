"""Standard library audit of the published aggregates, not private-event replay."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent

def load(name,pin):
    data=(root/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=pin:raise ValueError(name)
    return json.loads(data)

def verify(s,e):
    assert s['matched']==2040 and s['passed'] is False
    assert set(s['panels'])==set(e)=={'MIX10-C','SINGLE10-B','MIXED20'}
    for group,arms in s['panels'].items():
        n=20 if group=='MIXED20' else 10
        base=arms['EDGE2'];extra=e[group]['rows']
        assert len(arms)==len(extra)==9 and base==dict(extra['EDGE2'],capacity=0)
        assert e[group]['minimum']==[{'2':n}]*4
        for rows in (arms,extra):
            for k,q in rows.items():
                inc=int(k[-1]) if rows is extra and k!='EDGE2' else 0
                assert q['sent']==2*n+inc==sum(q[t] for t in ['short','long','normal','extension','repeat'])
                for f in ('short','single','long'):
                    assert q[f]-base[f]==q['gain_'+f]-q['lost_'+f]
                assert q['lost_all']==q['lost_ext']+q['lost_short']+q['lost_long']
                assert q['single']<=q['short'] and q['empty']<=q['normal']<=q['normal5']<=5*q['sent']
                if inc:assert not(q['lost_all'] or q['removed'])
        for k in ['LONG','SAFE','STRICT','FLOOR','FOUR','OUT']:
            assert not (arms[k]['capacity'] or arms[k]['outside_exposed'])
        assert arms['SAFE']==base
    assert s['stress']['FREE']['retain']==0 and s['stress']['SAFE']['retain']==100
    q=e['MIXED20']['rows']['FOUR4'];assert (q['short'],q['single'],q['normal'],q['normal5'])==(25,13,19,163)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    s=load('summary.json','c02b6d0fc89887072174a870bc4519fd8eca2f8c5ccf69fcb45e5364359e8ff8')
    e=load('extra.json','62bc41e2020ceed1a3c0a4b8e52c3ae7091b9f1142cb56ac740ea50a014ed0b5')
    verify(s,e);e['MIXED20']['rows']['FOUR4']['short']+=1
    try:verify(s,e)
    except AssertionError:print('PASS: both aggregate reports; altered count rejected')
    else:raise RuntimeError('accepted corruption')
