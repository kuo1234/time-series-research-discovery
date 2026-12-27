"""Offline tests on aggregate data only, no private records or packages."""
import json,hashlib
from pathlib import Path

def read(name):
    b=Path(__file__).with_name(name+'.json').read_bytes()
    pins=json.loads(Path(__file__).with_name('pins.json').read_bytes())
    assert hashlib.sha256(b).hexdigest()==pins[name]
    return json.loads(b)

def check(a,d):
    trace=read('attribution')
    assert a['cost']['masked']+a['cost']['w240']+a['cost']['w480']==29590
    for g,q in list(trace['rows'].items())+[('stress',trace['stress'])]:
        data=a['stress'] if g=='stress' else a['tables'][g]['arms']
        for target in ('long','short','single'):
            assert q['deep_'+target]==data['L_RAW'][target]
            assert abs(q['added_branch_'+target]+q['added_filler_'+target]-q['displaced_'+target]-(data['L_RAW'][target]-data['RAW'][target]))<1e-8
            assert abs(q['extra_gain_'+target]-q['extra_loss_'+target]-(data['EXTRA'][target]-data['MORE_RAW'][target]))<1e-8
    assert set(a['tables'])=={'REAL30','OLD20','MIX10-C','SINGLE10-B','CLEAN','LONG10'} and 0<=a['accepted']<=300
    for group,table in a['tables'].items():
        arms=table['arms'];n=table['den']['files'];b=2*n//5;assert len(arms)==11
        for name,x in arms.items():
            assert x['extra']==(0 if name=='BASE' else b+b//4 if name in ('EXTRA','MORE_RAW') else b)
            assert x['sent']==2*n+x['extra']==sum(x[k] for k in ('short','long','extension','repeat','normal'))
            assert x['empty']<=x['normal']<=x['normal5']<=x['sent']*5 and x['single']<=x['short']
            for f in ('short','long','single'):
                assert x[f]>=arms['BASE'][f] and x[f]-arms['RAW'][f]==x['gain_'+f]-x['lost_'+f]
            if name in ('SAFE','EXTRA','MORE_RAW'):assert not x['lost_long'] and not x['lost_touched_long']
            if name in ('EXTRA','MORE_RAW'):assert not x['lost_short']
        assert arms['SAFE']==arms['DUAL' if table['safe_accepted'] else 'RAW']
    for g,t in d.items():
        assert t['isolated']<=t['raw_slots'] and t['files']==a['tables'][g]['den']['files']
        assert t.get('uncovered',0)==a['tables'][g]['den']['uncovered_long']
        assert t.get('base',0)==a['tables'][g]['arms']['BASE']['long']
        assert t.get('deep',0)<=t.get('legal',0)<=t.get('uncovered',0)-t.get('base',0)
        assert t.get('both',0)<=t.get('union',0)<=t.get('uncovered',0)-t.get('base',0)
    assert a['tables']['LONG10']['den']['uncovered_long']==17 and a['tables']['OLD20']['arms']['RAW']['short']==26
    st=a['stress'];assert len(st)==11
    for name,t in st.items():
        assert t['short_wins']+t['short_losses']<=100 and 0<=t['dropped_long']<=100
        assert abs(t['short']-st['RAW']['short']-t['gain_short']+t['lost_short'])<1e-8
        if name in ('SAFE','EXTRA','MORE_RAW'):assert t['dropped_long']==0
    r=a['tables']['REAL30']['arms'];x=r['DUAL'];y=r['RAW'];ls=a['tables']['LONG10']['arms']
    assert a['decision']==(x['short']>y['short'] and not(x['lost_long'] or x['lost_touched_long'] or x['lost_single']) and all(x[k]<=y[k] for k in ('normal','normal5')) and st['DUAL']['short']>st['RAW']['short'] and not st['DUAL']['dropped_long'] and ls['DUAL']['long']>ls['RAW']['long'])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    a=read('summary');d=read('audit');check(a,d)
    for obj,key in [(a['tables']['REAL30']['arms']['DUAL'],'short'),(a['stress']['SAFE'],'dropped_long'),(d['LONG10'],'uncovered')]:
        obj[key]+=1
        try:check(a,d)
        except AssertionError:obj[key]-=1
        else:raise ValueError('corruption passed')
    print('PASS: 66 main rows, 11 stress summaries, capacity checks and 3 bad edits rejected')
