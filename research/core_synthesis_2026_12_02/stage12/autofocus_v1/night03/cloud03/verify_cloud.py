from pathlib import Path as P
import json,sys,hashlib
if not __debug__:raise RuntimeError('enable assertions')
r=P(sys.argv[1]);p=r/'cloud_report.json';assert hashlib.sha256(p.read_bytes()).hexdigest()=='ea6a90902902ea869db54ce5155d2363821bdeeb88348ada92cd5059349621a0';groups=json.loads(p.read_bytes())
# Pinned PR 131 extension.csv (RUN_90_G_APPEND) and influence.csv, independent random draws excluded.
expected={'MIX10':(184,4,41,0,28,63,3),'SINGLE10':(149,7,53,29,1,95,1),'MIX10-B':(222,8,47,2,14,129,3)}
night=json.loads((r/'report.json').read_bytes())['panels'];assert set(groups)==set(expected)|set(night)
for p,z in groups.items():
    r=z['arms'];d=r['D'];t=r['RUN'];m=r['RAW'];assert r.keys()=={'D','GAIN','RUN','RAW'}
    for a in r.values():
        assert a['K']==d['K']==a['hit_s']+a['hit_l']+a['normal']+a['dup'] and not a['lost_l']
        for g in 'sil':assert a['hit_'+g]-d['hit_'+g]==a['gain_'+g]-a['lost_'+g]
    assert m['moves']==t['moves'] and t['hit_s']-m['hit_s']==z['paired']['only_run']-z['paired']['only_raw']
    if p in expected:assert expected[p]==tuple(t[key] for key in ('K','moves','hit_s','hit_i','hit_l','normal'))+(m['hit_s']-d['hit_s'],)
    else:
        for a in ('D','GAIN'):assert all(night[p]['arms'][a][key]==value for key,value in r[a].items())
    assert not(t['normal_up'] or t['lost_s']) and z['loo_min']['RAW']==0 and not z['passed']
print('PASS 3 cloud panel baselines / 2 additional panels / all raw and source gates STOP')
