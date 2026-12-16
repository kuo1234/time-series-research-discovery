"""Standard library: replay all common windows, tabulate SOFT sensitivity."""
import csv, json, gzip, hashlib, struct
from pathlib import Path
from statistics import mean

def read(name):
    with open(name+'.csv') as f:
        rows={}
        for r in csv.DictReader(f):
            key=(r['id'],r['rep'],r['arm'])
            if key in rows: raise ValueError(f'{name}: duplicate {key}')
            rows[key]=r
        return rows

original=read('b_events')
expected={**original,**read('fusion')}
for name,m in json.loads(Path('windows/index.json').read_text()).items():
    raw=gzip.decompress(Path('windows',name+'.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==m['sha256']
    n=m['n']; assert len(raw)==8*n*len(m['arms'])
    for i,arm in enumerate(m['arms']):
        r=expected.pop((m['id'],name[4:],arm)); scores=struct.unpack_from(f'<{n}d',raw,i*n*8)
        chosen=[]; blocked=set()
        for j in sorted(range(n),key=lambda j:-scores[j]):
            if j in blocked: continue
            chosen.append(j*60);blocked.update([j-1,j+1])
            if len(chosen)==(n+99)//100: break
        assert ','.join(map(str,chosen))==r['selected']
assert not expected
own=read('sensitivity')
series=list(csv.DictReader(open('../A/series.csv')))
ids=[r['id'] for r in series if r['layer']!='診斷']
index=json.loads(Path('windows/index.json').read_text())
lambdas=('0','0.25','0.5','1','2','4')
required={(r['id'],rep,'SOFT'+l) for r in series for rep in ('W240-L6','C15-L6','W240-L12h') for l in lambdas}
if set(own)!=required:
    raise ValueError(f'sensitivity missing {required-set(own)}, unexpected {set(own)-required}')
for (sid,rep,arm),row in own.items():
    m=index[sid.split('::')[1][:3]+'_'+rep]
    assert m['id']==sid and float(row['shared'])==m['m0']
    assert float(row['own'])==float(own[sid,rep,'SOFT0']['own'])
    assert len(row['selected'].split(','))==(m['n']+99)//100 and row['hit'] in ('0','1')
    if arm=='SOFT0':
        ref=original[sid,rep,arm]
        assert all(row[k]==ref[k] for k in ('selected','hit','t99_fp_points','false_alarms_in_budget'))
lines=['# SOFT 尺度敏感度（共用 L12 → 自定；11 條等權）','',
       'L12 自定即原結果。λ=0 為同表示不限位置；完整逐件見 sensitivity.csv、b_events.csv。','',
       '|表示|λ|中|自定新增|自定流失|AP|VUS-PR|p99 正常點率 %|','|---|---|---|---|---|---|---|---|']
for rep in ('W240','C15','W240-L6','C15-L6','W240-L12h'):
    for l in lambdas:
        keys=[(s,rep,'SOFT'+l) for s in ids]
        a,b=([d[k] for k in keys] for d in (original,own if '-' in rep else original))
        def hits(rows): return {r['id'].split('::')[1][:3] for r in rows if int(r['hit'])}
        u,v=hits(a),hits(b)
        values=['→'.join(f'{mean(float(r[k]) for r in rows)/den:.4f}' for rows in (a,b)) for k,den in [('AUC',1),('VUS',1),('t99_fp_per10k',100)]]
        lines.append('|'+'|'.join([rep,l,f'{len(u)}→{len(v)}',' '.join(sorted(v-u)) or '—',' '.join(sorted(u-v)) or '—',*values])+'|')
Path('sensitivity.md').write_text('\n'.join(lines)+'\n')
print('2532 rankings verified')
