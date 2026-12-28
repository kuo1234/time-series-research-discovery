"""Offline byte checks and deterministic reduction of anonymous source totals."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import io
import json
import sys
import zipfile
import numpy as np

assert __debug__
ROOT=Path(__file__).resolve().parent
EXPORT=sys.argv[1:]==['--export']
SIZES=dict(All870=870,Tuning48=48,Full822=822,U350=350,New472=472,New248=248,Distinct=805)
ARMS=('V','ink','local','L','radius','uniform')
SOURCES={f'S{i:02d}' for i in range(23)}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def archive():
    entries=list(ROOT.rglob('*'))
    assert all(not p.is_symlink() and not p.name.startswith('.') for p in entries)
    files={p.relative_to(ROOT).as_posix():p for p in entries if p.is_file()}
    names=set()
    for line in files['SHA256SUMS'].read_text().splitlines():
        h,n=line.split('  ')
        assert n not in names and sha(files[n])==h
        names.add(n)
    assert names==files.keys()-{'SHA256SUMS'}
    if len(sys.argv)>1:
        with zipfile.ZipFile(sys.argv[1]) as z:
            prefix=ROOT.name+'/'
            assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
            assert {n for n in z.namelist() if not n.endswith('/')}=={prefix+n for n in files}
            assert all(n in (prefix,prefix+'code/') for n in z.namelist() if n.endswith('/'))
            assert all(z.read(prefix+n)==p.read_bytes() for n,p in files.items())
    print('internal SHA-256 checked:',len(names))
    meta=json.loads(files['manifest.json'].read_text())
    assert meta['D']=='NOT_RUN' and meta['requests']==0 and meta['model']==''
    assert meta['source']==sha(files['source.csv'])
    assert meta['attribution_source']==sha(files['attribution_source.csv'])
    assert meta['audit_counts']['forced_positions']==305*870
    assert set(meta['identical_to_V'].values())=={822}
    assert meta['freeze_utc']<meta['blind_utc']<meta['posted_utc']<meta['open_utc']<meta['a1_utc']<meta['analysis_utc']
    for n,h in meta['blind_code'].items():
        assert sha(files['code/'+n if n.endswith('.py') else n])==h
    costs=list(csv.DictReader(files['cost.csv'].open()))
    assert costs and all(r['status']=='NOT_RUN' and not r['model'] and
                         all(int(r[x])==0 for x in ['requests','images','tokens','gpu_seconds']) for r in costs)


def write(name,rows):
    buf=io.StringIO()
    fields=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n',restval='NA')
    w.writeheader()
    w.writerows(rows)
    p=ROOT/(name+'.csv')
    if EXPORT:
        with p.open('x') as f:
            f.write(buf.getvalue())
    else:
        assert p.read_bytes()==buf.getvalue().encode(),name


def num(x):
    v=round(float(x),10)
    return int(v) if v.is_integer() else v


def read_source():
    counts=defaultdict(dict)
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(dict)))
    lines=0
    with (ROOT/'source.csv').open() as f:
        rows=csv.reader(f)
        assert next(rows)==['panel','source','n','table','arm','measure','total']
        for p,s,n,g,a,k,x in rows:
            assert p in SIZES and s in SOURCES
            assert counts[p].setdefault(s,int(n))==int(n)>0
            v=groups[p][g,a][k]
            assert s not in v
            v[s]=float(x)
            lines+=1
    assert {p:sum(row.values()) for p,row in counts.items()}==SIZES
    return counts,groups,lines


def compute():
    counts,groups,lines=read_source()
    output=defaultdict(list)
    extra=defaultdict(dict)
    with (ROOT/'attribution_source.csv').open() as f:
        for entry in csv.DictReader(f):
            panel=entry.pop('panel')
            source=entry.pop('source')
            assert int(entry.pop('n'))==counts[panel][source] and source not in extra[panel]
            extra[panel][source]={k:int(x) for k,x in entry.items()}
    for p,n in SIZES.items():
        names=sorted(counts[p])
        size=np.array([counts[p][s] for s in names])
        m=len(names)
        data=groups[p]
        assert data.keys()==groups['Full822'].keys()
        def vec(g,a,k):
            v=data[g,a][k]
            assert v.keys()==counts[p].keys()
            x=np.array([v[s] for s in names])
            assert np.isfinite(x).all()
            return x
        totals={}
        for (g,a),fields in sorted(data.items()):
            r={k:num(vec(g,a,k).sum()) for k in fields}
            totals[g,a]=r
            output[g].append(dict(panel=p,n=n,arm=a,**r))
        def row(g,a):
            return totals[g,a]
        def cap(a):
            return row('capacity','O_safe/'+a)
        for (g,a),r in totals.items():
            if g=='paid':
                assert r['k']==n*25==r['normal']+r['repeat']+r['new']
                assert r['new']==r['single']+r['short2']+r['long']
                assert r['edits']==r['one_window']+2*r['two_window']
                assert r['one_window']+r['two_window']+r['same_windows']==5*n
                assert r['edits']==sum(r[f'window{i}_edits'] for i in range(5))
                for label in ('single','short2','long'):
                    assert np.array_equal(vec(g,a,label)-vec(g,'O',label),
                                          vec(g,a,'gain_'+label)-vec(g,a,'loss_'+label))
                if a.startswith('random_'):
                    assert r['edits']==row(g,a[7:])['edits']
                guard=row('guards',a)
                assert guard['lost_paid']==sum(guard['lost_'+k] for k in ('single','short2','long'))
            if g=='capacity':
                assert r['feasible']+r['infeasible']==n
                assert r['single']==r['base']+r['gain'] and r['gain']>=0
                assert r['normal']+r['repeat']+r['new']==25*r['feasible']
                assert r['z']==r['out_single']
                if a.startswith('O_safe/'):
                    assert r['feasible']==n and r['normal']<=row('paid','O')['normal']
                    assert r['repeat']<=row('paid','O')['repeat']
            if g=='supply':
                assert r['points']==5*n*int(a[-1])==r['known']+r['outside']
                e=row('empty',a)
                assert sum(e[k+'_windows'] for k in ('empty','covered','fresh'))==n*5
                assert r['normal']==sum(e[k+'_normal'] for k in ('empty','covered','fresh'))
                assert e['empty_normal']==e['empty_proposals'] and r['outside_single']==e['fresh_new_single']
        grid=row('index','grid')
        assert grid['files']==n==row('fixed','receipts')['verified'] and not row('fixed','receipts')['changes']
        assert grid['positions']==grid['selectable']==305*n and grid['roundtrips']==610*n
        check=row('witness_checks','solver')
        assert extra[p].keys()==counts[p].keys()
        for source,x in extra[p].items():
            assert x['proposed']==data['supply','V2']['outside_single'][source]
            assert x['second']==x['proposed']-data['supply','V1']['outside_single'][source]
            assert x['outside']==x['possible']+x['direct_spacing']+x['other_infeasible']
            assert x['possible']==data['witness_checks','solver']['possible'][source]
            for prefix in ('O','U'):
                assert x['paid_'+prefix]==data['paid',prefix+'_V2']['outside_single'][source]
                assert x[prefix+'_optimal']<=x[prefix+'_possible']<=x['proposed']-x['proposed_blocked']
        output['attribution'].append(dict(panel=p,n=n,**{k:sum(r[k] for r in extra[p].values()) for k in x}))
        assert check['files']==n and not check['timeout']
        assert check['outside']==grid['visible']-grid['represented']==check['possible']+check['individually_impossible']
        assert check['possible']==check['at_optimum']+check['only_below']
        mn,mx,z=[row('capacity','outside/'+a) for a in ('min','max','Z')]
        assert mn['single']==mx['single']==row('capacity','O_free/full')['single']
        assert check['required']<=mn['z']<=mx['z']<=z['z']<=check['possible']
        assert check['cost_of_max_Z']==mx['single']-z['single']
        assert row('near','V_nearest')['pairs']==row('paid','V')['loss_single']==row('ties','forced')['tested']
        assert row('ties','forced')['positive']+row('ties','forced')['tie']==row('ties','forced')['tested']
        assert row('near','missing_nearest')['pairs']==check['outside']
        assert cap('full')['single']==cap('U_free2')['single']>=cap('U_free1')['single']>=cap('U')['single']
        if p!='Full822':
            continue
        assert m==23 and [row('paid',a)['single'] for a in 'OVL']==[671,560,571]
        assert grid['visible']==977 and grid['represented']==752
        assert [row('capacity','O_free/'+a)['single'] for a in ('O','whole','U','one_edit','full')]==[671,690,727,760,796]
        near=row('near','V_nearest')
        assert 78<=near['d1']<=150 and 61<=data['near','V_nearest']['d1']['S22']<=63
        assert row('near','missing_nearest')['over2']>=116 and 44<=mn['z']<=mx['z']<=118
        rng=np.random.Generator(np.random.PCG64(4218430))
        w=np.array([np.bincount(a,minlength=m) for a in rng.integers(m,size=(10000,m))])
        denom=w@size
        def contrast(g,arm,ref,k):
            d=vec(g,arm,k)-vec(g,ref,k)
            eq=d/size
            positive=sorted((i for i in range(m) if d[i]>0),key=lambda i:(-d[i],names[i]))
            base=dict(panel=p,table=g,arm=arm,reference=ref,measure=k)
            lo,hi=np.quantile((w@d)/denom,[.025,.975])
            low,high=np.quantile((w@eq)/m,[.025,.975])
            output['paired'].append(dict(**base,n=n,sources=m,total=num(d.sum()),file_mean=num(d.sum()/n),
                  lo=num(lo),hi=num(hi),source_mean=num(eq.mean()),source_lo=num(low),source_hi=num(high),
                  positive=len(positive),ties=int((d==0).sum()),negative=int((d<0).sum())))
            drops={s:[i] for i,s in enumerate(names)}
            drops.update(largest=positive[:1],top3=positive[:3],
                         concentrated=[i for i,s in enumerate(names) if s in ('S17','S18','S19')])
            for label,ix in drops.items():
                left=n-sum(size[i] for i in ix)
                total=d.sum()-sum(d[i] for i in ix)
                remaining=eq.sum()-sum(eq[i] for i in ix)
                output['stress'].append(dict(**base,remove=label,removed=len(ix),n=left,total=num(total),
                                  file_mean=num(total/left),source_mean=num(remaining/(m-len(ix)))))
            return d
        for g,a in sorted(data):
            if g=='paid' and a!='O':
                refs=['O'] if a.startswith('random_') else ['O','random_'+a]
                for ref in refs:
                    for k in ('single','short2','long','normal','repeat','outside_single'):
                        contrast(g,a,ref,k)
            if g=='supply' and a[0]!='V':
                for k in ('outside_single','single','normal'):
                    contrast(g,a,'V'+a[-1],k)
            if g=='capacity' and a.startswith('O_safe/') and a!='O_safe/O':
                contrast(g,a,'O_safe/O','single')
        peers=['U_'+a+'2' for a in ARMS]
        best=max(peers,key=lambda a:cap(a)['single'])
        for a in ['U',*peers]:
            d=contrast('capacity','O_safe/full','O_safe/'+a,'single')
            assert np.all(d>=0) and np.array_equal(d,vec('capacity','O_safe/'+a,'remaining'))
            passed=d.sum()>=10 and (d>0).sum()>=3 and d.sum()>d.max()
            output['gate'].append(dict(panel=p,arm=a,primary=int(a in ('U',best)),best=int(a==best),
                single=cap(a)['single'],full=cap('full')['single'],remaining=num(d.sum()),files=cap(a)['remaining_files'],
                positive=int((d>0).sum()),drop_max=num(d.sum()-d.max()),passed=int(passed),requests=0,D='NOT_RUN'))
        print('Full822: lost',near['pairs'],'distance one',near['d1'],'outside S-max',mn['z'],mx['z'],
              'safe U / best / full',cap('U')['single'],best,cap(best)['single'],cap('full')['single'])
    for name,rows in output.items():
        write(name,rows)
    print(lines,'source totals;',len(output['paired']),'paired contrasts;',len(output['stress']),'stress rows')


if __name__=='__main__':
    if not EXPORT:
        archive()
    compute()
