"""Offline reconstruction from anonymous source totals. Requires NumPy."""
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
SIZES=dict(All870=870,Tuning48=48,Full822=822,U350=350,New472=472,New248=248,Distinct=805,Zero=806)


def archive():
    entries=list(ROOT.rglob('*'))
    assert not any(p.is_symlink() for p in entries)
    files={p.relative_to(ROOT).as_posix():p for p in entries if p.is_file()}
    names=set()
    for line in files['SHA256SUMS'].read_text().splitlines():
        h,n=line.split('  ')
        assert n not in names and hashlib.sha256(files[n].read_bytes()).hexdigest()==h
        names.add(n)
    assert names==files.keys()-{'SHA256SUMS'}
    if len(sys.argv)>1:
        with zipfile.ZipFile(sys.argv[1]) as z:
            assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
            prefix=ROOT.name+'/'
            assert {n for n in z.namelist() if not n.endswith('/')}=={prefix+n for n in files}
            assert all(n in (prefix,prefix+'code/') for n in z.namelist() if n.endswith('/'))
            assert all(z.read(prefix+n)==p.read_bytes() for n,p in files.items())
    print('checked internal SHA-256:',len(names))
    meta=json.loads(files['manifest.json'].read_text())
    assert meta['P4']=='PASS' and meta['V4']==meta['D4']=='NOT_RUN'
    for key in ('views','natural','cost'):
        rows=list(csv.DictReader(files[key+'.csv'].open()))
        assert rows and all(r['status']=='NOT_RUN' and r['reason'] for r in rows)
        if key=='cost':
            assert all(int(r[f])==0 for r in rows for f in ('requests','images','tokens','gpu_seconds'))


def match(name,text):
    if EXPORT:
        with (ROOT/name).open('x') as f:
            f.write(text)
    else:
        assert (ROOT/name).read_text()==text,name


def write(name,records):
    buf=io.StringIO()
    keys=list(dict.fromkeys(k for row in records for k in row))
    w=csv.DictWriter(buf,fieldnames=keys,restval='NA',lineterminator='\n')
    w.writeheader()
    w.writerows(records)
    match(name+'.csv',buf.getvalue())


def num(x):
    x=round(float(x),10)
    return int(x) if x.is_integer() else x


def ratio(x,y):
    return num(x/y) if y else 'NA'


def compute():
    counts=defaultdict(dict)
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(dict)))
    lines=0
    with (ROOT/'cluster.csv').open() as f:
        for p,s,n,g,a,k,x in list_header(f):
            assert p in SIZES and s.startswith('S') and s[1:].isdigit() and np.isfinite(float(x))
            assert counts[p].setdefault(s,int(n))==int(n)>0
            v=groups[p][g,a][k]
            assert s not in v
            v[s]=float(x)
            lines+=1
    assert {p:sum(row.values()) for p,row in counts.items()}==SIZES
    output=defaultdict(list)
    summary={}
    for p,n in SIZES.items():
        names=sorted(counts[p])
        size=np.array([counts[p][s] for s in names])
        m=len(names)
        def vector(g,a,k):
            v=groups[p][g,a][k]
            assert v.keys()==counts[p].keys()
            return np.array([v[s] for s in names])
        def total(g,a,k):
            return num(vector(g,a,k).sum())
        totals={}
        rng=np.random.Generator(np.random.PCG64(4218430))
        w=np.array([np.bincount(row,minlength=m) for row in rng.integers(m,size=(10000,m))])
        boot_size=w@size

        def contrast(g,a,ref,k,diff):
            # Remove floating residuals when two fractional expectations tie.
            diff=np.round(diff,9)
            positive=sorted((i for i in range(m) if diff[i]>0),key=lambda i:(-diff[i],names[i]))
            key=dict(panel=p,table=g,arm=a,reference=ref,measure=k)
            eq=diff/size
            def interval(d):
                if m<2:
                    return 'NA','NA'
                return tuple(map(num,np.quantile(d,[.025,.975],method='linear')))
            low,high=interval((w@diff)/boot_size)
            slow,shigh=interval((w@eq)/m)
            output['paired'].append(dict(**key,n=n,sources=m,total=num(diff.sum()),file_mean=num(diff.sum()/n),
                  lo=low,hi=high,source_mean=num(eq.mean()),source_lo=slow,source_hi=shigh,
                  wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum())))
            drops={s:[i] for i,s in enumerate(names)}
            drops.update(largest=positive[:1],top3=positive[:3],
                         concentrated=[i for i,s in enumerate(names) if s in ('S17','S18','S19')])
            for tag,ix in drops.items():
                left=n-sum(size[i] for i in ix)
                d=diff.sum()-sum(diff[i] for i in ix)
                remaining=eq.sum()-sum(eq[i] for i in ix)
                output['stress'].append(dict(**key,remove=tag,removed=len(ix),n=left,total=num(d),
                                          file_mean=ratio(d,left),source_mean=ratio(remaining,m-len(ix))))

        for (g,a),fields in sorted(groups[p].items()):
            r={k:total(g,a,k) for k in fields}
            totals[g,a]=r
            if g=='dense':
                for i in range(4):
                    r['rate'+str(i)]=ratio(r['both'+str(i)],r['pair'+str(i)])
            if g=='reduced':
                r['loss_per_saved']=ratio(r['lost_paid'],r['saved'])
            if g=='safety' and a=='fixed':
                assert r['verified']==n and not r['changes']
                r['vus_mean']=num(r['vus']/n)
                r['author_mean']=num(r['author']/n)
            if g=='capacity':
                assert r['feasible']+r['infeasible']+r['timeout']==n
                assert r['single']==r['base_O']+r['gain_O']
                if a.endswith('_OV'):
                    assert r['single']==r['union_base']+r['extra_union']
                    assert r['gain_V']==r['restore_O']+r['extra_union']
                if a in ('P0','P1','P2','P3a','P3','P4_O','P5_O'):
                    assert r['feasible']==n and r['gain_O']>=0
                    contrast(g,a,'O','single',vector(g,a,'gain_O'))
            if g=='supply':
                assert r['windows']==5*n==r['none']+r['two']+r['three']
                assert r['combinations']==r['valid']+r['collisions']
            output[g].append(dict(panel=p,n=n,arm=a,**r))
        o=totals['paid','O-O']
        for (g,a),r in totals.items():
            if g not in ('paid','legacy','reduced'):
                continue
            arm,ref=a.split('-')
            base=ref+'-'+ref
            assert abs(r['k']-r['normal']-r['repeat']-r['new'])<1e-7
            assert abs(r['new']-r['single']-r['short2']-r['long'])<1e-7
            assert r['k']+r['saved']==25*n
            if g!='reduced':
                assert r['k']==25*n
            for k in ('single','short2','long'):
                assert np.allclose(vector(g,a,k)-vector('paid',base,k),
                                   vector(g,a,'gain_'+k)-vector(g,a,'loss_'+k),atol=1e-8,rtol=0)
                if g=='paid':
                    assert abs(totals['safety',a]['all_'+k]-totals['safety',base]['all_'+k]
                           -totals['safety',a]['gain_all_'+k]+totals['safety',a]['loss_all_'+k])<1e-7
            if arm!=ref:
                for k in ('single','short2','long','normal','repeat'):
                    contrast(g,arm,ref,k,vector(g,a,k)-vector('paid',base,k))
        for i in range(4):
            for arm in ('V-O','L-O','joint-O'):
                r=totals['dense',arm]
                assert r[f'both{i}']-totals['dense','O-O'][f'both{i}']==r[f'gain_pair{i}']-r[f'lost_pair{i}']
        window=totals['cost_floor','windows']
        assert window['empty_marks']==window['empty_normal']
        assert sum(window[a] for a in ('empty','covered','fresh'))==5*n
        assert sum(window[a+'_normal'] for a in ('empty','covered','fresh'))==o['normal']
        levels=[totals['capacity',a] for a in ('P0','P1','P2','P3','P4_O','P5_O')]
        assert all(x['single']>=y['single'] and x['normal']<=y['normal'] and x['waste']<=y['waste']
                   for x,y in zip(levels,levels[1:]))
        assert levels[-1]['single']==o['single'] and levels[-1]['normal']==o['normal']
        sites=totals['sites','post']
        assert o['single']<=sites['regroup']<=sites['represented']<=sites['visible']==o['visible']
        assert levels[3]['single']-sites['regroup']==sites['no_site']
        assert sites['regroup']-levels[4]['single']==sites['group_loss']
        assert sites['no_site']+sites['group_loss']==totals['regression','restriction']['lost_single']
        contrast('sites','regroup','O','single',vector('sites','post','regroup')-vector('paid','O-O','single'))
        assert totals['regression','O']['flexible']==levels[0]['single']
        assert sum(totals['reduced',a+'-O']['saved']!=totals['reduced','joint-O']['saved']
                   for a in ('last','ink','uniform'))==0
        for a in ('P4_OV','P5_OV'):
            r=totals['capacity',a]
            gains=vector('capacity',a,'gain_V')
            true_gains=vector('capacity',a,'extra_union')
            left=int(gains.sum()-gains.max())
            # P4 relaxes scheduling. P5 has an empty, pre-sealed queue.
            approved=a=='P4_OV'
            eligible=bool(approved and r['infeasible']==0 and gains.sum()>=10 and (gains>0).sum()>=3 and left>0)
            output['gate'].append(dict(panel=p,stage=a,n=n,feasible=r['feasible'],infeasible=r['infeasible'],
                from_V=r['gain_V'],positive_sources=int((gains>0).sum()),drop_largest=left,
                recover_O=r['restore_O'],beyond_union=r['extra_union'],beyond_sources=int((true_gains>0).sum()),
                pass_gate=int(eligible),status='STOP_SUPPLY' if not approved else
                'STOP_GUARD' if r['infeasible'] else 'PASS' if eligible else 'STOP_CEILING'))
        summary[p]=dict(n=n,**totals['supply','slate'])
        if p=='Full822':
            assert m==23 and totals['regression','O']==dict(original=671,flexible=810,one=39,same=39,inside=24)
            assert [r['single'] for r in levels]==[810,810,797,796,690,671]
            assert totals['paid','V-O']['single']==560 and totals['safety','V-O']['lost_paid']==193
            assert window['empty_marks']==17554 and totals['capacity','P4_OV']['infeasible']==18
            assert totals['capacity','P4_OV']['extra_union']==2
            assert (sites['no_site'],sites['group_loss'])==(69,37)
    for name,records in output.items():
        write(name,records)
    summary.update(requests=0,logical_questions=0,V4='NOT_RUN',D4='NOT_RUN',
                   candidates='863e5f28a5aede46526a18e0551b733cabe7e405023f66446a08aaa4efef0de7',
                   decisions='85247e51a06d8460aa9c6e9c2aa0307c60a755c3e52c7fd35b983b56cd7ddd5e')
    match('slates.json',json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(lines,'source totals;',len(output['paired']),'paired contrasts;',len(output['stress']),'stress rows')
    print('Full822 671 -> 560; protected 810 / 810 / 797 / 796 / 690 / 671; 18 conflicts; union +2')


def list_header(f):
    rows=csv.reader(f)
    assert next(rows)==['panel','source','n','table','arm','measure','total']
    return rows


if __name__=='__main__':
    if not EXPORT:
        archive()
    compute()
