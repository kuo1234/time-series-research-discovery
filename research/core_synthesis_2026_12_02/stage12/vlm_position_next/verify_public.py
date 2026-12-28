"""Offline replay of the anonymous reductions. No input series or private dependencies."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import importlib.util
import io
import json
import sys
import zipfile
import numpy as np

if not __debug__:
    raise RuntimeError('Enable assertions')
ROOT=Path(__file__).resolve().parent
EXPORT=sys.argv[1:]==['--export']
SIZES=dict(All870=870,Tuning48=48,Full822=822,U350=350,New472=472,New248=248,Distinct=805)
SOURCES={f'S{i:02d}' for i in range(23)}
ORDER=('V','ink','local','L','radius','uniform','separated')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checksums(files,lines):
    names=set()
    for line in lines:
        h,n=line.split('  ')
        assert n not in names and n in files and sha(files[n])==h
        names.add(n)
    assert names==files.keys()-{'SHA256SUMS'}


def reject(call):
    try:
        call()
    except (AssertionError,ValueError):
        return
    raise AssertionError('Invalid case accepted')


def insert(table,name,value):
    assert name not in table
    table[name]=value


def archive():
    paths=list(ROOT.rglob('*'))
    assert all(not p.is_symlink() and not p.name.startswith('.') for p in paths)
    files={p.relative_to(ROOT).as_posix():p.read_bytes() for p in paths if p.is_file()}
    lines=files['SHA256SUMS'].decode().splitlines()
    checksums(files,lines)
    if len(sys.argv)>1:
        with zipfile.ZipFile(sys.argv[1]) as z:
            assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
            prefix=ROOT.name+'/'
            assert {p for p in z.namelist() if not p.endswith('/')}=={prefix+n for n in files}
            assert all(p in (prefix,prefix+'code/') for p in z.namelist() if p.endswith('/'))
            assert all(z.read(prefix+n)==b for n,b in files.items())
    meta=json.loads(files['manifest.json'])
    assert meta['D']=='NOT_RUN' and not meta['requests'] and meta['model']==''
    assert meta['freeze_utc']<meta['blind_utc']<meta['posted_utc']<meta['open_utc']<meta['reg_utc']<meta['analysis_utc']
    assert meta['source']==sha(files['source.csv']) and meta['order']==list(ORDER)
    assert meta['audit']['files']==870 and meta['audit']['matched_arms']==870*28
    assert meta['real_only'] and meta['seen'] and meta['official_changes']==0
    assert meta['bootstrap']==4218430 and meta['seed']==4218433
    for n,h in meta['code'].items():
        assert sha(files[n if n.endswith('.md') else 'code/'+n])==h
    for n,key in [('controls','controls'),('test_controls','tests')]:
        assert sha(files['code/'+n+'.py'])==meta['pins'][key]
    cost=list(csv.DictReader(io.StringIO(files['cost.csv'].decode())))
    assert cost and cost[-1]['stage']=='D' and cost[-1]['status']=='NOT_RUN'
    assert all(float(r[k])==0 for r in cost for k in ('requests','images','tokens','gpu_seconds'))
    reject(lambda:checksums(files,['x'+lines[0][1:],*lines[1:]]))
    reject(lambda:checksums({k:b for k,b in files.items() if k!='README.md'},lines))
    reject(lambda:insert({'S00':1},'S00',1))
    # Geometry invariants only: no series, labels or model responses.
    spec=importlib.util.spec_from_file_location('sealed_rules',ROOT/'code/controls.py')
    rules=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    starts=tuple(range(0,305,61))
    o={a+i for a in starts for i in (3,16,28,42,57)}
    rules.check_file(starts,o,o)
    reject(lambda:rules.check_file(starts,o,o-{3}|{68}))
    reject(lambda:rules.check_file(starts,o,o-{57,64}|{60,61}))
    print(len(lines),'internal digests OK; rejected corruption, missing file, duplicate key, quota and seam errors')


def source():
    counts=defaultdict(dict)
    data=defaultdict(lambda:defaultdict(lambda:defaultdict(dict)))
    with (ROOT/'source.csv').open() as f:
        rows=csv.reader(f)
        assert next(rows)==['panel','source','n','table','arm','measure','total']
        for i,(p,s,n,g,a,k,x) in enumerate(rows,1):
            assert p in SIZES and s in SOURCES and counts[p].setdefault(s,int(n))==int(n)>0
            insert(data[p][g,a][k],s,float(x))
    assert {p:sum(v.values()) for p,v in counts.items()}==SIZES
    assert set(counts['Full822'])==SOURCES
    print(i,'anonymous totals')
    return counts,data


def num(x):
    v=round(float(x),10)
    return int(v) if v.is_integer() else v


def write(name,rows):
    buf=io.StringIO()
    fields=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n',restval='0')
    w.writeheader()
    w.writerows(rows)
    p=ROOT/(name+'.csv')
    if EXPORT:
        with p.open('x') as f:
            f.write(buf.getvalue())
    else:
        assert p.read_bytes()==buf.getvalue().encode(),name


def compute():
    counts,data=source()
    out=defaultdict(list)
    for panel,n in SIZES.items():
        names=sorted(counts[panel])
        size=np.array([counts[panel][s] for s in names])
        cells=data[panel]
        assert cells.keys()==data['Full822'].keys()
        vectors={}
        totals={}
        for (g,a),fields in sorted(cells.items()):
            assert fields.keys()==data['Full822'][g,a].keys()
            r=defaultdict(int)
            for k,vals in sorted(fields.items()):
                assert vals.keys()==counts[panel].keys()
                v=np.array([vals[s] for s in names])
                assert np.isfinite(v).all()
                vectors[g,a,k]=v
                r[k]=num(v.sum())
            out[g].append(dict(panel=panel,n=n,arm=a,**r))
            totals[g,a]=r
        def get(g,a):
            return totals[g,a]
        def vec(g,a,k):
            return vectors[g,a,k]
        def cap(a):
            return get('capacity','O/'+a)
        def pay(a):
            return get('paid',a)
        def eq(x,y):
            assert np.allclose(x,y,rtol=0,atol=1e-8)
        for (g,a),r in totals.items():
            if g=='paid':
                eq(vec(g,a,'k'),25*size)
                eq(sum(vec(g,a,k) for k in ('new','normal','repeat')),25*size)
                eq(sum(vec(g,a,k) for k in ('single','short2','long')),vec(g,a,'new'))
                eq(r['edits'],r['one_window']+2*r['two_window'])
                eq(r['edits'],sum(r[f'window{i}_edits'] for i in range(5)))
                eq(r['same_windows']+r['one_window']+r['two_window'],5*n)
                for k in ('single','short2','long'):
                    eq(vec(g,a,k)-vec(g,'O',k),vec(g,a,'gain_'+k)-vec(g,a,'loss_'+k))
                if a.startswith('expect_'):
                    for j in range(5):
                        eq(vec(g,a,f'window{j}_edits'),vec(g,a[7:],f'window{j}_edits'))
                z=get('guards',a)
                eq(z['lost_paid'],sum(z['lost_'+k] for k in ('single','short2','long')))
            if g=='capacity':
                assert r['feasible']+r['infeasible']==n and r['S']==r['base']+r['gain']
                assert r['Z']==r['out_single'] and r['F']<=r['Z']
                assert r['normal']+r['repeat']+r['new']==25*r['feasible']
                if a.startswith('O/'):
                    assert r['feasible']==n
                    eq(vec(g,a,'S')+vec(g,a,'remaining'),vec(g,'O/full','S'))
                    assert r['normal']<=pay('O')['normal'] and r['repeat']<=pay('O')['repeat']
            if g=='far':
                assert r['normal']+r['repeat']+r['new']==25*n and r['F']<=r['Z']==r['out_single']
                if a!='firstF':
                    assert r['S']==cap('full')['S']
            if g=='adoption':
                assert r['requests']==0 and r['accepted']==r['first']+r['second']==pay(a)['edits']
                assert r['accepted_Z']==pay(a)['outside_single']<=r['eligible_Z']
                assert r['attempts']+r['no_option']==5*n
                assert sum(r[k+'_swaps'] for k in ('empty','covered','fresh'))==r['accepted']
                assert sum(r[k+'_paid_normal'] for k in ('empty','covered','fresh'))==pay(a)['normal']
                for k in ('donor','reselect'):
                    assert r[k+'_feasible']+r[k+'_infeasible']==n
                    assert r[k+'_S']==r[k+'_base']+r[k+'_gain']
                    assert r[k+'_fallback']==pay('O')['single']+r[k+'_gain']
            if g=='dense':
                eq(pay(a)['single'],pay('V')['single']+r['saved_single']-r['forgone_single'])
                eq(pay(a)['loss_single'],r['still_lost_single'])
            if g=='flanks':
                assert r['total']==sum(r[k] for k in ('normal','mixed','same','distinct'))
            if g=='supply':
                e=get('empty',a)
                assert r['windows']==5*n and r['points']==r['valid']==r['known']+r['outside']
                assert r['points']==(2 if a.endswith('2') else 1)*5*n
                for k in ('points','windows','normal','outside','outside_single'):
                    assert sum(e[t+'_'+k] for t in ('empty','covered','fresh'))==r[k]
                assert e['empty_normal']==e['empty_points']
                assert sum(r['hits_'+k] for k in ('1','2','3_5','6_15','16plus'))==r['outside_single']
                def ratio(x,y):
                    return num(x/y) if y else 'NA'
                rates=dict(panel=panel,n=n,arm=a,points=r['points'],outside=r['outside'],
                    hits=r['outside_single'],per_point=ratio(r['outside_single'],r['points']),
                    per_outside=ratio(r['outside_single'],r['outside']),
                    empty_share=ratio(e['empty_points'],r['points']),
                    empty_given_outside=ratio(e['empty_outside'],r['outside']),
                    per_fresh_outside=ratio(r['outside_single'],e['fresh_outside']))
                for k in ('1','2','3_5','6_15','16plus'):
                    rates['per_outside_gap_'+k]=ratio(r['hits_'+k],r['outside_'+k])
                out['normalized'].append(rates)
            if g=='conflicts':
                assert r['total']==r['possible']+r['impossible']
                if not a.startswith('relax'):
                    assert r['best']==r['required']+r['optional']==r['possible']-r['below']
        check=get('witness_checks','main')
        assert check['files']==get('fixed','receipts')['verified']==n==get('verification','checks')['files']
        assert not (get('fixed','receipts')['changes'] or check['gap'] or check['timeout'])
        assert check['infeasible']==get('verification','checks')['no_solution']
        assert get('verification','checks')['possible_F']==get('conflicts','safe_far')['possible']
        assert check['relaxed_cases']==get('conflicts','relax_0000')['total']
        assert check['unresolved']==get('conflicts','relax_1111')['impossible']
        assert get('flanks','A3')['total']==get('dense','A3')['triggers']
        assert get('donor','blocked')['lost']+get('donor','unblocked')['lost']==pay('V')['loss_single']
        eq(pay('matched')['edits'],pay('A3')['edits'])
        for k in ('F','Z'):
            assert get('far',k+'_min')[k]<=get('far','parent')[k]<=get('far',k+'_max')[k]
        assert get('far','F_max')['F']<=get('far','firstF')['F']<=get('conflicts','safe_far')['possible']
        for a in ORDER:
            z=get('overlap',a)
            assert z['both']+z['other_only']==get('supply',a+'2')['outside_single']
            assert z['both']+z['V_only']==get('supply','V2')['outside_single']
            assert z['union']+z['neither']==get('conflicts','safe_all')['total']
        for mode in ('free','safe'):
            for k in ('total','possible','best','required','impossible'):
                assert get('conflicts',mode+'_all')[k]==sum(get('conflicts',mode+'_'+j)[k] for j in ('1','2','far'))
        if panel!='Full822':
            continue
        assert [pay(a)['single'] for a in ('O','V','L','U_V2')]==[671,560,571,560]
        assert pay('V')['loss_single']==169 and pay('V')['gain_single']==58
        assert [cap(a)['S'] for a in ('U','U_V2','full')]==[727,743,796]
        lost=get('flanks','A3/lost')
        assert 72<=lost['total']<=73 and lost['normal']>=71 and pay('A3')['single']>=574
        assert cells['flanks','A3/lost']['total']['S22']>=52 and cells['flanks','A3/lost']['total']['S19']>=19
        assert cells['donor','unblocked']['lost']['S17']==50
        assert get('conflicts','free_all')['total']==225 and get('conflicts','free_far')['total']==129
        assert 86<=get('conflicts','free_far')['possible']<=116
        assert 69<=get('far','Z_min')['Z']<=get('far','parent')['Z']==84<=get('far','Z_max')['Z']<=101
        assert 21<=get('far','parent')['F']<=56
        rng=np.random.Generator(np.random.PCG64(4218430))
        w=np.array([np.bincount(a,minlength=23) for a in rng.integers(23,size=(10000,23))])
        denom=w@size
        def contrast(g,a,b,k):
            d=vec(g,a,k)-vec(g,b,k)
            each=d/size
            pos=sorted((i for i in range(23) if d[i]>1e-10),key=lambda i:(-d[i],names[i]))
            base=dict(panel=panel,table=g,arm=a,reference=b,measure=k)
            lo,hi=np.quantile((w@d)/denom,[.025,.975])
            low,high=np.quantile(w@each/23,[.025,.975])
            out['paired'].append(dict(**base,n=n,total=num(sum(d)),positive=len(pos),negative=int((d< -1e-10).sum()),
                file_mean=num(sum(d)/n),lo=num(lo),hi=num(hi),source_mean=num(each.mean()),source_lo=num(low),source_hi=num(high)))
            skips={s:[i] for i,s in enumerate(names)}
            skips.update(largest=pos[:1],top3=pos[:3],concentrated=[17,18,19])
            for label,ix in skips.items():
                left=n-sum(size[ix])
                delta=sum(d)-sum(d[ix])
                out['stress'].append(dict(**base,remove=label,removed=len(ix),n=left,total=num(delta),
                    file_mean=num(delta/left),source_mean=num((sum(each)-sum(each[ix]))/(23-len(ix)))))
            return d
        for g,a in sorted(cells):
            if g=='paid' and a!='O':
                refs=['O']
                if a in ('A3','A4','A1','A2'):
                    refs+=['V','matched']
                if a.startswith(('far_','any_')):
                    refs+=['expect_'+a]
                    ref=a.split('_')[0]+'_V'+a[-1]
                    if ref!=a:
                        refs.append(ref)
                for b in refs:
                    for k in ('single','normal','repeat','outside_single','far','loss_single'):
                        contrast(g,a,b,k)
                    for k in ('lost_paid','edge_loss','dense_loss','unsafe'):
                        contrast('guards',a,b,k)
            if g=='supply' and not a.startswith('V') and a.endswith('2'):
                for k in ('outside_single','far','normal','together'):
                    contrast(g,a,'V2',k)
        peers=['U_'+a+'2' for a in ORDER]
        best=max(peers,key=lambda a:cap(a)['S'])
        for g,a in sorted(cells):
            if g!='adoption':
                continue
            policy,tag=a.split('_')
            d=vec('paid',a,'single')-vec('paid','O','single')
            guard=get('guards',a)
            ref=policy+'_V'+tag[-1]
            peer=policy+'_'+best[2:-1]+tag[-1]
            vs_v=pay(a)['single']-pay(ref)['single']
            vs_peer=pay(a)['single']-pay(peer)['single']
            passed=(sum(d)>=10 and (d>0).sum()>=3 and sum(d)>max(d) and not guard['unsafe']
                    and vs_v>0 and vs_peer>0)
            out['safety'].append(dict(panel=panel,arm=a,reference=peer,S=pay(a)['single'],
                delta=num(sum(d)),positive=int((d>0).sum()),drop_max=num(sum(d)-max(0,max(d))),
                vs_V=vs_v,vs_peer=vs_peer,unsafe_files=guard['unsafe'],passed=int(passed)))
        for a in ['U',*peers,'near','global_near','no_far','only_far','one_out','one_edit']:
            d=contrast('capacity','O/full','O/'+a,'S')
            assert np.all(d>=0)
            passed=(d>0).sum()>=2 if a=='no_far' else (sum(d)>=10 and (d>0).sum()>=3 and sum(d)>max(d))
            primary=a in ('U',best,'no_far')
            out['gate'].append(dict(panel=panel,reference=a,primary=int(primary),best=int(a==best),S=cap(a)['S'],
                full=cap('full')['S'],difference=num(sum(d)),files=cap(a)['remaining_files'],positive=int((d>0).sum()),
                drop_max=num(sum(d)-max(d)),passed=int(passed) if primary else 'NA',D='NOT_RUN'))
        print('A3 / matched / O:',pay('A3')['single'],pay('matched')['single'],pay('O')['single'],
              'F:',get('far','F_min')['F'],get('far','F_max')['F'],'best:',best,cap(best)['S'],
              'no far:',cap('no_far')['S'],'far_V2:',pay('far_V2')['single'])
    for key,rows in out.items():
        write(key,rows)
    print(len(out['paired']),'paired contrasts;',len(out['stress']),'stress rows')


if __name__=='__main__':
    if not EXPORT:
        archive()
    compute()
