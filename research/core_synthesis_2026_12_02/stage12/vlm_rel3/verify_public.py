"""Offline aggregate verifier. No access to private records, network or model."""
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
SIZES={'All870':870,'Tuning48':48,'Full822':822,'U350':350,'New472':472,
       'New248':248,'Full_noY':568,'U_noY':320,'Mixed49':49}
EXPORT=sys.argv[1:]==['--export']


def validate_archive():
    files={p.relative_to(ROOT).as_posix():p for p in ROOT.rglob('*') if p.is_file()}
    assert not any(p.is_symlink() for p in ROOT.rglob('*'))
    hashes={}
    for line in files['SHA256SUMS'].read_text().splitlines():
        h,name=line.split('  ')
        assert name not in hashes and name in files
        hashes[name]=h
        assert hashlib.sha256(files[name].read_bytes()).hexdigest()==h
    assert hashes.keys()==files.keys()-{'SHA256SUMS'}
    if len(sys.argv)>1:
        with zipfile.ZipFile(sys.argv[1]) as z:
            assert z.testzip() is None
            names=[n for n in z.namelist() if not n.endswith('/')]
            assert len(names)==len(files) and set(names)=={ROOT.name+'/'+n for n in files}
            for name,p in files.items():
                assert p.read_bytes()==z.read(ROOT.name+'/'+name)
    print('checked internal hashes:',len(hashes))


def emit(name,records):
    buf=io.StringIO()
    columns=list(dict.fromkeys(k for row in records for k in row))
    writer=csv.DictWriter(buf,fieldnames=columns,restval='NA',lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    match(name+'.csv',buf.getvalue())


def match(name,text):
    if EXPORT:
        with (ROOT/name).open('x') as f:
            f.write(text)
    else:
        assert (ROOT/name).read_text()==text,name


def number(x):
    if not np.isfinite(x):
        return 'NA'
    return round(float(x),14)


def compute():
    data=defaultdict(lambda:defaultdict(dict))
    counts=defaultdict(dict)
    lines=0
    with (ROOT/'cluster.csv').open() as f:
        for r in csv.DictReader(f):
            p,s,n,group,a,q,x=r.values()
            assert p in SIZES and s.startswith('S') and s[1:].isdigit()
            assert counts[p].setdefault(s,int(n))==int(n)>0
            fields=data[p][group,a]
            dest=fields.setdefault(q,{})
            assert s not in dest and np.isfinite(float(x))
            dest[s]=float(x)
            lines+=1
    assert {p:sum(v.values()) for p,v in counts.items()}==SIZES
    assert len(counts['Full822'])==23
    tables=defaultdict(list)
    paired=[]
    summary={}
    loo=[]
    for panel,n in SIZES.items():
        names=sorted(counts[panel])
        size=np.array([counts[panel][s] for s in names])
        m=len(names)
        rng=np.random.Generator(np.random.PCG64(4218430))
        w=np.array([np.bincount(row,minlength=m) for row in rng.integers(m,size=(10000,m))])
        totals={}
        def vector(group,arm,key):
            v=data[panel][group,arm][key]
            assert v.keys()==counts[panel].keys()
            return np.array([v[s] for s in names])
        for (group,arm),fields in sorted(data[panel].items()):
            val={key:number(vector(group,arm,key).sum()) for key in fields}
            totals[group,arm]=val
            if group=='rank_ceiling':
                val.update({key+'_mean':number(val[key]/n) for key in ['vus','delta','ap','f1'] if key in val})
            assert val.get('n',n)==n
            tables[group].append(dict(val,panel=panel,n=n,arm=arm))
        assert sum(v['events'] for (g,a),v in totals.items() if g=='intersections')==totals['safety','keep']['events']
        assert sum(g=='intersections' for g,a in totals)==48
        assert all(v['events']==0 for (g,a),v in totals.items() if g=='intersections' and a.split('/')[1]=='1' and a.endswith('/0'))
        dense=int(vector('safety','keep','dense').argmax())
        def contrast(group,a,b,key,base_key=None):
            diff=vector(group,a,key)-vector(group,b,base_key or key)
            eq=diff/size
            left=(diff.sum()-diff)/(n-size) if m>1 else np.array([np.nan])
            eqleft=(eq.sum()-eq)/(m-1) if m>1 else np.array([np.nan])
            boot=(w@diff)/(w@size)
            equal=w@eq/m
            ci=lambda v:tuple(map(number,np.quantile(v,[.025,.975],method='linear'))) if m>1 else ('NA','NA')
            lo,hi=ci(boot)
            elo,ehi=ci(equal)
            tag=dict(panel=panel,table=group,arm=a,reference=b,measure=key,baseline=base_key or key)
            paired.append(dict(**tag,total=number(diff.sum()),mean=number(diff.sum()/n),lo=lo,hi=hi,
                           source_mean=number(eq.mean()),source_lo=elo,source_hi=ehi,
                           wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                           min_delete=number(min(left)),max_delete=number(max(left)),
                           drop_largest=number(left[diff.argmax()]) if m>1 and diff.max()>0 else 'NA',
                           drop_dense=number(left[dense]) if m>1 else 'NA'))
            for s,v,e in zip(names,left,eqleft):
                loo.append(dict(**tag,removed=s,mean=number(v),source_mean=number(e)))
        for lane in ('strict','alt'):
            f=totals['h18_funnel',lane]
            assert f['n']==n==f['k']+f['zero']
            assert f['boxes']==f['none']+f['one']+f['eligible']
            assert f['k']==f['stay_only']+f['other_only']+f['neither']+f['both']
            assert f['sent']==f['parsed']==f['switched']==0
            ref=lane+'/stay'
            refv=totals['handoff',ref]
            for a in ('stay','other','half','raw','smooth','local','early','late','near','far'):
                arm=lane+'/'+a
                d=totals['handoff',arm]
                assert d['k']==f['k']==d['new']+d['normal']+d['repeat']
                assert d['new']==d['first']+d['second']==d['short']+d['long']
                for q in ('single','short2','long'):
                    assert d[q]-refv[q]==d['gain_'+q]-d['loss_'+q]
                if arm!=ref:
                    for q in ('short','single','short2','long','normal','repeat','edge_loss'):
                        contrast('handoff',arm,ref,q)
            for level in ('free','long','all'):
                rows=[totals['h18_ceiling',lane+'/'+a+'/'+level] for a in ('all','double','first','two','stay')]
                for q in ('short','single','short2','long','new','switch_second'):
                    assert all(a[q]>=b[q] for a,b in zip(rows,rows[1:]))
            op=vector('h18_funnel',lane,'opportunity')
            assert op.sum()==totals['h18_ceiling',lane+'/two/all']['switch_second']
            passed=bool(op.sum()>=20 and (op>0).sum()>=3 and op.sum()>op.max())
            summary[panel+'/'+lane]=dict(n=n,k=int(f['k']),zero=int(f['zero']),opportunity=int(op.sum()),
                     sources=int((op>0).sum()),without_largest=int(op.sum()-op.max()),gate=passed)
        for a in ('ctx','six','vote'):
            t=totals['outer',a]
            assert t['k']==25*n==t['new']+t['normal']+t['repeat']
            assert t['single']-totals['outer','ctx']['single']==t['gain']-t['loss']
            if a!='ctx':
                for q in ('single','normal','visible','long_loss'):
                    contrast('outer',a,'ctx',q)
        for a in ('free','long','all','absolute_long','absolute_all'):
            t=totals['outer',a]
            assert t['flexible']>=max(t['fixed'],t['ctx_flexible'])>=totals['outer','ctx']['single']
            for key in ('flexible','fixed','ctx_flexible'):
                contrast('outer',a,'ctx',key,'single')
            contrast('outer',a,a,'flexible','ctx_flexible')
        for a in ('J14','swap','shift','swap_max','shift_max'):
            t=totals['rank_ceiling',a]
            if a.endswith('_max'):
                assert t['delta']>=0
            else:
                assert t['native']+t['reuse']==n
            if a!='J14':
                contrast('rank_ceiling',a,'J14','vus')
        for a in ('swap','shift'):
            assert totals['rank_ceiling',a+'_max']['vus']+1e-10>=max(
                totals['rank_ceiling',t]['vus'] for t in ('J14',a))
        if panel=='All870':
            assert sum(totals['rank_ceiling',a]['native'] for a in ('J14','swap','shift'))==629
        if panel=='Full822':
            current=totals['outer','ctx']['single']
            guarded=totals['outer','absolute_all']
            assert (current,guarded['fixed'],guarded['ctx_flexible'],guarded['flexible'])==(671,685,810,826)
            assert totals['sensitivity','post']['single_move']==39
            assert totals['h18_ceiling','strict/two/all']['short']==48
            assert totals['handoff','strict/stay']['short']==31
        if panel=='Full_noY':
            assert totals['rank_ceiling','shift_max']['vus']>totals['rank_ceiling','swap_max']['vus']
    assert not summary['Full822/strict']['gate']
    for group,records in tables.items():
        emit(group,records)
    emit('paired',paired)
    emit('leave_one_out',loo)
    summary.update(decision='C1_STOP_SUPPLY',primary_D='NOT_RUN',seed=4218430,draws=10000,
                   H18='da32d89c1b35e64a5d19573e338a6e2f49536ef18ecf2eba4a2deabc20d11def',differences=0)
    match('h18_summary.json',json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(lines,'source totals;',len(paired),'paired contrasts;',len(loo),'leave-one-source-out rows')
    print(summary['Full822/strict'],summary['decision'])


def history():
    with (ROOT/'history.csv').open() as f:
        rows={(r['stage'],r['panel'],r['arm']):r for r in csv.DictReader(f)}
    for p in ('Bi','CAP240'):
        a=rows['H',p,'ADD1']
        assert [int(a[k]) for k in ('gain_single','single_repair','single_second','micro_only','high_hit','high_p0')]==[35,32,3,20,4,11]
        assert int(a['all35_long_cert'])==int(rows['H',p,'ADD1_L61']['gain_single'])==4
        for mode in ('true','plain','sham'):
            for i in range(8):
                t=rows['DEV1',p,mode+'_'+format(i,'03b')]
                assert int(t['files'])==4 and int(t['extra'])==16
    v=rows['H','Bi','veto']
    assert [int(v[k]) for k in ('events_lost','new_negative','new_overlap','new_wrong')]==[7,28,28,0]
    print('historical rows:',len(rows))


if __name__=='__main__':
    if not EXPORT:
        validate_archive()
        for f in ('synthetic','hard','invariance','confusion','opportunity','natural','transfer'):
            rows=list(csv.DictReader((ROOT/(f+'.csv')).open()))
            assert rows and all(t['status']=='NOT_RUN' and t['reason'] for t in rows)
        assert all(int(r[q])==0 for r in csv.DictReader((ROOT/'cost.csv').open())
                   for q in ('requests','tokens','gpu_seconds','views','retries'))
    compute()
    history()
