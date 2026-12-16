"""CPU only on kuo. From S12_X: source env.sh; cd ../S12_FUSE/E; "$py" evaluate.py"""
import csv, json, itertools
from pathlib import Path
import numpy as np
import xlib as L
import evalx as E
from a_eval import resolve
from calibration import calibrate, combine
import gzip, hashlib

FOUR=('U','IND','PERM','FIX')
events=[];ledger=[];dilution=[];overlap=[]

def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


prefix=[]
index=[]
means=bytearray()
points=Path('points.f64').open('wb')


def branch(name,s,cycles=None):
    z,meta=calibrate(s,cut,region)
    prefix.append(dict(id=num,region=region,branch=name,cycles=cycles,**meta,
        raw_missing=int((~np.isfinite(s)).sum()),test_missing=int((~np.isfinite(s[lo:hi])).sum()),
        fallback_points=int((~np.isfinite(z[lo:hi])).sum()),
        raw_sha256=hashlib.sha256(s.astype('<f8').tobytes()).hexdigest()))
    return z


def archive(system,s,starts,scores):
    raw=s.astype('<f8').tobytes(); block=scores.astype('<f8').tobytes()
    index.append(dict(id=num,region=region,system=system,lo=lo,hi=hi,cut=cut,first=int(starts[0]),
        step=60,width=240,n=len(starts),offset=len(means),sha256=hashlib.sha256(block).hexdigest(),
        points_offset=points.tell(),T=len(s),points_sha256=hashlib.sha256(raw).hexdigest()))
    means.extend(block);points.write(raw)


def measure(s,system,views,other=None,missing=0):
    z=s[lo:hi]; assert np.isfinite(z).all()
    starts=np.arange(cut,hi-239,60);starts=starts[starts>=lo]
    scores=E.pooled(z,starts-lo,240,'mean'); n=len(starts);k=(n+99)//100
    archive(system,s,starts,scores)
    order=np.lexsort((starts,-scores)); pre=np.argsort(order)+1
    sel=E.nms_order(starts,scores,120); first=sel[:k]
    post=np.zeros(n,int);post[sel]=np.arange(1,len(sel)+1)
    ov=(starts<b)&(starts+240>a);assert ov.any() and len(first)==k
    best=order[ov[order]][0];hit=np.flatnonzero(ov[sel]); picked=set(starts[first].tolist())
    p=s[:cut];p=p[np.isfinite(p)];tau=np.quantile(p,.99) if len(p) else None
    normal=y[lo:hi]==0; fp=(z>tau)&normal if tau is not None else None
    count=int(fp.sum()) if tau is not None else None
    runs=int((fp & ~np.r_[False,fp[:-1]]).sum()) if tau is not None else None
    d=np.flatnonzero(s[a:b]>tau) if tau is not None else []
    m=E.official(z,y[lo:hi],x[lo:hi]); mid=int(ov[first].any())
    ref=results.get('B0',mid)
    status=('保留' if mid else '流失') if ref else ('補回' if mid else '仍漏')
    why=('第二支單用已中' if results[other] else '融合才中') if status=='補回' and other else ''
    results[system]=mid
    old_vus=E.vus(y[lo:hi],z,c_window) if region.startswith('C') else None
    events.append(dict(id=num,region=region,system=system,T=len(y),cut=cut,lo=lo,hi=hi,a=a,b=b,N=n,K=k,
        hit=mid,status=status,source=why,AP=m['AUC'],VUS=m['VUS'],VUS_Cv2=old_vus,prefix_n=len(p),normal_windows=k-int(ov[first].sum()),
        normal_points=int(normal.sum()),p99=tau,fp=count,segments=runs,mean_length=(count/runs if runs else None),
        delay=int(d[0]) if len(d) else None,encodes=len(views),per1k=1000*len(views)/len(y),missing=missing,
        best_mean=scores[best],pre=pre[best],post=hit[0]+1 if len(hit) else None,kth=scores[first[-1]],
        selected=' '.join(map(str,starts[first]))))
    if num=='189':
        blockers={}
        for j in sel:
            for i in (j-1,j+1):
                if 0<=i<n and not post[i]: blockers.setdefault(i,starts[j])
        for i in order:
            ledger.append(dict(region=region,system=system,start=starts[i],mean=scores[i],event=int(ov[i]),pre=pre[i],
                post=post[i] or '',selected=int(0<post[i]<=k),suppressed_by=blockers.get(i,'')))
    if num=='234':
        for i in order[ov[order]]:
            v=s[starts[i]:starts[i]+240];assert b==a+1
            dilution.append(dict(region=region,system=system,start=starts[i],point=s[a],point_rank=1+int((z>s[a]).sum()),
                p99=tau,rest_mean=np.delete(v,a-starts[i]).mean(),mean=scores[i],kth=scores[first[-1]],pre=pre[i],post=post[i] or '',K=k))
    return {(num,t) for t in picked}


def pair(name,s,views,base,base_views,cycles=None):
    picks=measure(s,name,views)
    other=branch(name,s,cycles)
    for kind,z in combine(base,other):
        measure(z,kind+'+'+name,base_views|views,name,int((~np.isfinite(other[lo:hi])).sum()))
    return picks,other


def load(r):
    global num,x,y,cut,lo,hi,a,b,region,results
    sid=r['id'];num=sid.split('::')[1][:3];x,y=L.load(sid);cut=lo=int(r['train_end']);hi=len(y)//60*60
    a,b=E.event(y,cut); region='main';results={}
    od=L.X/'A/out'/L.key(sid);plan=json.loads((od/'plan.json').read_text())
    def read(name):
        with np.load(od/(resolve(plan,name)+'.npz')) as f:
            return f['points'].astype(float),{(240,int(i)) for i in f['starts']}
    raw,views=read('A0'); base=branch('B0',raw)
    assert np.isfinite(base[lo:hi]).all()
    return raw,base,views,read


def branches(r,read):
    for rep,names in [('C15',dict(U='B0',IND='OM-IND',PERM='OM-PERM',FIX='OM-FIX')),
                      ('W240-L6',{'W6':'OM-PERM'}),('C15-L6',{'C6':'OM-PERM'})]:
        with np.load(L.X/'B/out_v2'/L.key(r['id'])/(rep+'.npz')) as f:
            views={(json.loads(str(f['stats']))['W'],int(i)) for i in f['starts']}
            for name,arm in names.items(): yield name,f['pts_'+arm].astype(float),views
    yield 'Srel',*read('W240_Srel')


def cycles(raw,base,views):
    global lo,hi,region,results,c_window
    root=L.X/'C/v2/artifacts'; j=json.loads((root/f'{num}.json').read_text())
    lo,hi=j['lo'],j['hi'];c_window=j['window']
    with np.load(root/f'{num}.npz') as f:
        assert np.array_equal(f['B0'],raw[lo:hi]) and np.array_equal(f['y'][lo:hi],y[lo:hi])
        for region in ('C','C_unit','C_partial'):
            results={}
            base=branch('B0',raw)
            measure(raw,'B0',views)
            for tag in ('a0','sh'):
                e=f['e_'+tag];v=f['C1s_'+tag];s=np.full(len(y),np.nan)
                for l,h,val in zip(e,e[1:],v):
                    if region!='C_partial' and l<cut<h: l=cut
                    s[l:h]=val
                included=e[:-1]<cut if region=='C_partial' else e[1:]<=cut
                count=int((included & np.isfinite(v)).sum())
                pair(tag,s,{('cycle',int(i)) for i in e[:-1]},base,views,count)


def ablate(data,base,views,drops):
    for drop in drops:
        keep=[n for n in FOUR if n not in drop]
        z=np.nanmean([base]+[data[n][0] for n in keep],axis=0)
        measure(z,'F'+''.join('-'+n for n in drop),views.union(*(data[n][1] for n in keep)))


picks={n:set() for n in FOUR}
explore=('IND','PERM')
for r in L.rows():
    raw,base,views,read=load(r); measure(raw,'B0',views);data={}
    for name,s,v in branches(r,read):
        selected,own=pair(name,s,v,base,views)
        if name in FOUR:
            data[name]=(own,v)
            if num!='134': picks[name].update(selected)
    ablate(data,base,views,[()]+[(n,) for n in FOUR]+[explore])
    if num!='134': cycles(raw,base,views)

coverage={n:{(sid,t) for sid,start in wins for t in range(start,start+240)} for n,wins in picks.items()}
drops=[]
for i,j in itertools.combinations(FOUR,2):
    inter=len(picks[i]&picks[j]);union=len(picks[i]|picks[j]);trigger=5*inter>=4*union
    shared=len(coverage[i]&coverage[j]);total=len(coverage[i]|coverage[j])
    overlap.append(dict(left=i,right=j,intersection=inter,union=union,J=inter/union,remove=int(trigger),
                        time_intersection=shared,time_union=total,time_J=shared/total,explore=int((i,j)==explore)))
    if trigger and (i,j)!=explore: drops.append((i,j))
if drops:
    for r in L.rows():
        raw,base,views,read=load(r); prefix.pop(); results['B0']=int(r['hit'])
        data={n:(calibrate(s,cut)[0],v) for n,s,v in branches(r,read) if n in FOUR}
        ablate(data,base,views,drops)
points.close()
Path('means.f64.gz').write_bytes(gzip.compress(bytes(means),mtime=0))
Path('archive.json').write_text(json.dumps(dict(dtype='<f8',offsets='bytes',
    starts='cut + 60*j, j >= 0, lo <= start <= hi-240',means_sha256=L.sha_file('means.f64.gz'),
    points_sha256=L.sha_file('points.f64'),records=index),indent=1))
save('prefix',prefix)
save('events',events)
for name,regions in [('ledger189',('main','C')),('ledger189_partial',('C_partial',)),('ledger189_unit',('C_unit',))]:
    save(name,[r for r in ledger if r['region'] in regions])
save('dilution234',dilution);save('jaccard',overlap)
print(len(events),len(ledger),drops)
