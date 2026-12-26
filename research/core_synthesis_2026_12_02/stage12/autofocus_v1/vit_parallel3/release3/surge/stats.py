"""Paired alarm statistics on verified sealed counts, separate from the native ranking pipeline."""
from verified import *
root=P('surge/events2');dst=P(sys.argv[1]);dst.mkdir(mode=0o700);start=stamp()
v=load(root/'verified.json');assert v['inputs']==sha(root/'inputs.json') and v['counts']['files']==3590
pins=load(root/'inputs.json');jobs=[];meta=loadmeta()
for fn,h in v['files'].items():
 s=fn.split('_')[0];p=root/fn;assert sha(p)==h and sha(O/(s+'_event.json'))==pins[s]['event'];t=load(O/(s+'_input.json'))
 with np.load(p,allow_pickle=False) as z:keys=z['keys'].tolist();names=z['arms'].tolist()
 if s=='REAL':
  f=B/s/'mapping.json';assert sha(f)==t['mapping'];mapping=load(f);m=meta.loc[[mapping[k] for k in keys]];old=m.scope=='old';new=m.scope=='extra';src=m.source.to_numpy()
  groups={'U350':old,'U279':old&(m.overlap==0),'Other327':old&~m.source.isin(['Stock','TAO','TODS']),'Minus3':old&~m.source.isin(['YAHOO','Exathlon','WSD'])} if 'N0' in names else {'New472':new,'New248':new&(m.overlap==0)}
  for panel,mask in groups.items():
   take=np.flatnonzero(mask);labels=sorted(set(src[take]),key=lambda a:a.encode());ids=np.array([labels.index(a) for a in src[take]]);jobs.append((p,panel,take,ids,np.arange(len(labels)),False))
 else:
  f=B/s/'truth.json';assert sha(f)==t['truth'] and sha(B/s/'block_order.json')==pins[s]['order'];truth=load(f);blocks=load(B/s/'block_order.json');families=sorted({u for u,b in blocks});g=np.array([families.index(u) for u,b in blocks]);ids=np.array([blocks.index([truth[k]['family'],truth[k]['base']]) for k in keys]);sub={}
  for i,k in enumerate(keys):
   panel=s if s!='STRESS3' else s+'_'+truth[k]['variant'].split('_')[2]+'_'+str(int(truth[k]['shared']));sub.setdefault(panel,[]).append(i)
  for panel,idx in sub.items():jobs.append((p,panel,np.array(idx),ids[idx],g,True))

def panel_stats(job):
 p,panel,take,ids,g,syn=job;cool();before=time.monotonic();n=len(g);ng=len(set(g));assert ng>=2 and set(ids)==set(range(n))
 rng=np.random.default_rng(4218402);w=np.zeros((10000,n),int)
 for block in ([np.flatnonzero(g==j) for j in range(ng)] if syn else [np.arange(n)]):
  np.add.at(w,(np.arange(len(w))[:,None],rng.choice(block,(len(w),len(block)))),1)
 assert np.all(w.sum(1)==n);weights=np.vstack([np.ones(n),w,g[None,:]!=np.arange(ng)[:,None]]);draw=hashlib.sha256(w.astype('<i4').tobytes()).hexdigest()
 with np.load(p,allow_pickle=False) as z:
  names=z['arms'].tolist();x=z['alarms'][take];base=z['base'][take];grid=z['dense'][take].sum(0)
 def agg(a):
  out=np.zeros((n,*a.shape[1:]),dtype='i8');np.add.at(out,ids,a);return out
 def fscore(a):
  num=2*a[...,0];den=num+a[...,1]+a[...,2];return np.divide(num,den,out=np.zeros_like(den,float),where=den>0)
 def f1(a):
  if not syn:
   per=fscore(a);vals=np.column_stack([per[:,0],per.max(1)]);return weights@vals/weights.sum(1,keepdims=True)
  out=np.zeros((len(weights),2));valid=np.zeros(len(weights))
  for j in range(ng):
   mask=g==j;wt=weights[:,mask];counts=(wt@a[mask].reshape(mask.sum(),9)).reshape(-1,3,3);f=fscore(counts);out[:,0]+=f[:,0];out[:,1]+=f.max(1);valid+=(wt.sum(1)>0)
  return out/valid[:,None]
 def contrast(l,r):
  d=l-r;assert np.isfinite(d).all();lo,hi=np.percentile(d[1:10001],[2.5,97.5]);leave=d[10001:];return [l[0],r[0],d[0],lo,hi,min(leave),max(leave)]
 rows=[];matched=[];den=weights@agg(base);assert np.all(den[:,:2]>0);ref=names.index('M2')
 for j,sm in enumerate(['Bi','CAP240']):
  res={}
  for ai,arm in enumerate(names):
   a=x[:,ai,j,:3];cnt=agg(a);f=f1(cnt[:,:,:3]);f11=f1(cnt[:,:,3:6]);
   raw=np.column_stack([a[:,0,1],a[:,0,7],a[:,0,2],(base[:,2]>0)&(a[:,0,2]==base[:,2]),a[:,0,8]])
   risk=weights@agg(raw);risk[:,0]*=1e4/den[:,0];risk[:,1]/=den[:,1];res[arm]=np.column_stack((f,f11,risk))
   for ri in [0,1]:
    for level in [0,20,40]:
     limit=int(grid[ref,j,level,ri]);c=grid[ai,j];ok=np.flatnonzero(c[:,ri]<=limit);choice=int(max(ok,key=lambda z:(c[z,2],-c[z,ri],z))) if len(ok) else None
     value=int(c[choice,ri]) if choice!=None else None
     matched.append([arm,sm,ri,level+20,limit,int(den[0,ri]),int(grid[ref,j,level,2]),None if choice==None else choice+20,value,None if choice==None else int(c[choice,2]),'unreachable' if value==None else ('within_cap_only' if 20*(limit-value)>limit else 'matched')])
  if panel=='U350' and sm=='Bi':
   for arm,target in [('M2',.5826128577048081),('N0',.5128205930941943),('W2_L4',.5823669774092952)]:assert abs(res[arm][0,1]-target)<1e-9,(arm,res[arm][0,1])
  for arm in names:
   for refname in (['M2','W2_L4','N0'] if 'N0' in names else ['M2','W2_L4']):
    if arm==refname:continue
    for col,metric in enumerate(['author_fixed','author_max','11_fixed','11_max','empty_per_10k','normal_rate','FN','missed_files','fragments']):
     rows.append([arm,refname,sm,metric,*contrast(res[arm][:,col],res[refname][:,col])])
 result=dict(panel=panel,n=len(take),groups=ng,blocks=n,draw=draw,rep=10000,columns=['left','right','sm','metric','estimate','reference','delta','lower','upper','leave_min','leave_max'],paired=rows,matched=matched,zero_f1_denominator='counted as 0',seconds=time.monotonic()-before)
 f=dst/(panel+'.json');dump(f,result);return panel,len(rows),len(matched),sha(f)
assert len(set(j[1] for j in jobs))==len(jobs)
with get_context('fork').Pool(6) as pool:
 records={}
 for panel,n,z,h in pool.imap_unordered(panel_stats,jobs):
  records[panel]=[n,z,h];print('PANEL',panel,n,z,stamp())
dump(dst/'done.json',dict(inputs=sha(root/'verified.json'),program=sha(__file__),panels=records,start=start,end=stamp()));print('DONE',len(records),stamp())
