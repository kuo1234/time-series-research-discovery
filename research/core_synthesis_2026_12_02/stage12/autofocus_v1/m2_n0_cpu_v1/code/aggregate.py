from paired import *
from replay import checked
from collections import defaultdict
from itertools import chain
cond=['smooth','rule','alpha','merged'];md=cond+['method'];wd=cond+['width']
def load():
 data=defaultdict(list);lengths=[];labels={};token=read(O/'events_freeze.json')['token'];assert token==sha((checked()+digest(Path('code/events.py'))).encode())
 for _,k,_ in inputs():
  v=pd.read_pickle(P/(k+'.events.pkl'));assert v.pop('token')==token;labels[k]=v.pop('label')
  for (m,s,a,b),l in v.pop('lengths').items():lengths.extend((k,m,s,a,b,x) for x in l)
  for name,rows in v.items():data[name].extend(rows)
 t=frame(O/'historical.csv',index_col='key')[['source','overlap','T']];t['label']=pd.Series(labels);t.to_csv(P/'labels_check.csv')
 data['lengths']=pd.DataFrame(lengths,columns=['key','method','smooth','alpha','merged','length'])
 for name in data:
  x=pd.DataFrame(data[name]).join(t[['source','overlap','T']],on='key',validate='many_to_one');assert x.source.notna().all();data[name]=x
  if name!='lengths':
   keys={'detail':cond+['event_id'],'alarms':md,'events':wd,'dense':md,'swaps':md+['width','peak_source'],'shifts':md+['width']}[name]
   assert not x.duplicated(['key']+keys).any()
   if name=='alarms':
    rc=frame(O/'receipts.csv',dtype={'alpha':str});rc['rule']=np.where(rc.alpha=='K','matched_points','fixed');x=x.merge(rc[['key']+md+['threshold','K','constant']],on=['key']+md,validate='one_to_one');assert len(x)==39200;x['peak_source']='raw_self'
   x.to_csv(O/({'detail':'events','events':'transition','swaps':'peak_swap','shifts':'shift'}.get(name,name)+'.csv.gz'),index=False)
 return data

def pool(t,keys):
 n=t.drop(columns=['overlap','T','event_id','median','p95'],errors='ignore').copy();n['n']=1
 if 'TP' in n and 'inside' in n:n['T']=t['T']
 a=n.groupby(keys+['source']).sum(numeric_only=True).reset_index();b=n.groupby(keys).sum(numeric_only=True).reset_index();b['source']='ALL';return pd.concat([a,b],ignore_index=True)

def f1(r):
 tables=[];idx=['source','smooth','merged','method'];base=r[r.rule=='fixed'].copy()
 for name,cols in [('author',['TP','FP','FN']),('match',['tp11','fp11','fn11'])]:
  t=base[idx+['alpha','n']].copy();t['type']=name;t[['tp','fp','fn']]=base[cols];p,f,n=t.tp,t.fp,t.fn
  for metric,num,den in [('precision',p,p+f),('recall',p,p+n),('F1',2*p,2*p+f+n)]:
   t[metric]=(num/den).fillna(0);t[metric+'_zero']=den==0
  t['tie']=t.F1==t.groupby(idx).F1.transform('max');t['ord']=t.alpha.map({a:i for i,a in enumerate(alphas)})
  best=t[t.tie].sort_values('ord').copy();best['all_ties']=best.groupby(idx).alpha.transform(';'.join);best['selected']=best.alpha;best['alpha']='max';tables.extend([t,best.drop_duplicates(idx)])
 d=pd.concat(tables,ignore_index=True).drop(columns='ord');h=['type','method','smooth','merged','alpha'];d=d[d.source!='ALL'];g=d.groupby(h);allrows=g[['F1','precision','recall']].mean().join(g[['tp','fp','fn','n','F1_zero','precision_zero','recall_zero']].sum()).reset_index();allrows['source']='ALL';return pd.concat([d,allrows],ignore_index=True)

def analyze(data):
 saved=defaultdict(list);ref_checks={}
 for scope in ['U350','U279']:
  x={k:(v if scope=='U350' else v[v.overlap==0]) for k,v in data.items()}
  r=pool(x['alarms'],md);length=x['lengths'];ix=['smooth','alpha','merged','method'];q=[]
  for keys in [ix+['source'],ix]:
   u=length.groupby(keys).length.quantile([.5,.95]).unstack().rename(columns={.5:'median',.95:'p95'}).reset_index()
   if 'source' not in keys:u['source']='ALL'
   q.append(u)
  r=r.merge(pd.concat(q),on=ix+['source'],how='left',validate='one_to_one');r['FP_per10k']=1e4*r.FP/r['T'];r['outside_rate']=r.outside/r.normal_points;r['FN_rate']=r.FN/r.events;r['normal_trigger']=r.normal_alerted/r.normal_n
  f=f1(r);e=pool(x['events'],wd)
  for m in methods:
   for num,den in [('C','N'),('P','N'),('P','C')]:e[m+'_'+num+den]=e[m+'_'+num]/e['N' if den=='N' else m+'_C']
  for t in ['P','C']:
   e[t+'_retained']=e[t+'_both']/e['N0_'+t];assert (e[t+'_both']+e[t+'_loss']==e['N0_'+t]).all() and (e[t+'_both']+e[t+'_gain']==e['M2_'+t]).all()
  for m in ['M2','N0']:e[m+'_common_rate']=e[m+'_common_P']/e.common
  assert (e.common==e.C_both).all()
  for col in ['N','N0_P','N0_C','M2_P','M2_C']:
   w=e.pivot(index=cond+['source'],columns='width',values=col);assert (w.one+w.two60==w.short).all() and (w.short+w.long==w['all']).all()
  dense=pool(x['dense'],md);swap=pool(x['swaps'],md+['peak_source','width']);shift=pool(x['shifts'],md+['width']);shift['excess_C']=shift.C-shift.chance_C;shift['excess_P']=shift.P-shift.chance_P
  swap['author_F1']=(2*swap.TP/(2*swap.TP+swap.FP+swap.FN)).fillna(0)
  det=x['detail'];dist=[]
  for src,h in [('ALL',det),*list(det.groupby('source'))]:
   for a,j in h.groupby('alpha'):
    for width,mask in [('all',j.width.notna()),('short',j.width!='long'),('long',j.width=='long'),('one',j.width=='one'),('two60',j.width=='two60')]:
     v=j[mask&(j.C_transition=='both')];dd=dict(source=src,alpha=a,width=width,common=len(v))
     for m in ['M2','N0']:dd[m+'_median']=v[m+'_distance'].median();dd[m+'_P90']=v[m+'_distance'].quantile(.9)
     dist.append(dd)
  def baseline(t):return t[(t.source=='ALL')&(t.smooth=='Bi')&(t.alpha=='0.1')&(t.merged==0)]
  rb=baseline(r);eb=baseline(e).set_index('width');h=rb[rb.method=='N0'].iloc[0];res=list(map(int,[h.FP,h.outside,h.FN,eb.loc['short','N'],eb.loc['short','N0_C'],eb.loc['short','N0_P'],eb.loc['one','N0_P'],eb.loc['two60','N0_P']]))
  assert res==([1551,1394394,13620,13640,1609,135,11,124] if scope=='U350' else [1339,1376000,13605,13582,1565,124,10,114]),res;ref_checks[scope]=res
  for name,df in [('risk',r),('f1_by_source',f),('event_summary',e),('dense',dense),('peak_swap',swap),('shift',shift),('distance',pd.DataFrame(dist))]:
   df['scope']=scope;saved[name].append(df)
  def groups(df,keys):
   for key,g in df[df.source!='ALL'].groupby(keys):yield dict(zip(keys,key)),g.set_index('source').sort_index()
  for tag,g in groups(f,['smooth','merged','type','alpha']):
   h={m:g[g.method==m] for m in methods};n=np.ones(len(h['M2']))
   for l,b in contrasts:
    for metric in ['F1','precision','recall']:
     if tag['alpha']=='max' and metric!='F1':continue
     pair(scope,h[l],h[l][metric],h[b][metric],n,n,metric,weight='source',left_method=l,right_method=b,rule='fixed',**tag)
  for tag,g in groups(r,cond):
   h={m:g[g.method==m] for m in methods}
   for l,b in contrasts:
    for metric,num,den in [('FP_rate','FP','T'),('outside_rate','outside','normal_points'),('FN_rate','FN','events'),('missed_rate','missed_all','n'),('empty_rate','empty','n'),('normal_trigger','normal_alerted','normal_n')]:
     rate=metric=='FP_rate';pair(scope,h[l],h[l][num],h[b][num],h[l][den].to_numpy(),h[b][den].to_numpy(),metric,unit='segments/10k' if rate else 'pp',scale=10000 if rate else 100,neg=True,left_method=l,right_method=b,**tag)
  for tag,g in groups(e,wd):
   for l,b in contrasts:
    for num,den in [('C','N'),('P','N'),('P','C')]:
     pair(scope,g,g[l+'_'+num],g[b+'_'+num],g['N' if den=='N' else l+'_C'].to_numpy(),g['N' if den=='N' else b+'_C'].to_numpy(),num+den,left_method=l,right_method=b,**tag)
 for n,v in saved.items():pd.concat(v,ignore_index=True).to_csv(O/(n+'.csv'),index=False)
 write(O/'baseline.json',ref_checks);pd.DataFrame(pairs).to_csv(P/'event_pairs.csv',index=False);pd.DataFrame(drops).to_csv(P/'event_drops.csv',index=False)
if __name__=='__main__':
 print(stamp(),flush=True);write(O/'aggregation_freeze.json',dict(code=digest(__file__),paired=digest(Path('code/paired.py')),start=stamp()));analyze(load());print('DONE',stamp())
