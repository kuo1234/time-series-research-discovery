from base import *
from infer import panels,sample
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
out=root/'statwork';out.mkdir(exist_ok=False);alpha=['0.1','0.01','0.001'];evalarms=['M2','W2_L4','R','V4_BOTH','N0'];data=pd.read_csv(pub/'roster.csv',dtype=str,keep_default_na=False).set_index('key');points=[];loo=[];sens=[];by=[];summ=[];rand=[];sources=[];risks=[]
def csvz(tab,**kw):return pd.read_csv(pub/(tab+'.csv.gz'),**kw)
def div(x,y):return np.divide(x,y,out=np.full(np.broadcast_shapes(np.shape(x),np.shape(y)),np.nan),where=y!=0)
def final(tag,u,v,base,target,delta,num,den,scale=1):
 bs=delta[1:10001];leave=delta[10001:];valid=np.isfinite(bs).sum();ci=np.nanpercentile(bs,[2.5,97.5]);low=np.nanmin(leave);ok=bool(np.isfinite(delta).all() and len(names)>1);h=[panel,tag,u,v];status='INSUFFICIENT' if not ok else 'STABLE_UP' if min(delta[0],low,*ci)>0 else 'STABLE_DOWN' if max(delta[0],np.max(leave),*ci)<0 else 'RISK_UNCERTAIN' if ci[0]<0 else 'NO_STABLE_GAIN';points.append(h+[len(m),len(names),base,target,num,den,delta[0],*ci,valid,low,status]);loo.extend(h+[name,d] for name,d in zip(names,leave))
def contrast(tag,u,v,x,y,d):
 x,y,d=[np.asarray(z,dtype=float) for z in [x,y,d]];assert x.shape==y.shape==d.shape==(len(m),);num=y-x;allv=W@(Z@np.stack([num,d],axis=1));det=div(allv[:,0],allv[:,1]);den=d.sum();final(tag,u,v,div(x.sum(),den).item(),div(y.sum(),den).item(),det,num.sum(),den)
 g=G@np.stack([x,y,d],axis=1);effects=div(g[:,1]-g[:,0],g[:,2]);by.extend([panel,tag,u,v,n,*vals,e] for n,vals,e in zip(names,g,effects));ix=np.argsort(-num,kind='stable')[2:];sens.append([panel,tag,u,v,int((num>1e-12).sum()),int((num< -1e-12).sum()),int((abs(num)<=1e-12).sum()),np.nanmean(effects),div(num[ix].sum(),d[ix].sum()).item()])
def f1(frames,suffix,maximum):
 vals=[]
 for a in alpha if maximum else alpha[:1]:
  x=frames[a][['tp'+suffix,'fp'+suffix,'fn'+suffix]].to_numpy(dtype=float);base=Z@x
  if split=='REAL':
   tp,fp,fn=base.T;vals.append(div(2*tp,2*tp+fp+fn))
  else:
   each=[]
   for n in names:
    mask=(m.source==n).to_numpy();tp,fp,fn=(W@(Z@(x*mask[:,None]))).T;each.append(div(2*tp,2*tp+fp+fn))
   vals.append(np.array(each).T)
 best=np.maximum.reduce(vals)
 if split=='REAL':return div(W@best,W.sum(1))
 value=best.mean(axis=1)
 for i in range(len(names)):value[10001+i]=np.delete(best[10001+i],i).mean()
 return value

def pairf(arms,tag):
 for suffix in ('','11'):
  for maximum in (False,True):
   metrics={arm:f1(frames,suffix,maximum) for arm,frames in arms.items()}
   for arm,q in metrics.items():
    if arm=='M2':continue
    ref=metrics['M2'];final(tag+'_F1'+suffix+('_max' if maximum else '_fixed'),'M2',arm,ref[0],q[0],q-ref,'NA','NA')

def stats(split):
 global m,panel,names,W,Z,G
 f=pd.read_csv(A/(split+'_analysis.csv'),index_col=0);f.index=[key(split,i) for i in f.index];ids=f.index
 mask=roster.loc[ids];rank=ranks.loc[ids];alarm=alarms.loc[ids];rg=rank.groupby(['arm','smooth']);ag=alarm.groupby(['arm','smooth','alpha']);aall={k:df for k,df in ag if k[0] in evalarms};aset={k:df for k,df in rg if k[0] in evalarms};fbase=ag.get_group(('M2','Bi','0.1')).loc[ids];assert np.array_equal(fbase['short'],f.S) and np.array_equal(fbase.long,f.long)
 f['non']=fbase.negatives;f['baselineFP']=fbase.fp;f['fpAfter']=fbase.fp*(1-f.Q) if 'Q' in f else fbase.fp
 if split=='REAL':
  p=panels(split);z=loadmeta();p.update(Full822=z.iloc[:822],Full527=pd.concat([p['U279'],p['New248']]),Tuning48=z.loc[load(O/'preflight.json')['groups']['TUNE']],NoYAHOO822=z.iloc[:822].loc[lambda t:t.source!='YAHOO'])
 else:p=panels(split)
 for panel,m in p.items():
  m=m.copy();m.index=[key(split,k) for k in m.index];names,W,Z=sample(m);G=np.array([m.source.to_numpy()==n for n in names],float);d=f.loc[m.index];one=np.ones(len(m));print(panel,len(d),flush=True)
  smallrank=rank.loc[m.index];summ.append(smallrank.groupby(['arm','smooth'])[['VUS-PR','AP','full','VUS-ROC','AUC-PR','AUC-ROC']].mean().assign(panel=panel,valid=smallrank.groupby(['arm','smooth'])['VUS-PR'].count()).reset_index())
  af=alarm.loc[m.index];af=af.loc[af.alpha.isin(alpha)];g=af.groupby([data.source.reindex(af.index).to_numpy(),'arm','smooth','alpha']);q=g[['tp','fp','fn','tp11','fp11','fn11','shortC','longC','oneC','shortP','longP','oneP','normal','points','active','T','negatives','N','long_frag','all_miss']].sum();q.index.names=['source','arm','smooth','alpha'];sources.append(q.reset_index().assign(panel=panel))
  if panel=='Tuning48':continue
  for sm in ['NONE','Bi','CAP240']:
   arrays={name:x.loc[m.index] for (name,t),x in aset.items() if t==sm and set(m.index)<=set(x.index)}
   for u,v in [('M2','W2_L4'),('M2','R'),('V4_BOTH','W2_L4'),('M2','V4_BOTH'),('N0','M2'),('N0','R'),('N0','W2_L4')]:
    if u not in arrays or v not in arrays:continue
    for metric in ('VUS-PR','AP','full'):
     x=arrays[u][metric];y=arrays[v][metric];assert np.array_equal(x.notna(),y.notna());contrast(sm+'_'+metric,u,v,x.fillna(0),y.fillna(0),x.notna())
   if sm=='NONE':continue
   arms={arm:{a:aall[arm,sm,a].loc[m.index] for a in alpha} for arm in arrays}
   if 'Q' in d:
    rej={}
    for a,x in arms['M2'].items():
     x=x.copy();rejected=d.Q==1;x.loc[rejected,['tp','fp','tp11','fp11','normal','active','shortC','oneC','longC','shortP','oneP','longP']]=0
     for n in ['fn','fn11']:x.loc[rejected,n]=x.loc[rejected,'N']
     rej[a]=x
    arms['Q']=rej
   pairf(arms,sm)
   for u in ['R','W2_L4','Q']:
    if u not in arms:continue
    x=arms['M2']['0.1'];y=arms[u]['0.1']
    for n,de in [('fp','T'),('normal','negatives'),('fn','N'),('oneC','single'),('shortC','short'),('longC','long'),('oneP','single'),('shortP','short'),('longP','long')]:contrast(sm+'_'+n+'_per_'+de,'M2',u,x[n],y[n],x[de])
   for risk,den in [('fp','T'),('normal','negatives')]:
    pool={}
    for u in arms:
     for a,frame in arms[u].items():pool[u,a]=(frame[risk].sum()/frame[den].sum(),frame.shortC.sum()/frame.short.sum())
    for a in alpha:
     cap=pool['M2',a][0]
     for u in arms:
      opts=[(pool[u,b][1],b,pool[u,b][0]) for b in alpha if pool[u,b][0]<=cap];best=max(opts) if opts else ('NA','UNREACHABLE','NA');risks.append([panel,sm,risk,a,cap,u,*best])
  raw='DONLY_RAW';lock='DONLY_LOCK2';l4='L4_LOCK2';res='DONLY_RES';br='L4_RAW'
  for u,v in [(raw,lock),(br,l4),(lock,l4),(lock,res),(raw,res),(raw,br)]:
   for metric,den in [('S','S'),('one','single'),('long','long'),('normal','T'),('pair','pairs'),('window','N')]:contrast('loc_'+metric,u,v,d[u+'_'+metric],d[v+'_'+metric],d[den])
  contrast('loc_interaction','B+C','D+A',d[br]+d[lock],d[l4]+d[raw],d.S)
  for c in ['CAP240K','BiK2','CAP240K2']:contrast('loc_'+c,raw,lock,d[c+raw],d[c+lock],d.S)
  for item in ['S','out','long','norm','empty','outwin','out2']:
   for arm in ['VIS','TIME']:
    for pool in ['ALL','OUT']:contrast('W6_'+pool+'_'+item,'TOP',arm,d[pool+'TOP_'+item],d[pool+arm+'_'+item],one)
  for arm in ['SINGLE','SAFE','MID','RECOVERY']:
   for stat in ['valid','fp','frag','C','one','lost']:contrast('W4_'+stat,'MARK',arm,d['MARK_'+stat],d[arm+'_'+stat],one)
  for pref in ['DONLY_JITTER','DONLY_REFRAND','L4RAND']:
   vals=[d[n].sum() for n in d if n.startswith(pref) and not n.endswith('_RAW')];assert len(vals)==20;rand.append([panel,pref,'short_M',min(vals),np.mean(vals),max(vals)])
  if 'Q' in d:
   contrast('Q_normal_activation','KEEP','Q',d.normalActive,d.QnormalActive,d.normalFile);contrast('Q_new_missed_files','KEEP','Q',one*0,d.Qbad,one);contrast('Q_lost_visible','KEEP','Q',one*0,d.Qmiss,d.visibleAll)
  statsums.append(dict(panel=panel,**d.sum().to_dict()))
if __name__=='__main__':
 roster=data;statsums=[];ranks=csvz('rank/rank',usecols=['key','arm','smooth','VUS-PR','AP','full','VUS-ROC','AUC-ROC','AUC-PR']).set_index('key');alarms=csvz('alarm/alarms',dtype={'alpha':str}).set_index('key')
 for split in stages:stats(split)
 def emit(rows,cols,f):pd.DataFrame(rows,columns=cols.split()).to_csv(out/(f+'.csv'),na_rep='NA',index=False)
 emit(points,'panel endpoint left right files groups left_value right_value delta_num denominator delta lower upper valid min_leave_one status','paired');emit(loo,'panel endpoint left right omitted delta','leave_one');emit(sens,'panel endpoint left right up down ties equal_source drop_two','sensitivity');emit(by,'panel endpoint left right source left_sum right_sum denominator delta','effects');emit(rand,'panel family metric min mean max','random');emit(risks,'panel smooth risk ref_alpha cap arm short_recall alpha attained','matched_risk');pd.concat(summ).to_csv(out/'ranking.csv',na_rep='NA',index=False);pd.DataFrame(statsums).to_csv(out/'counts.csv',na_rep='NA',index=False);pd.concat(sources).to_csv(out/'source.csv',index=False);print('DONE',len(points))
