from base import *
from datetime import datetime
# Assemble an explicit allowlist of aggregate and anonymous evidence only.
st=pub/'stats';tmp=root/'statwork'
for n in ['paired','leave_one','sensitivity','effects','random','matched_risk','ranking','counts','source']:
 p=(pub/'alarm' if n=='source' else st)/(n+'.csv');assert not p.exists();p.write_text((tmp/(n+'.csv')).read_text().replace('_F111_', '_F1_11_'))
ro=pd.read_csv(pub/'roster.csv',dtype=str,keep_default_na=False).set_index('key');assert ro.index.is_unique
rows={k:v for n in ['rank','loc','w0','sup'] for k,v in load(root/(n+'Counts.json')).items()}
def readgz(n):return pd.read_csv(pub/(n+'.csv.gz'),keep_default_na=False)
q=readgz('rank/reject');q=q[(q.arm=='Q')&(q.smooth=='Bi')&(q.alpha==0.1)].copy();q['source']=q.key.map(ro.source);q['variant']=q.key.map(ro.variant);q['files']=1;q['ood']=1-q.eligible;q['wrong']=q.has_event*q.reject;q.groupby(['split','source','variant'])[['files','eligible','ood','reject','has_event','wrong','active_before','active_after','lost','all_miss_after']].sum().to_csv(st/'reject_by_source.csv')
x=readgz('local/physical');x['mother']=x.key.map(ro.mother);p=x.pivot(index=['split','mother','arm','width','cross','direction'],columns='variant',values='offset').reset_index();p['attempt']=1;p['missing']=((p.X4=='MISS')|(p.X5=='MISS')).astype(int);delta=1+(pd.to_numeric(p.X5,errors='coerce')-pd.to_numeric(p.X4,errors='coerce'))*p.direction;p['correct']=(delta>0).astype(int);p['exact']=(delta==1).astype(int);p['same']=(delta==0).astype(int);p['opposite']=(delta<0).astype(int);p.groupby(['split','arm','cross'])[['attempt','correct','exact','same','opposite','missing']].sum().to_csv(st/'motion.csv');print(p.groupby(['split','arm'])[['attempt','correct','exact']].sum().to_string())
z=readgz('split/reselect');a=readgz('split/counterfactual');jj=z.merge(a,on=['split','key','smooth','method','arm'],validate='1:1');assert len(jj)==len(z) and (jj.cuts_x==jj.cuts_y).all() and (jj.adjacent_seed==jj.valid).all() and (jj.argmax_x==jj.argmax_y).all()
profiles=[]
for n,d in [('W4',a[(a.method=='DONLY')&(a.smooth=='Bi')]),('W6',readgz('outside/cells').query('pool=="ALL"')),('W5Q',readgz('rank/reject').query('smooth=="Bi" and alpha==0.1'))]:
 for s,t in d.groupby('split'):
  f=t[t.arm.str.fullmatch('RAND[0-9]{2}')].groupby('arm').sum(numeric_only=True);assert len(f)==20
  for c in {'W4':['cuts','valid','fp','fragmented'],'W6':['short','out_short','normal','empty'],'W5Q':['reject','lost']}[n]:profiles.append([s,n,c,f[c].min(),f[c].mean(),f[c].max()])
pd.DataFrame(profiles,columns=['split','job','metric','min','mean','max']).to_csv(st/'random_extra.csv',index=False)
reg=pd.read_csv(pub/'receipts/registry.csv',keep_default_na=False).set_index('record');cost=pd.read_csv(st/'cost.csv').set_index('split');tim=readgz('stats/timing');assert set(tim.rank_wall_seconds)=={'NA_MASK_TIMER'};e=readgz('stats/events_time');tm=[]
for s in stages:
 def date(n):return datetime.fromisoformat(reg.at[s+'_'+n+'.json','time'])
 assert date('pred')<=date('opened')<=date('send')<=date('rank');tm.append([s,(date('rank')-date('send')).total_seconds(),tim.loc[tim.split==s,'predict_seconds'].sum(),e.loc[e.split==s,'wall_seconds'].sum(),'NA_MASK_TIMER'])
pd.DataFrame(tm,columns='split rank_queue_wall_seconds prediction_sum_wall_seconds event_sum_wall_seconds rank_worker_seconds'.split()).to_csv(st/'elapsed.csv',index=False)
rank=pd.read_csv(pub/'rank/rank.csv.gz');assert len(rank)==377710 and rank['check'].max()<=1e-9;assert (rank.status=='OK').sum()==337054
ref=load(pub/'receipts/W0.json')['baseline']['panels'];paired=pd.read_csv(st/'paired.csv');rg=pd.read_csv(st/'ranking.csv');err=[]
for panel in ('U350','U279'):
 for sm in ('NONE','Bi','CAP240'):
  for arm in ('M2','N0'):
   val=rg.loc[(rg.panel==panel)&(rg.arm==arm)&(rg.smooth==sm),'VUS-PR'].item();err.append(abs(val-ref[panel][arm+'_'+sm]))
   if sm!='NONE':
    for suf,label in [('_11','match'),('','author')]:
     r=paired[(paired.panel==panel)&(paired.endpoint==sm+'_F1'+suf+'_max')&(paired.left=='M2')&(paired.right=='N0')];value=r.iloc[0]['left_value' if arm=='M2' else 'right_value'];err.append(abs(value-ref[panel][arm+'_'+sm+'_'+label]))
print('BASELINE',len(err),max(err));assert max(err)<=1e-9
assert len(paired)==3436 and paired.duplicated(['panel','endpoint','left','right']).sum()==0
f=load(pub/'freeze.json');assert f['limits']['workers_per_host']==24
checks=dict(run=run,roster=len(ro),native_rows=len(rank),native=dict(rank.status.value_counts()),max_fast_error=rank['check'].max(),baseline_values=len(err),baseline_error=max(err),paired=len(paired),tables=rows,terminal=load(O/'audit_terminal.json'),historical_W0='REPLAY_PASS',scheduling_deviation='POST_SEAL_CPU_WORKER_CAP_EXCEEDED',native_file_timer='NA_MASK_TIMER',handoff='INTERFACE_ONLY',N0_synthetic='POST_SEAL_NOT_SCORED')
dump(pub/'checks.json',checks)
# Hash only explicitly constructed outputs, never the private mappings.
allowed=set(n+'.csv.gz' for n in rows)|{'roster.csv','cache.csv','arm_registry.csv','checks.json','calibration.json','qrule.json','env.json','freeze.json','outside/handoff_checks.json','alarm/source.csv'}|{'stats/'+f+'.csv' for f in 'cost paired leave_one sensitivity effects random matched_risk ranking counts reject_by_source motion random_extra elapsed'.split()}|{'receipts/'+f for f in 'audit_terminal.json review_pending.json registry.csv W0.json supplemental_N0.json X0.csv device.csv'.split()}|{f'receipts/{s}_{mode}{suf}.json' for s in [*stages,'OLD'] for mode in ('rank','event') if not(s=='OLD' and mode=='rank') for suf in ('','_audit')}
assert not any(p.is_symlink() for p in pub.rglob('*'));names={p.relative_to(pub).as_posix() for p in pub.rglob('*') if p.is_file()};assert names==allowed,names^allowed
dump(root/'transfer.json',{n:sha(pub/n) for n in sorted(names)});print('READY',len(names))
