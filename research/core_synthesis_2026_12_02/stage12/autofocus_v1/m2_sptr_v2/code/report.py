from core import *
print('START report',stamp());ss=load(O/'score_seal.json');assert ss['scores']==sha(O/'scores.csv.gz') and ss['capacity']==sha(O/'capacity.csv.gz')
ev=pd.read_csv(O/'scores.csv.gz');cap=pd.read_csv(O/'capacity.csv.gz');prefix=['key','group','source','budget','width','arm'];assert not ev.duplicated(prefix).any()
rep=ev[ev.arm.str.startswith('RND')].copy();ev.loc[ev.arm.str.startswith('RND'),'arm']='RANDOM';f=ev.groupby(prefix,as_index=False).mean(numeric_only=True)
scopes={'ALL129':keys,'RRM23':list(a.index),'noStock':list(f.loc[(f.group=='RRM23')&(f.source!='Stock'),'key'].unique()),'Transfer106':sorted(set(keys)-set(a.index))};scopes.update({'source:'+s:g.key.unique() for s,g in f.groupby('source')})
summary=[];draws=[];caps=[];paired=[];gates=[];outcomes=[]
for scope,ks in scopes.items():
 for table,tags,storage in [(f,['budget','width','arm'],summary),(rep,['budget','width','arm'],draws),(cap,['budget','width','kind'],caps)]:
  t=table[table.key.isin(ks)].groupby(tags).sum(numeric_only=True).reset_index();t.insert(0,'scope',scope);t.insert(1,'files',len(ks));storage.append(t)
 if scope.startswith('source:'):continue
 for budget in budgets:
  slab=f[(f.key.isin(ks))&(f.budget==budget)&(f.width==5)];pool=slab.groupby('arm').sum(numeric_only=True);raw=pool.loc['RAW'];assert pool.points.nunique()==pool.slots.nunique()==1
  for arm in ['CONS','DUAL']:
   h=pool.loc[arm];controls=['RAW','RANDOM']+(['DUAL'] if arm=='CONS' else [])
   tests=dict(short_guard=h.short0>=raw.short0,long_guard=h.long0>=raw.long0,empty_guard=h['empty']<=raw['empty'])
   for comp in controls:
    tests['beats_'+comp]=h.short_prox>pool.at[comp,'short_prox']+1e-9
    v=slab.pivot(index=['key','source'],columns='arm',values='short_prox');delta=v[arm]-v[comp];src=delta.groupby(level='source').sum().to_numpy();boot=np.random.default_rng(4218402).choice(src,(10000,len(src))).sum(1)
    paired.append(dict(scope=scope,budget=budget,arm=arm,control=comp,delta=delta.sum(),wins=(delta>1e-9).sum(),ties=(abs(delta)<1e-9).sum(),losses=(delta< -1e-9).sum(),sources=len(src),drop_min=src.sum()-src.max(),drop_max=src.sum()-src.min(),boot025=np.quantile(boot,.025),boot975=np.quantile(boot,.975)))
   gates.append(dict(scope=scope,budget=budget,arm=arm,passed=all(tests.values()),**tests))
for tables,name in [(summary,'summary'),(caps,'capacity_summary'),(draws,'draws')]:write(pd.concat(tables,ignore_index=True),name+'.csv')
write(paired,'paired.csv');write(gates,'gates.csv');decision={b:{m:all(row['passed'] for row in gates if row['budget']==b and row['arm']==m and row['scope']!='ALL129') for m in ['CONS','DUAL']} for b in budgets};save(O/'decision.json',decision);print('DONE report',stamp(),decision)
