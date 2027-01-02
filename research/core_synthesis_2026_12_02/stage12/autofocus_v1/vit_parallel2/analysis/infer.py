from verified import *
R='DONLY_RAW';L='DONLY_LOCK2';D='L4_LOCK2';B4='L4_RAW';W='DONLY_RES'
def panels(s):
 if s!='REAL':
  p=B/s/'truth.json';assert sha(p)==load(O/(s+'_input.json'))['truth'];frame=pd.DataFrame.from_dict({k:[str(r['family']),str(r['base']),r['variant']] for k,r in load(p).items()},orient='index',columns=['source','base','variant']);return {s:frame}
 x=loadmeta();old=x.scope=='old';new=x.scope=='extra';without=x.overlap==0;trio=x.source.isin(['Stock','TAO','TODS']);sets=load(O/'preflight.json')['groups'];return {'U350':x[old],'U279':x[old&without],'Old129':x.loc[sets['OLD']],'REST150':x.loc[sets['REST']],'Other327':x[old&~trio],'New472':x[new],'New248':x[new&without],'Extra224':x[new&~without],'NoYAHOO':x[old&(x.source!='YAHOO')]}
def sample(m):
 syn='base' in m;cl=m.source+'_'+m.base if syn else m.source;names=sorted(m.source.unique());blocks=sorted(cl.unique());ids=pd.Categorical(cl,categories=blocks).codes;g=np.array([names.index(m.source.loc[cl==b].iloc[0]) for b in blocks]);n=len(blocks);rng=np.random.default_rng(4218402);w=np.zeros((10000,n),int)
 for i in (range(len(names)) if syn else [None]):
  x=np.flatnonzero(g==i) if syn else np.arange(n);np.add.at(w,(np.arange(10000)[:,None],rng.choice(x,size=(10000,len(x)))),1)
 assert (w.sum(1)==n).all();return names,np.vstack([np.ones(n),w,g[None,:]!=np.arange(len(names))[:,None]]),np.eye(n)[ids].T

def compare(m,arr,den):
 names,w,z=sample(m);nums=np.asarray(arr);v=w@(z@np.stack([nums,np.asarray(den)],1));d=np.divide(v[:,0],v[:,1],out=np.full(len(v),np.nan),where=v[:,1]>0);boot=d[1:10001];leave=d[10001:];ci=np.nanpercentile(boot,[2.5,97.5]);enough=np.isfinite(d).all() and len(names)>1;return dict(n=int(sum(den)),diff=d[0],lower=ci[0],upper=ci[1],min_loo=np.nanmin(leave) if len(names)>1 else np.nan,stable=enough and min(ci[0],d[0],min(leave))>0,valid=np.isfinite(boot).sum())
if __name__=='__main__':
 stats=[]
 for s in sys.argv[1:]:
  j=pd.read_csv(A/(s+'_analysis.csv'),index_col=0);assert j.index.is_unique
  for name,m in panels(s).items():
   f=j.loc[m.index];v=f.sum();print(name,'N,S,RAW,LOCK,new,lost,delta,wins,losses,minus2,one,long,pairs,normal,windows,winshort,cap,k2',*[int(v[x]) for x in ['N','S',R,L,'w1new','w1lost','w1delta','wins','losses']],int(v['w1delta']-f.w1delta.nlargest(2).sum()),*[int(v[L+'_'+x]-v[R+'_'+x]) for x in ['one','long','pair','normal','window','winshort']],int(v.cap),int(v.k2))
   for n,a in [('W1',f[L]-f[R]),('D-B',f[D]-f[B4]),('D-C',f[D]-f[L]),('interaction',f.inter),('RES-C',f[W]-f[L]),('RES-A',f[W]-f[R])]:
    q=compare(m,a,f.S);stats.append(dict(panel=name,contrast=n,**q));
    if n=='W1':print('diffCIloo_pp',*[round(q[c]*100,5) for c in ('diff','lower','upper','min_loo')],q['stable'],q['valid'])
   if name in ['U350','New472','New248','CHECK2','SHIFT2']:
    print('source',f.groupby(m.source).w1delta.sum().to_dict());print('layer',*[int(v[k]) for k in [R,B4,L,D,'onlyD','inter','L8_LOCK2','L12_LOCK2','FIX4_LOCK2','PATCH4_LOCK2','SHIFT4_LOCK2','SWITCH_LOCK2']]);print('res',*[int(v[k]) for k in [W,'DONLY_CONV','DONLY_WRONG','DONLY_POS','DONLY_NEG','DONLY_REV','DONLY_MID','DONLY_RES_REV']], 'normal vs C',int(v[W+'_normal']-v[L+'_normal']))
    print('randomControls',[(a,round(min(b),1),round(np.mean(b),2),round(max(b),1)) for a in ['DONLY_JITTER','DONLY_REFRAND','L4RAND'] for b in [[v[n] for n in v.index if n.startswith(a) and not n.endswith('_RAW')]]]);print('cuts',[(n,*[int(v[n+'_'+a]) for a in ['cuts','valid','fp','frag','newfrag','lost']]) for n in ['MARK','RECOVERY','MID','SAFE','NO_HALF','NO_COARSE']]);print('outside',[(n,*[int(v[n+'_'+a]) for a in ['S','out','long','norm','empty','out2']]) for n in ['ALLTOP','ALLVIS','ALLTIME','OUTTOP','OUTVIS','OUTTIME']]);print('handoff',*[int(v[k]) for k in [L+'_slots','visibleSlots','offered','moved','usable','H1','H2']]);
    if s!='DEV2':print('reject',*[int(v[n]) for n in ['eligible','Q','normalFile','normalActive','QnormalActive','Qbad','Qmiss','miss_D','miss_Q60']],round(np.mean([v['miss_RAND%02d'%i] for i in range(20)]),2))
    if s!='REAL':print('variants',f.groupby(m.variant)[['w1delta','w3delta','Q','Qmiss']].sum().T.to_string())
 pd.DataFrame(stats).to_csv(A/'estimates.csv',index=False,mode='x')
