from verified import *
from collections import Counter

def record(s,k,t,a,b,meta):
 y,_=truth(s,k,a);ev=intervals(y);short={j for j,(l,h) in enumerate(ev) if h-l<=60};assert len(short)==t['short'];single={j for j in short if ev[j][1]-ev[j][0]==1};assert len(single)==t['single']
 c=dict(N=t['N'],S=t['short'],single=t['single'],pairs=t['pairs'],long=t['long'],T=t['T']);raw='DONLY_RAW';lock='DONLY_LOCK2';base=['DONLY_RAW','L4_RAW','DONLY_LOCK2','L4_LOCK2','DONLY_RES','DONLY_WRONG','DONLY_CONV','DONLY_REV','DONLY_OPPOSITE','DONLY_POS','DONLY_NEG','DONLY_MID','DONLY_RES_REV','SPREAD_LOCK2','SPREAD_RAW','SHIFT4_LOCK2','FIX4_LOCK2','PATCH4_LOCK2','L8_LOCK2','L12_LOCK2','NATIVE_LOCK2','SWITCH_LOCK2'];H={}
 for r in t['local']:
  sm,al,budget,n=r[:4]
  if al!='0.1':continue
  if sm=='Bi' and budget=='K':
   if n in base or n.startswith(('DONLY_JITTER','DONLY_REFRAND','L4RAND')):
    c[n]=r[6];H[n]=set(r[-1])&short;assert len(H[n])==r[6];
    if n in base:
     for key,v in zip(('slots','pts','S','one','long','pair','normal','repeat','move','window','winshort','upper'),r[4:16]):c[n+'_'+key]=v
  elif n in [raw,lock]:c[sm+budget+n]=r[6]
 for l,r,m in [(lock,raw,'w1'),('L4_LOCK2',lock,'w2'),('DONLY_RES',lock,'w3')]:c[m+'new']=len(H[l]-H[r]);c[m+'lost']=len(H[r]-H[l]);c[m+'delta']=c[l]-c[r];assert c[m+'delta']==c[m+'new']-c[m+'lost']
 c['onlyD']=len(H['L4_LOCK2']-(H[raw]|H[lock]|H['L4_RAW']));c['inter']=c['L4_LOCK2']-c['L4_RAW']-c[lock]+c[raw];c['cap']=c['CAP240K'+lock]-c['CAP240K'+raw];c['k2']=c['BiK2'+lock]-c['BiK2'+raw];c['wins']=int(c['w1delta']>0);c['losses']=int(c['w1delta']<0)
 alarm=next(r for sm,al,r in t['alarms'] if sm=='Bi' and al=='0.1');c.update(visible=alarm['C'][0],active=alarm['active'],visibleAll=len(alarm['c']),normalFile=int(t['N']==0));c['normalActive']=c['normalFile']*c['active']
 for sm,m,n,items,val,arg,q in t['cuts']:
  if sm!='Bi' or m!='DONLY' or n not in ['MARK','SAFE','RECOVERY','NO_COARSE','NO_HALF','MID','SINGLE']:continue
  c.update({n+'_'+x:v for x,v in dict(cuts=len(items),valid=len(set(val)),arg=len(set(arg)),fp=q['fp'],tp11=q['tp11'],fp11=q['fp11'],fn11=q['fn11'],frag=len(q['fragmented']),newfrag=len(set(q['fragmented'])-set(alarm['fragmented'])),lost=len(set(alarm['c'])-set(q['c'])),C=q['C'][0],one=q['C'][1]).items()})
 for r in t['cells']:
  pool,arm=r[:2]
  if arm in ['TOP','VIS','TIME','Q4','SHIFT']:
   c.update({pool+arm+'_'+x:r[idx] for x,idx in dict(k=2,S=3,long=5,out=7,norm=11,empty=12,outwin=15,out2=16,cap=19).items()})
 if b['gate']:
  c['eligible']=int(k in b['gate']['eligible']);c['Q']=int(k in b['gate']['arms']['Q']);c['Qbad']=c['Q']*int(bool(alarm['c']));c['Qmiss']=c['Q']*len(alarm['c']);c['Qnormal']=c['Q']*c['normalFile'];c['QnormalActive']=(1-c['Q'])*c['normalActive'];c['Qhidden']=int(bool(t['N']) and c['Q']);
  for n,keys in b['gate']['arms'].items():
   c['miss_'+n]=int(k in keys)*len(alarm['c']);c['suppress_'+n]=int(k in keys)*c['normalActive']
 p=B/s/'pred'/k;assert sha(p/'seal.json')==b['files'][k];assert sha(p/'views.pkl.gz')==load(p/'seal.json')['files']['views.pkl.gz'];v=pickle.loads(gzip.decompress((p/'views.pkl.gz').read_bytes()));h=v['handoff'];assert h['answers']=='NOT_RUN';c['moved']=sum(j['proposed']!=j['raw_seed'] for j in h['slots']);c['usable']=sum(j['accepted']!=j['raw_seed'] for j in h['slots']);c['offered']=sum(bool(j['offer']) and j['offer'][0]<=j['proposed']<j['offer'][1] for j in h['slots']);c['visibleSlots']=sum(j['visible'] for j in h['slots']);c['images']=len(h['selected']);c['visibleExact']=h0=t['handoff']['visible'][0]
 for n,points in [('H1',h['H1']),('H2',h['H2'])]:c[n]=len(set(hit(points,ev))&short)
 assert c['H1']==c[raw] and c['usable']<=c['moved']
 if s!='REAL' and meta[k]['variant'] in ['X4','X5']:
  physical=meta[k]['physical'];detail=v['detail']['Bi','0.1','K'];
  for n in [raw,lock,'DONLY_RES']:
   ys=[slot[2] for i,slots in detail[n] for slot in slots];points=[]
   for lo,hi in physical:
    x=min(ys,key=lambda x:(abs(2*x-lo-hi+1),x),default=-10000);points.append(x if lo-12<=x<hi+12 else None)
   shift[meta[k]['family'],meta[k]['base'],n,meta[k]['variant']]=points
 return c
if __name__=='__main__':
 for s in sys.argv[1:]:
  a,b=sealed(s);shift={};p=B/s/'truth.json';meta={} if s=='REAL' else load(p);assert not meta or sha(p)==load(O/(s+'_input.json'))['truth'];data={}
  for k,t in tables(s):data[k]=record(s,k,t,a,b,meta)
  df=pd.DataFrame.from_dict(data,orient='index');assert not df.isna().any().any();df.to_csv(A/(s+'_analysis.csv'),mode='x');print(s,len(df),df[['w1new','w1lost','w1delta']].sum().to_dict(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,stamp())
  for arm in ['DONLY_RAW','DONLY_LOCK2','DONLY_RES']:
   votes=Counter()
   for (f,j,n,variant),points in shift.items():
    if n==arm and variant=='X4':
     for i,(x,y) in enumerate(zip(points,shift[f,j,n,'X5'])):
      votes['N']+=1
      if x is None or y is None:votes['missing']+=1;continue
      d=(y-x)*(-1)**i;votes['correct' if d>0 else 'same' if d==0 else 'opposite']+=1;votes['exact']+=int(d==1)
   if votes:print(s,arm,dict(votes))
