from base import *
from bisect import bisect_right
import math

def run(job):
 s,i,keys=job;folder=root/f'{s}_{i}';folder.mkdir();w=Writer(folder);a,b=sealed(s);maps=load(O/f'{s}_maps.json')['files'] if s!='REAL' else {};glob=load(B/'global3/DEV3.json')['records'] if s=='DEV3' else {}
 for ix,k in enumerate(keys):
  if ix%32==0:cool();print(s,i,ix,len(keys),stamp())
  kk=key(s,k);add=lambda tab,cols,*row:w.add(tab,cols,s,kk,*row)
  r,rs=result(data[s][0][k]);t,es=result(data[s][1][k]);p=B/s/'pred'/k;assert sha(p/'seal.json')==b['files'][k];seal=load(p/'seal.json');assert all(sha(p/u)==h for u,h in seal['files'].items());y,win=truth(s,k,a);T=len(y);ev=intervals(y);N=len(ev);assert T==t['T']==seal['T'] and N==t['N'];assert {x['arm'] for x in r['files']}==set(seal['arms']);m=maps.get(k,{}).get('cost',{});g=glob.get(k,{})
  add('stats/cost','prediction_s rank_wall_s rank_unique_cpu_s event_s images forward_s peak_bytes global_images global_s',seal['seconds'],rs,r['worker_seconds'],es,m.get('images',0),m.get('seconds',0),m.get('peak',0),g.get('images',0),g.get('seconds',0))
  if g:
   with np.load(B/'global3'/s/(k+'.npz')) as z:
    for n in ['R3','R4']:
     x=z[n];assert len(x)==T and np.isfinite(x).all();add('visual/global','arm windows images_shared covered flip_mae seam_mean pure hybrid',n,g['windows'],g['images'],T,np.abs(x-z[n+'_FLIP']).mean(),z['R4_SEAM'].mean() if n=='R4' else '',n,n+'_HYBRID')
  cols='arm smooth T w status constant diagnostic cache_hit seconds AP AUC-PR AUC-ROC VUS-PR VUS-ROC Standard-F1 PA-F1 Event-based-F1 R-based-F1 Affiliation-F full check fast250'
  for x in r['files']:
   assert x['T']==T and x['w']==win and not set(x)-set(cols.split())-{'hash'} and all(math.isfinite(v) for v in x.values() if isinstance(v,float));add('rank/rank',cols+' digest',*(x.get(z,'') for z in cols.split()),anon(kk,x['hash']))
  for row in t['exchange']:
   def sparse(v):return ';'.join(f'{j}:{n}' for j,n in enumerate(v) if n)
   assert sum(row[15])==sum(row[16])==row[3]
   add('rank/exchange','arm budget cap swap in_true out_true segments lost_short lost_one lost_long lost_pair_set new_short new_one new_long new_pair_set gain_bins loss_bins splits singleton_rank_gain',*row[:15],sparse(row[15]),sparse(row[16]),*row[17:])
  risk=readz(p/'risk.npz');single=np.zeros(T,bool);long=np.zeros(T,bool);ids=[-1]*T;eid={-1:'NORMAL'};classes=[];gaps={};evrows=[]
  for j,(l,h) in enumerate(ev):
   eid[j]=anon(kk,'event',j)[:14];ids[l:h]=[j]*(h-l);classes.append(bisect_right([2,6,61],h-l));evrows.append((eid[j],classes[-1]))
   if h-l==1:single[l]=True
   if h-l>60:long[l:h]=True
   if j and max(classes[-2:])<3 and l-ev[j-1][1]<240:gaps[j-1]=bisect_right([5,13,33,60,120],l-ev[j-1][1])
  assert len(set(eid.values()))==N+1 and len(gaps)==t['pairs']
  for e,c in sorted(evrows):add('alarm/events','eid size_bin',e,c)
  with np.load(p/'scores.npz') as z:
   d=z['M2'];u=z['UP4']-d;v=z['R1']-d;assert np.all((v>=0)&(v<=u));cut=(risk['discount']<1)&(u>0)
   for j,(level,mask) in enumerate(zip(risk['levels'],risk['new'])):
    base=top(d,int(level[0]));after=top(d+v,int(level[0]));add('rank/risk','level k before after growth isolated segments cut singleton_cut singleton_lost long_retained long_base total valid fraction_removed zero population',j,int(level[0]),int(level[1]),int(level[2]),level[3],mask.sum(),len(bounds(mask)),(mask&cut).sum(),(single&mask&cut).sum(),(single&base&~after).sum(),(long&base&after).sum(),(long&base).sum(),float(risk['total']),float(risk['valid']),1-float(risk['valid']/risk['total']) if risk['total'] else 0,int(risk['zero']),sparse(t['bin_population']))
  for row in t['alarms']:
   assert row[6]+row[8]==N;add('alarm/alarms','arm sm alpha TP FP FN TP11 FP11 FN11 points wrong fragments Cs C1 Cl Cp Ps P1 Pl Pp all_missed',*row,int(N>0 and row[5]==N))
  for n,sm,dense in t['dense']:add('alarm/grid','arm sm empty_wrong_short_j20_to80',n,sm,';'.join(','.join(map(str,x)) for x in dense))
  view=pickle.loads(gzip.decompress((p/'views.pkl.gz').read_bytes()));h=view['handoff'];assert h['answers']=='NOT_RUN' and len(h['selected'])<=64
  def estring(hit):return ';'.join(sorted(eid[j] for j in hit))
  for n,hh in t['handoff'].items():
   lim=hh['limit'];rows=h['groups'][n];occ={q[2] for q in rows};assert len(occ)==len(rows)==len({q[7] for q in rows});assert all((adopt==orig or (ready and order and lo<=adopt<hi and abs(adopt-orig)<=2 and adopt not in occ)) for _,order,orig,x,lo,hi,ready,adopt,visible in rows)
   add('handoff/availability','arm H0_views K visible ready moved H1_short H1_one H1_long H1_pairs H2_short H2_one H2_long H2_pairs lost_long max11 safe_short offered11 long_kept possible joint',n,len(h['selected']),len(rows),hh['visible'],sum(q[6] for q in rows),sum(q[2]!=q[7] for q in rows),*hh['before'],*hh['after'],hh['lost_long'],lim['total'],lim['short_safe'],lim['offered'],lim['long_kept'],len(lim['possible']),len(lim['joint']))
  hand={(n,j,u):(int(ok),int(ready),eid[ids[ad]]) for n,rows in h['groups'].items() for j,u,_,_,_,_,ready,ad,ok in rows}
  hits={tuple(row[:4]):set(row[13]) for row in t['local']};boxes={};gapcounts=collections.Counter(gaps.values());lengths=collections.Counter(classes)
  add('stats/counts','T N short one long pairs normal size2_5 size6_60',T,N,t['short'],t['one'],t['long'],len(gaps),int(T-y.sum()),lengths[1],lengths[2])
  for curve,sm,bd,arm,K,W,short,one,lng,pair,norm,rep,ma,hit,near in t['local']:
   group=curve,sm,bd;sig=(*group,arm);detail=view['detail'][group];grid=detail['grid'];slots=detail['slots'][arm];before=hits[*group,'A'];after=hits[sig];assert short+lng+norm+rep==K and len(after)==short+lng and len(slots)==len(grid)
   cc=collections.Counter(classes[e] for e in hit);assert cc[3]==lng and cc[0]==one
   add('local/windows','curve sm budget arm K width short one long pair normal repeat window11 near1 near2 near4 near12 size2_5 size6_60 hit_ids',*sig,K,W,short,one,lng,pair,norm,rep,ma,*near,cc[1],cc[2],estring(hit))
   both=collections.Counter(gaps[j] for j in after if j in gaps and j+1 in after);assert sum(both.values())==pair
   if gaps:add('local/pairs','curve sm budget arm n0 n1 n2 n3 n4 n5 both0 both1 both2 both3 both4 both5',*sig,*(gapcounts[z] for z in range(6)),*(both[z] for z in range(6)))
   for ref in (['A','C','D'] if group==('M2','Bi','K') else ['A']):
    old=hits[*group,ref];cnt=collections.Counter((int(e in old)*2+int(e in after),classes[e]==3) for e in old|after)
    add('local/four','curve sm budget arm ref s11 s10 s01 s00 l11 l10 l01 l00',*sig,ref,*(num for islong,den in [(False,t['short']),(True,t['long'])] for num in [cnt[3,islong],cnt[2,islong],cnt[1,islong],den-sum(cnt[i,islong] for i in (1,2,3))]))
   if group not in boxes:boxes[group]=[anon(kk,curve,sm,j)[:14] for j in range(len(grid))]
   seen=set();actual=0;dup=0;normal=0
   for j,ss in sorted(slots,key=lambda z:boxes[group][z[0]]):
    l,r,primary,num=grid[j];box=boxes[group][j];assert len(ss)==num and ss[0][1]==ss[0][2]==primary
    for order,seed,x,_,_,_,_,_,_,lo,hi,why,wl,wr in ss:
     assert l<=lo<=seed<hi<=r and lo<=x<hi and abs(x-seed)<=2;pre=ids[seed];post=ids[x];repeat=int(post in seen);dup+=repeat;normal+=post<0;actual+=1
     if post>=0:seen.add(post)
     extra=hand.get((arm,j,order),('','','')) if group==('M2','Bi','K') else ('','','')
     add('local/slots','curve sm budget arm box order K before after duplicate shift reason width_bin in_window visible ready simulated',*sig,box,order,num,eid[pre],eid[post],repeat,x-seed,why,bisect_right([120,240,480,960],r-l),int(wl<=x<wr),*extra)
     if pre>=0 and classes[pre]==3 and pre not in after:
      a0,b0=ev[pre];add('local/loss_bins','curve sm budget arm box order eid shift width_bin left_bin right_bin seed_in_window',*sig,box,order,eid[pre],x-seed,bisect_right([120,240,480,960],r-l),min(4,seed-a0),min(4,b0-1-seed),int(wl<=seed<wr))
   assert (actual,dup,normal,seen)==(K,rep,norm,after)
  for group,detail in view['detail'].items():
   for arm,log in detail['choices'].items():
    add('local/choices','curve sm budget mode comparisons alternative replacements misses',*group,arm,sum(len(x) for x in log),sum(x!=y0 for rows in log for _,x,y0,z,miss in rows),sum(x!=z for rows in log for _,x,y0,z,miss in rows),sum(miss for rows in log for _,x,y0,z,miss in rows))
 w.close();return folder

data={s:[read(s,'rank'),read(s,'event')] for s in stages};jobs=[]
for s in stages:
 keys=sorted(data[s][0],key=lambda k:key(s,k));jobs.extend((s,i,keys[i::4]) for i in range(4))
if __name__=='__main__':
 if sys.argv[1:]==['test']:
  root=root/'test';root.mkdir();jobs=[(s,0,keys[:2]) for s,i,keys in jobs if not i]
 with get_context('fork').Pool(5) as pool:folders=pool.map(run,jobs,chunksize=1)
 if root.name!='test':dump(root/'totals.json',merge(folders))
 print('EXPORT OK')
