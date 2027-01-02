from common import *
import localize as loc
from grid import build,digest
from collections import defaultdict

def reproject(w,ss):
 seq=sorted(ss,key=lambda v:v[1]);h=min(5,(w.b-w.a)//len(seq));ps=[s[2] for s in seq];assert ps==sorted(set(ps))
 for s,l in zip(seq,project(ps,w.a,w.b,h)):
  s[-2:]=[int(l),int(l)+h];assert w.a<=l<l+h<=w.b and s[9]<=s[2]<s[10] and abs(s[1]-s[2])<=2
 return ss

def trial(w,seeds,g,ctx,m):
 ss=loc.refine(w,seeds,g,None,'LOCK2');meta=[]
 for j,t,x,i,s,col,phase,l,r,lo,hi,why,wl,wr in ss:
  y=x+int(np.sign(x-t));v=g['dual'][i,lo-s:hi-s];inside=l<=y<r;assert w.a<=l<r<=w.b
  ok_d=inside and min(ctx.r[x],ctx.r[y])>=ctx.r[t]-.025
  ok_q=inside and min(m['L4'][x],m['L4'][y])>=m['L4'][t]-.025 and np.isfinite(v).all() and (v==v.max()).sum()==1
  meta.append((w.b-w.a<120,abs(x-t)==1,bool(ok_d),bool(ok_q)))
 return ss,meta

def accept(w,ss,meta,mode,random=None):
 out=[]
 for row,(thin,one,d,q) in zip(ss,meta):
  u=row.copy();j,t,x=u[:3];take={'SAFE':thin or (one and d and q),'THIN':thin,'ONE':one,'NO_D':thin or (one and q),'NO_Q':thin or (one and d),'LAST':j==len(ss)-1,'RAND':random is not None and (w.i,j) in random}[mode]
  if not j or not take:u[2]=t;u[11]='fallback'
  else:u[11]=mode
  out.append(u)
 return reproject(w,out)

def mixed(w,K,ctx,m,mode,rs=None):
 ps=[w.p];pool=w.H.copy();q=m['L4'];v=m['L12'];log=[]
 while len(ps)<K:
  j=len(ps);mix=(q+v)/2 if (j>1)!=(mode=='REVERSE') else q
  def best(z):return min(pool,key=lambda t:(-(.5*ctx.r[t]+.3*z[t]+.2*min(1,min(abs(t-h) for h in ps)/12)),-ctx.d[t],t))
  x=best(ctx.r);y=best(mix);t=y;miss=False
  if j>1 and mode not in ['MIX','REVERSE']:
   if not ((mode=='NO_D' or ctx.r[y]>=ctx.r[x]-.05) and q[y]>q[x] and (mode=='NO12' or v[y]>=v[x])):t=x
   if rs is not None and t!=x:
    bucket=lambda u:int(np.floor((ctx.r[x]-ctx.r[u])/.01));opts=sorted(u for u in pool if u not in (x,y) and bucket(u)==bucket(y));miss=not opts;t=int(rs.choice(opts)) if opts else x
  log.append((j,x,y,t,miss));ps.append(t);pool.remove(t)
 return ps,log

def select(k,z,g,d,m,qs,sm,budget,full=True):
 f,c=features(z);ctx=context(d,f,c);h=hcurve(d,sm);pp=parents(ctx,h,bounds(h>thresh(h,.1)),'0.1');K=[len(w.p2) if budget=='K' else min(2,len(w.H)+1) for w in pp];out={};logs={}
 def add(name,groups,mode):
  assert all(len(ps)==n and ps[0]==w.p and len(set(ps))==n for w,n,ps in zip(pp,K,groups));out[name]=[(w.i,loc.refine(w,ps,g,None,mode)) for w,ps in zip(pp,groups)]
 def standard(name,layer=None):return [loc.seed_order(w,ctx,n,name,layer) for w,n in zip(pp,K)]
 def safety(name,groups):
  cases=[trial(w,s,g,ctx,m) for w,s in zip(pp,groups)];out[name]=[(w.i,accept(w,*t,'SAFE')) for w,t in zip(pp,cases)];return cases
 a=standard('DONLY');b=standard('L4',m['L4']);add('A',a,'RAW');add('C',a,'LOCK2');add('B',b,'RAW');add('D',b,'LOCK2');cases=safety('L1_SAFE',a);safety('B_SAFE',b)
 if full:
  for n in ('P2','HEIGHT'):
   if n=='P2' and budget=='K2':continue
   add(n,standard(n),'RAW')
  for mode in ['THIN','ONE','NO_D','NO_Q']:out['L1_'+mode]=[(w.i,accept(w,*t,mode)) for w,t in zip(pp,cases)]
  out['B_LAST']=[(w.i,accept(w,*trial(w,s,g,ctx,m),'LAST')) for w,s in zip(pp,b)]
  for mode in ['MIX','REVERSE','GUARD','NO_D','NO12']:
   selected=[mixed(w,n,ctx,m,mode) for w,n in zip(pp,K)];groups=[v[0] for v in selected];logs[mode]=[v[1] for v in selected]
   for opt in ['RAW','LOCK2']:add('L2_'+mode+'_'+opt,groups,opt)
   if mode=='GUARD':safety('GUARD_SAFE',groups)
  for name,q in {**qs,'L4_12':m['L4_12']}.items():
   groups=standard(name,q)
   for opt in ['RAW','LOCK2']:add(name+'_'+opt,groups,opt)
  if sm=='Bi' and budget=='K':
   for tag,groups in loc.proposals(k,z,g,ctx,pp,m,'K',True):
    if tag=='SWITCH':add(tag,groups,'LOCK2');break
   strata=defaultdict(list)
   for w,(ss,_),(_,actual) in zip(pp,cases,out['L1_SAFE']):
    for v,res in zip(ss,actual):
     if v[1]!=v[2]:strata[(int(np.searchsorted([120,240,480,960],w.b-w.a,side='right')),abs(v[1]-v[2]))].append((w.i,v[0],int(res[1]!=res[2])))
   for rep in range(20):
    rs=rng(k,rep);sel=set()
    for candidates in strata.values():
     for i in rs.permutation(len(candidates))[:sum(t[2] for t in candidates)]:sel.add(candidates[i][:2])
    out['L1_RAND%02d'%rep]=[(w.i,accept(w,*t,'RAND',sel)) for w,t in zip(pp,cases)]
    rs=rng(k,rep);groups=[mixed(w,n,ctx,m,'GUARD',rs) for w,n in zip(pp,K)];logs['RAND%02d'%rep]=[v[1] for v in groups];add('L2_RAND%02d'%rep,[v[0] for v in groups],'LOCK2')
    rs=rng(k,rep);add('RAND%02d'%rep,[loc.seed_order(w,ctx,n,'RAND',rs=rs) for w,n in zip(pp,K)],'RAW')
 assert all([len(v) for _,v in rows]==K and all(s[0][2]==w.p for (_,s),w in zip(rows,pp)) for rows in out.values())
 return dict(grid=[(w.a,w.b,w.p,n) for w,n in zip(pp,K)],slots=out,choices=logs)

def handoff(base,detail):
 cells={v['cell_id']:v for v in base['cells']};selected=set(base['selected']);assert len(selected)<=64;result={}
 assert [(a,b,t) for a,b,t,n in detail['grid']]==[(*p['interval'],p['peak']) for p in base['parents']]
 for arm in ['L1_SAFE','B_SAFE','GUARD_SAFE']:
  records=[];occupied={int(row[1]) for _,ss in detail['slots'][arm] for row in ss}
  for i,ss in detail['slots'][arm]:
   parent=base['parents'][i];w=parent['level']
   for order,t,x,idx,start,col,ph,l,r,lo,hi,why,a,b in ss:
    cid=f'{w}-{t//w}' if w else None;ok=cid in selected and cid in parent['selected'];u,v=cells[cid]['interval'] if ok else (0,0);low=max(lo,a,u);high=min(hi,b,v);ready=bool(order and low<=x<high)
    def accept(reply,current=True):return reply if ready and current and type(reply)==int and low<=reply<high and abs(reply-t)<=2 and reply not in occupied else t
    proposal=int(x);adopt=accept(proposal);assert all(accept(y)==t for y in [None,False,1.5,'reject',int(t-3),int(t+3),int(low-1),int(high),int(t)]) and accept(proposal,False)==t
    assert adopt==t or (ready and abs(adopt-t)<=2);records.append((i,order,t,x,low,high,ready,adopt,ok))
  assert len(records)==len({v[7] for v in records})==len(occupied);result[arm]=records
 return dict(groups=result,selected=base['selected'],identity=digest(base),answers='NOT_RUN')
