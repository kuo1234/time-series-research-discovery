import numpy as np,pandas as pd
from scipy.special import ndtri
def hcurve(d,s):
 span=max(1,len(d)//100);span=min(span,240) if s=='CAP240' else span
 def ew(v):return pd.Series(v,dtype=float).ewm(span=span,adjust=True).mean().to_numpy()
 return (ew(d)+ew(d[::-1])[::-1])/2
def thresh(h,a):return float(h.mean()+ndtri(1-float(a))*h.std())
def norm(d):return (d-d.mean())/d.std() if np.ptp(d) and d.std() else np.zeros_like(d)
def top(h,k):
 t=np.zeros(len(h),bool);t[np.argsort(-h,kind='stable')[:k]]=True;return t

def natural(d):
 n=len(d);edge=np.r_[0,np.flatnonzero(d[1:]!=d[:-1])+1,n];l=edge[:-1];r=edge[1:];x=d[l];ok=np.r_[True,x[1:]>x[:-1]] & np.r_[x[:-1]>x[1:],True] & ((l>0)|(r<n));return l[ok],r[ok]
def prominence(d,z,l,r):
 value=z[l];pr=np.full(len(l),np.inf)
 for start,step in [(l-1,-1),(r,1)]:
  active=(start>=0)&(start<len(d));exists=active.copy();floor=value.copy()
  for i in range(30):
   j=start+i*step;active&=(j>=0)&(j<len(d));j=np.clip(j,0,len(d)-1);active&=d[j]<=d[l];floor=np.where(active,np.minimum(floor,z[j]),floor)
  pr=np.minimum(pr,np.where(exists,value-floor,np.inf))
 return pr

def valley(d,z,p,r):
 if r-p<2:return [p,r,None,'adjacent',None,None,None]
 v=p+1+int(d[p+1:r].argmin());depth=min(z[p],z[r])-z[v]
 if depth<.5:return [p,r,depth,'shallow',None,None,None]
 a,b=v,v+1;level=z[v]+.25*depth
 while a>p+1 and z[a-1]<=level:a-=1
 while b<r and z[b]<=level:b+=1
 return [p,r,depth,'cut',a,b,p+1+(r-p-1-(b-a))//2]
def split(a,b,i,ps,cuts,mid=False):
 res=[];u=a
 for _,_,_,flag,x,y,j in cuts:
  if flag!='cut':continue
  if mid:x,y=j,j+y-x
  res.append([u,x,i,[p for p in ps if u<=p<x]]);u=y
 res.append([u,b,i,[p for p in ps if u<=p<b]]);return res

def select(d,z,h,a,b,l,pr):
 p=a+int(np.argmax(d[a:b]));idx=range(*np.searchsorted(l,[a,b]));ids=[int(i) for i in idx if l[i]!=p]
 height=sorted(ids,key=lambda i:(-d[l[i]],i));prom=sorted(ids,key=lambda i:(-pr[i],-d[l[i]],i));good=[i for i in prom if z[l[i]]>=1 and pr[i]>=.25];ps=sorted([p]+[int(l[i]) for i in good[:3]])
 return p,height,prom,good,ps

