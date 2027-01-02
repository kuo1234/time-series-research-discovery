from paired import *

def tab(name):return frame(O/(name+'.csv'),dtype={'alpha':str})
def compare():
 f=tab('f1_by_source');r=tab('risk');e=tab('event_summary');h=tab('historical').set_index('key');meta=[]
 for scope,t in scopes(h):
  def sub(d):return d[(d.scope==scope)&(d.source!='ALL')].sort_values('source')
  F,R,A=map(sub,[f,r,e]);g=t.groupby('source').size().to_frame('n');n=np.ones(len(g))
  for m in methods:
   for left,right in [(('Bi',0),('NONE',0)),(('CAP240',0),('Bi',0))]+[((s,1),(s,0)) for s in dirs]:
    def take(df,b):
     x=df[(df.smooth==b[0])&(df.merged==b[1])];return x[x.method==m] if 'method' in x else x
    tag=dict(left_method=m,right_method=m,smooth=f'{left[0]}:{left[1]}-{right[0]}:{right[1]}',rule='fixed')
    for typ in ['author','match']:
     for a in ['max','0.1']:
      l,b=[take(F[(F.type==typ)&(F.alpha==a)],j) for j in (left,right)];assert list(l.source)==list(b.source)==list(g.index)
      pair(scope,g,l.F1,b.F1,n,n,'F1',weight='source',alpha=a,type=typ,**tag)
    for metric,num,den in [('FP_rate','FP','T'),('outside_rate','outside','normal_points'),('FN_rate','FN','events')]:
     l,b=[take(R[R.alpha=='0.1'],j) for j in (left,right)];rate=num=='FP';pair(scope,g,l[num],b[num],l[den].values,b[den].values,metric,unit='segments/10k' if rate else 'pp',scale=10000 if rate else 100,neg=True,alpha='0.1',**tag)
    for width in ['short','one','two60','long']:
     l,b=[take(A[(A.alpha=='0.1')&(A.width==width)],j) for j in (left,right)]
     for u in ['C','P']:pair(scope,g,l[m+'_'+u],b[m+'_'+u],l.N.values,b.N.values,u+'N',width=width,alpha='0.1',**tag)
  # Common event set: fixed boundaries, change peak source only.
  z=sub(tab('peak_swap'));z=z[z.alpha=='0.1']
  for (m,width),v in z.groupby(['method','width']):
   l,b=[v[v.peak_source==q] for q in ['M2','N0']];assert list(l.source)==list(b.source)==list(g.index) and np.array_equal(l.C,b.C)
   pair(scope,g,l.P,b.P,l.N.values,b.N.values,'swap_PN',width=width,left_method='M2',right_method='N0',smooth='Bi',merged=0,alpha='0.1',rule='bounds_'+m)
  d=sub(tab('dense'))
  for (a,merged),v in d.groupby(['alpha','merged']):
   l,b=[v[v.method==q] for q in ['M2','N0']];assert list(l.source)==list(b.source)==list(g.index)
   for name in ['both_P','both_C','shared']:pair(scope,g,l[name],b[name],l.pairs.values,b.pairs.values,name,width='adjacent',left_method='M2',right_method='N0',smooth='Bi',merged=merged,alpha=a,rule='fixed' if a!='K' else 'matched_points')
 pd.DataFrame(pairs).to_csv(P/'extra_pairs.csv',index=False);pd.DataFrame(drops).to_csv(P/'extra_drops.csv',index=False)
if __name__=='__main__':compare();print('DONE',stamp())
