from events import *
from scipy.special import ndtri

def tests():
 d=np.array([1.,1.,0.,0.,1.,1.]);assert matched(d,d,0)==[] and matched(d,d,6)==[(0,6,0)] and matched(d,d,3)==[(0,2,0),(4,5,4)]
 assert nf.runs(d)==[(0,2),(4,6)] and nf.runs([0,1])==[(1,2)]
 assert combine([(0,1,0),(240,241,240),(481,482,481)],np.ones(482))==[(0,241,0),(481,482,481)]
 assert nf.alarms_from(np.ones(9),np.ones(9),[.1])[.1][1]==[]
 for a in [.1,.01,.001]:assert nf.q(d,a)==d.mean()+ndtri(1-a)*d.std(ddof=0)
 for y,seg,counts in [([1,0,1],[(0,3,0)],(2,1)),([1,1,1],[(0,1,0),(2,3,2)],(2,1)),([0,0,1],[],(0,0)),([0,0,0],[(2,3,2)],(0,0))]:
  y=np.asarray(y);v,w=bounds_info(y,nf.runs(y),seg);assert (v['TP'],v['tp11'])==counts
 assert bounds_info(np.array([1,0]),[(0,1)],[(0,1,0)])[0]['TP']!=bounds_info(np.array([0,1]),[(1,2)],[(0,1,0)])[0]['TP']
 y=np.array([1,0,0,1,1]);t=nf.runs(y);sg=[(1,3,2),(4,5,4)];v,_=shift('u0001',5,t,sg);ix=np.random.default_rng([20261222,1]).integers(1,5,200)
 for label,mask in [('C',[0,1,1,0,1]),('P',[0,0,1,0,1])]:assert np.allclose(v[label],np.mean([[np.roll(mask,i)[a:b].any() for a,b in t] for i in ix],axis=0))
 keys=[k for f,k,T in inputs()]
 for wrong in [keys[:-1],keys[:-1]+keys[:1]]:assert not(len(wrong)==len(set(wrong))==350)
 print('PASS tests',stamp())
if __name__=='__main__':tests()
