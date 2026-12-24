from common import *
from TSB_AD.utils.slidingWindows import find_length_rank

def verify(stage):
 p=O/(stage+'_pred.json');seal=wait(p);root=B/stage
 for k,h in seal['files'].items():
  q=root/'pred'/k;assert sha(q/'seal.json')==h and all(sha(q/n)==v for n,v in load(q/'seal.json')['files'].items())
 t=stamp();assert t>=seal['time'];scores={};base=root/'labels';base.mkdir()
 if stage in ['OLD','REAL']:
  for i in [0,1]:
   prev=old/f'private/shard{i}';assert sha(prev/'score_input.json')==['fdf99a942792e09fa17e8d487da24da496878d2db15e87e2be0ec8a86419f123','316c5b687fe0f9187020cc220bfe4dfebf47a0c767d3c636fdf5b829e2711f02'][i]
   for k,h in load(prev/'score_input.json')['truth'].items():
    if k not in seal['files']:continue
    q=prev/'truth'/(k+'.npz');assert sha(q)==h;os.link(q,base/q.name);scores[k]=h
 else:
  s=load(O/(stage+'_input.json'));assert sha(root/'truth.json')==s['truth'] and sha(root/'input.json')==s['input'];data=load(root/'input.json')
  for k,r in load(root/'truth.json').items():
   p1=root/'x'/(k+'.npy');p2=root/'truth'/(k+'.npz');assert sha(p1)==data[k] and sha(p2)==r['sha'];x=np.load(p1);w=int(find_length_rank(x.reshape(-1,1),rank=1));y=readz(p2)['y'];assert len(y)==len(x) and w>0;dest=base/p2.name;np.savez(dest,y=y,w=w);scores[k]=sha(dest)
 assert scores.keys()==seal['files'].keys();dump(O/(stage+'_opened.json'),dict(truth=scores,seal=sha(p),opened=t,code=sha(__file__)));print('OPENED',stage,len(scores))
if __name__=='__main__':
 for stage in sys.argv[1:]:verify(stage)
