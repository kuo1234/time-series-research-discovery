from common import *
from TSB_AD.utils.slidingWindows import find_length_rank

def verify(stage):
 p=O/(stage+'_pred.json');seal=wait(p);root=B/stage
 for k,h in seal['files'].items():
  q=root/'pred'/k;assert sha(q/'seal.json')==h and all(sha(q/n)==v for n,v in load(q/'seal.json')['files'].items())
 t=stamp();assert t>=seal['time'];scores={};base=root/'labels';base.mkdir()
 if stage=='REAL':
  import shutil
  s=load(O/'REAL_input.json');assert sha(root/'mapping.json')==s['mapping'];mapping=load(root/'mapping.json');prev=P('../vit_parallel2');p0=prev/'out/REAL_opened.json';assert sha(p0)=='15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887';truth=load(p0)['truth']
  for k,v in mapping.items():
   q=prev/'private/REAL/labels'/(v+'.npz');dst=base/(k+'.npz');shutil.copyfile(q,dst);assert sha(dst)==truth[v];scores[k]=truth[v]
 else:
  import secrets
  t0=load(root/'truth.json');blocks=sorted({(v['family'],v['base']) for v in t0.values()});secrets.SystemRandom().shuffle(blocks);dump(root/'block_order.json',blocks)
  s=load(O/(stage+'_input.json'));assert sha(root/'truth.json')==s['truth'] and sha(root/'input.json')==s['input'];data=load(root/'input.json')
  for k,r in load(root/'truth.json').items():
   p1=root/'x'/(k+'.npy');p2=root/'truth'/(k+'.npz');assert sha(p1)==data[k] and sha(p2)==r['sha'];x=readz(p2)['original'] if stage=='STRESS3' else np.load(p1);w=int(find_length_rank(x.reshape(-1,1),rank=1));y=readz(p2)['y'];assert len(y)==len(x) and w>0;dest=base/p2.name;np.savez(dest,y=y,w=w);scores[k]=sha(dest)
 assert scores.keys()==seal['files'].keys();dump(O/(stage+'_opened.json'),dict(truth=scores,seal=sha(p),opened=t,code=sha(__file__)));print('OPENED',stage,len(scores))
if __name__=='__main__':
 for stage in sys.argv[1:]:verify(stage)
