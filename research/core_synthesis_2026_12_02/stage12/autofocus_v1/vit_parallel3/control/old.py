from common import *
import collections,csv
vp=P('../vit_parallel2');assert load(O/'B0.json')['status']=='PASS';loss=[]
for stage in ['CHECK2','SHIFT2']:
 r=vp/'private'/stage;seal=load(vp/'out'/(stage+'_pred.json'));opened=load(vp/'out'/(stage+'_opened.json'));assert opened['seal']==sha(vp/'out'/(stage+'_pred.json')) and seal['time']<opened['opened'];assert sha(r/'truth.json')==load(vp/'out'/(stage+'_input.json'))['truth'];truth=load(r/'truth.json')
 for key,h in seal['files'].items():
  f=r/'labels'/(key+'.npz');assert sha(f)==opened['truth'][key];e=intervals(readz(f)['y']);p=r/'pred'/key;assert sha(p/'seal.json')==h;f=p/'views.pkl.gz';assert sha(f)==load(p/'seal.json')['files'][f.name];v=pickle.loads(gzip.decompress(f.read_bytes()));slots=v['detail']['Bi','0.1','K']['DONLY_LOCK2'];visible={(j['parent_id'],j['slot_id']):j for j in v['handoff']['slots']}
  for i,(a,b) in enumerate(e):
   if b-a<=60:continue
   before=[(u,s) for u,rr in slots for s in rr if a<=s[1]<b]
   if not before or any(a<=s[2]<b for _,rr in slots for s in rr):continue
   for u,s in before:
    j,t,x,_,_,_,_,_,_,lo,hi,_,l,h=s;side='left' if x<a else 'right';other=[q for q,(c,d) in enumerate(e) if d<=x] if x<a else [q for q,(c,d) in enumerate(e) if c>x];z=visible[u,j];w=z['offer'];bins=lambda v:int(np.searchsorted([2,5,13,61],v,side='right'))
    loss.append([stage,truth[key]['variant'],len(before),side,'inner' if other else 'outer',bins(t-a),bins(b-1-t),abs(x-t),int(l<=t<h),int(bool(w and w[0]<=t<w[1]))])
assert len(loss)==7
with open(O/'old_loss_bins.csv','x') as f:
 w=csv.writer(f);w.writerow('split variant old_hits side edge left_bin right_bin displacement in_window visible_original'.split());w.writerows(loss)
print('OLD',loss)
