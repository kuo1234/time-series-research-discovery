from common import *
from syn import generate
import subprocess as sp

def rule():return dict(setting='CAL2 X0 only; empirical order statistic 62/64; invalid disables Q',generator=sha('code/syn.py'),mother=sha('code/mother.py'),gpu=sha('code/gpu3.py'),readout=sha('code/maps3.py'),cal=sha(__file__),normal=['T0','D2','X0'])
if __name__=='__main__':
 stage='CAL2';base=B/stage;wait(O/'DEV2_maps.json');wait(O/'OLD_maps.json');dump(O/'cal_lock.json',dict(**rule(),time=stamp()));generate(stage);r=wait(O/'CAL2_maps.json');assert all(load(O/'cal_lock.json')[k]==v for k,v in rule().items());assert sha(base/'truth.json')==load(O/'CAL2_input.json')['truth'];labels=load(base/'truth.json');vals=[]
 for k,rec in r['files'].items():
  if labels[k]['variant']!='X0':continue
  assert labels[k]['events']==0;path=base/'maps'/(k+'.npz');assert sha(path)==rec['sha'];z=readz(path);vals.append((rec['T'],rec['views'],float(max(z['z4'])),float(max(z['d'])),float(max(rank(z['w60']))),k))
 assert len(vals)==64 and np.isfinite(np.array([v[:5] for v in vals])).all();d={name:float(sorted(v[i] for v in vals)[61]) for i,name in [(2,'Q'),(3,'D'),(4,'Q60')]};d.update(length=[min(v[0] for v in vals),max(v[0] for v in vals)],views=[min(v[1] for v in vals),max(v[1] for v in vals)],n=64,status='VALID',time=stamp(),lock=sha(O/'cal_lock.json'),cache=sha(O/'CAL2_maps.json'));dump(B/'cal_samples.json',vals);dump(O/'calibration.json',d);print('CALIBRATED',d)
