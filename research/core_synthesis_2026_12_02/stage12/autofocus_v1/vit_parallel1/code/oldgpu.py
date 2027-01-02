from core import *
from scipy.signal import detrend
import tarfile
b=P/'OLD';b.mkdir();(b/'x').mkdir();files={}
with tarfile.open(b/'x.tar','w') as t:
 for k in panel:
  x=np.load(Path(os.environ['U_WORK'])/'private/inputs'/(k+'.npy'));assert ah(x,'<f8')==meta.at[k,'input_sha'];p=b/'x'/(k+'.npy');np.save(p,x);files[k]=sha(p);t.add(p,arcname=p.name)
save(b/'input.json',files);save(O/'OLD_input.json',dict(files=len(files),input=sha(b/'input.json'),archive=sha(b/'x.tar'),time=stamp()))
