from common import *
import shutil
stage=sys.argv[1];root=B/'batch'/stage;root.mkdir(parents=True);(root/'labels').mkdir();(root/'pred').mkdir();keys={};truth={}
for i,p in enumerate(sorted((B/'DEV3/smoke').iterdir())[:3]):
 k=p.name;shutil.copytree(p,root/'pred'/k);t=load(p/'seal.json')['T'];y=np.zeros(t,int)
 if i:y[3:4]=1;y[50:121]=1;y[122:124]=1
 f=root/'labels'/(k+'.npz');np.savez(f,y=y,w=24);truth[k]=sha(f);keys[k]=sha(p/'seal.json')
f=root/'manifest.json';dump(f,dict(stage=stage,files=keys,truth=truth,code={},opened=stamp(),sealed='0'));print(sha(f))
