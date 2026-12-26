from base import *
roster='0729156ba44dd0825acf392bec43194399687e176ddb76e5332017c5e2f1d77c'
mp=get('private.json',roster);assert len(mp)==20
v=P('../outside01');d=P('../bdt01/data');out=P('in');out.mkdir();files={}
s=get(v/'seal.json','5574c8d2b05190158a5de276bce4ab5ffe2bfb7ff11707b1765a199537d7b551');inputs=get(v/'inputs.json',s['input'])['files'];bp=get(d/'inputs.json','0232147019414aaf0cf4d2c72304598e13ff50e78cb063ce911afd0ec26498e3')
for key,(k,_,u,_) in mp.items():
    x=array(v/'blind'/(k+'.npz'),inputs[k]);b=array(d/'blind'/(u+'.npz'),bp[u]);a=get(v/'pred'/(k+'.json'),s['files'][k]);slots=b['slots'];p0=slots[slots[:,1]==0,3].tolist();assert p0==a['p0'];boxes=np.array(a['boxes'],int).reshape(-1,2)
    assert len(p0)==len(boxes) and len(x['d'])==b['s60'][-1]+60 and all(boxes[i,0]<=p<boxes[i,1] for i,j,h,p,*tail in slots)
    f=out/(key+'.npz');np.savez(f,d=x['d'],fine=x['f'],local=x['l4'],dual=b['dual'],starts=b['s60'],p0=p0,boxes=boxes,pts=slots[:,3]);files[key]=file(f);f.chmod(0o400)
out.chmod(0o500);print('READY',put('inputs.json',dict(files=files,roster=roster)))
