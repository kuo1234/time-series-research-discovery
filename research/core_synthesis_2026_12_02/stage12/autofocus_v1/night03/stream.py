import torch,numpy as np
from torch.nn.functional import normalize
import surgery,context

class Features:
    def __init__(self,net,paper):
        self.net=net;self.paper=paper;self.hidden={};self.diff=0.;self.cos=0.;self.views=0;self.masked=0
        blocks=net.visual.transformer.resblocks;assert len(blocks)==12
        self.final=blocks[-1]
        for i in (4,8,11):
            blocks[i-1].register_forward_hook(lambda m,x,y,i=i:self.hidden.__setitem__(i,y.detach().clone()))
    @torch.inference_mode()
    def encode(self,batch):
        x=torch.as_tensor(np.stack(batch),dtype=torch.float32,device='cuda');B=len(batch)
        last=self.net.encode_image(x[:,None].expand(-1,3,-1,-1))[1]
        feats={k:(v.transpose(0,1) if v.shape[0]==226 else v) for k,v in self.hidden.items()};self.hidden.clear()
        assert all(z.shape==(B,226,896) and z.dtype==torch.float32 for z in feats.values())
        tokens={'L12':last,'L4':feats[4][:,1:],'L8':feats[8][:,1:],'L11':feats[11][:,1:]}
        for mode,y in surgery.replay(self.final,feats[11]).items():tokens[mode]=self.net.visual._pool(y)[1]
        assert all(y.shape==(B,225,896) for y in tokens.values())
        error=abs(tokens['QK']-last).amax().item();self.diff=max(self.diff,error)
        z={k:normalize(y,dim=-1) for k,y in tokens.items()};cos=.5*(z['QK']-z['L12']).square().sum(-1).max().item();self.cos=max(self.cos,cos)
        assert error<.005 and cos<1e-6,(error,cos)
        return z
    @torch.inference_mode()
    def response(self,images,ask):
        # Chunk by queries so no full dataset activation storage. Charge every duplicated original.
        result=[]
        for offset in range(0,len(ask),10):
            pairs=ask[offset:offset+10];unique=sorted({i for i,j in pairs});batch=[images[i] for i in unique];n=len(batch);self.views+=n;self.masked+=len(pairs);cols=[];pixels=[];edge=[]
            for i,j in pairs:
                a=images[i];b=a.copy();center=min(239,int(j*240/59));lo=max(0,center-2);hi=min(240,center+2);b[:,lo:hi]=self.paper[:,lo:hi];batch.append(b);cols.append(center//16);pixels.append(float(np.abs(a-b).sum()))
                z=np.arange(240);pitch=240/59;c=np.arange(60)[:,None]*pitch
                weights=np.maximum(0,np.minimum(z+1,c+pitch)-np.maximum(z,c-pitch));weights/=weights.sum(1,keepdims=True)
                ink=weights@(240.-a.sum(0,dtype=np.float64));near=abs(np.arange(60)-j);edge.append(max(0.,ink[j]-np.median(ink[(near>=3)&(near<=8)])))
            feat=self.encode(batch);ids=[unique.index(i) for i,j in pairs];r=torch.arange(len(pairs),device='cuda');col=torch.tensor(cols,device='cuda');scores={}
            for name,tokens in feat.items():
                orig=tokens[ids];masked=tokens[n:];delta=(.5*(orig-masked).square().sum(-1)).view(-1,15,15)
                scores[name]=delta[r,:,col].topk(3,1).values.mean(1)
                if name=='L12':scores['OFF']=delta[r,:,(col+7)%15].topk(3,1).values.mean(1)
                if name in ('L4','L8','L12'):
                    both=context.scores(torch.cat([orig,masked]),torch.cat([col,col]))
                    for arm,v in both.items():
                        left,right=v.chunk(2);scores[arm+name[1:]]=left-right
            a=torch.stack(list(scores.values()),1).cpu().numpy();assert np.isfinite(a).all()
            for row,pix,geom in zip(a.tolist(),pixels,edge,strict=True):result.append(dict(zip(scores,row),PIX=pix,EDGE=geom))
        return result
