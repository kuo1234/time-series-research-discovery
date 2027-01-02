import torch

def read(q,k,v,mode):
    if mode=='V':return v
    scale=q.shape[-1]**-.5
    def apply(a,b):
        return torch.softmax((a@b.transpose(-1,-2))*scale,dim=-1)@v
    if mode=='QK':return apply(q,k)
    if mode=='QQKK':return (apply(q,q)+apply(k,k))*.5
    if mode=='VV':return apply(v,v)
    raise ValueError(mode)

def replay(block,x):
    import torch.nn.functional as F
    a=block.attn;B,T,D=x.shape;H=a.num_heads
    assert a.bias_k is None and a.bias_v is None and not a.add_zero_attn and not block.training
    q,k,v=F.linear(block.ln_1(x),a.in_proj_weight,a.in_proj_bias).reshape(B,T,3,H,D//H).permute(2,0,3,1,4).unbind(0)
    out={}
    for mode in ['QK','V','QQKK','VV']:
        z=read(q,k,v,mode).transpose(1,2).reshape(B,T,D)
        y=x+block.ls_1(a.out_proj(z));y=y+block.ls_2(block.mlp(block.ln_2(y)))
        out[mode]=y
    return out
