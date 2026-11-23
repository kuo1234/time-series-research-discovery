"""Fixed reference-only models. No label or scenario input is accepted."""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from data import derangement

class Detector:
    ARMS=('shallow_gaussian','deep_gaussian','marginal_mean','joint_gaussian',
          'joint_knn','ridge','mlp_predictor','nce','shuffled_nce','same_layer_nce')
    def __init__(self,arm,seed=0,epochs=100):
        if arm not in self.ARMS: raise ValueError(arm)
        self.arm,self.seed,self.epochs=arm,seed,epochs
        self.parameter_count=0
    @staticmethod
    def validate(x,minimum=1):
        x=np.asarray(x,dtype=np.float64)
        if x.ndim!=2 or x.shape[1]!=4 or len(x)<minimum or not np.isfinite(x).all():
            raise ValueError('expected finite [n,4] array with sufficient rows')
        return x
    def fit(self,reference):
        x=self.validate(reference,4)
        self.mean=x.mean(0); self.std=x.std(0); self.std[self.std==0]=1
        z=(x-self.mean)/self.std
        self.gaussians=[LedoitWolf().fit(z[:,sl]) for sl in (slice(0,2),slice(2,4),slice(0,4))]
        self.scales=np.array([g.mahalanobis(z[:,sl]).mean()+1e-8 for g,sl in zip(self.gaussians[:2],(slice(0,2),slice(2,4)))])
        if self.arm=='joint_knn': self.estimator=NearestNeighbors(n_neighbors=3).fit(z)
        elif self.arm=='ridge': self.estimator=Ridge(alpha=1).fit(z[:,:2],z[:,2:])
        elif self.arm in ('mlp_predictor','nce','shuffled_nce','same_layer_nce'): self._fit_neural(z)
        return self
    def _fit_neural(self,z):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        torch.use_deterministic_algorithms(True)
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,193]))
        predictor=self.arm=='mlp_predictor'
        same=self.arm=='same_layer_nce'
        width=2 if predictor or same else 4
        self.net=torch.nn.Sequential(torch.nn.Linear(width,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,2 if predictor else 1))
        self.parameter_count=sum(p.numel() for p in self.net.parameters())
        opt=torch.optim.Adam(self.net.parameters(),lr=.001)
        a=z[:,:1] if same else z[:,:2]
        b=z[:,1:2] if same else z[:,2:]
        for epoch in range(self.epochs):
            if predictor:
                inputs,targets=a,b
            else:
                pos_b=b[derangement(len(b),rng)] if self.arm=='shuffled_nce' else b
                positive=np.column_stack([a,pos_b])
                negative=np.column_stack([a,b[derangement(len(b),rng)]])
                inputs=np.concatenate([positive,negative])
                targets=np.concatenate([np.ones((len(z),1)),np.zeros((len(z),1))])
            order=rng.permutation(len(inputs))
            for start in range(0,len(order),256):
                ix=order[start:start+256]
                xx=torch.tensor(inputs[ix],dtype=torch.float32)
                yy=torch.tensor(targets[ix],dtype=torch.float32)
                pred=self.net(xx)
                loss=torch.nn.functional.mse_loss(pred,yy) if predictor else torch.nn.functional.binary_cross_entropy_with_logits(pred,yy)
                if not torch.isfinite(loss): raise FloatingPointError('nonfinite training loss')
                opt.zero_grad(); loss.backward(); opt.step()
        self.net.eval()
    def score(self,query):
        z=(self.validate(query)-self.mean)/self.std
        if self.arm in ('shallow_gaussian','deep_gaussian','marginal_mean'):
            scores=np.column_stack([g.mahalanobis(z[:,sl]) for g,sl in zip(self.gaussians[:2],(slice(0,2),slice(2,4)))])
            out=(scores/self.scales).mean(1) if self.arm=='marginal_mean' else scores[:,0 if self.arm=='shallow_gaussian' else 1]
        elif self.arm=='joint_gaussian': out=self.gaussians[2].mahalanobis(z)
        elif self.arm=='joint_knn': out=self.estimator.kneighbors(z)[0][:,-1]
        elif self.arm=='ridge': out=((self.estimator.predict(z[:,:2])-z[:,2:])**2).mean(1)
        else:
            import torch
            inp=z[:,:2] if self.arm in ('same_layer_nce','mlp_predictor') else z
            with torch.no_grad(): pred=self.net(torch.tensor(inp,dtype=torch.float32)).numpy()
            out=((pred-z[:,2:])**2).mean(1) if self.arm=='mlp_predictor' else -pred[:,0]
        if not np.isfinite(out).all(): raise FloatingPointError('nonfinite score')
        return out
