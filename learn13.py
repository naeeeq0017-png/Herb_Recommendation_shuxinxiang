"""Out-of-fold empirical Bayes scorer. No drug IDs or absolute row numbers as features."""
import numpy as np
import torch
from torch import nn
from evidence import build

def training(d,ids,parts=6,grouped=False):
    chunks=[]
    if grouped:
        _,groups=np.unique(np.packbits(d.y[ids].astype(bool),axis=1),axis=0,return_inverse=True)
        folds=np.random.default_rng(1301).permutation(groups.max()+1)[groups]%parts
        blocks=[ids[folds==i] for i in range(parts)]
    else:
        blocks=np.array_split(ids,parts)
    for q in blocks:
        fit=np.setdiff1d(ids,q)
        x,rough,rev,names=build(d,fit,q)
        w=11.5/(5+d.y[q].sum(1))
        mass=np.bincount(rev,weights=w)
        a=np.zeros_like(rough)
        np.add.at(a,rev,d.y[q]*w[:,None])
        # Compression is exact for Bernoulli cross-entropy within each query.
        y=a/mass[:,None]
        order=np.argsort(-rough,axis=1,kind='stable')
        # Keep competitive items plus a deterministic sample of the remaining tail.
        keep=np.hstack((order[:,:64],order[:,64::28]))
        i=np.arange(len(x))[:,None]
        chunks.append((x[i,keep],y[i,keep],mass))
    return tuple(np.concatenate(v).astype('f') for v in zip(*chunks)),names

def train(ds,names,epochs=20,seeds=(17,101,333)):
    torch.set_num_threads(4)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    def tensor(v):return torch.as_tensor(v,dtype=torch.float32,device=dev)
    x,y,w=map(tensor,ds)
    avg=x.mean((0,1))
    sd=x.std((0,1)).clamp(min=.05)
    offset=x[:,:,names.index('clean_avg')]
    x=((x-avg)/sd).clamp(-5,5)
    models=[]
    for seed in seeds:
        torch.manual_seed(seed)
        model=nn.Sequential(nn.Linear(len(names),48),nn.SiLU(),nn.Dropout(.10),
                            nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1)).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.03)
        for epoch in range(1,epochs+1):
            model.train()
            for ix in torch.randperm(len(y),device=dev).split(128):
                pred=offset[ix]+model(x[ix]).squeeze(-1)
                loss=nn.functional.binary_cross_entropy_with_logits(pred,y[ix],reduction='none')
                loss=(loss*w[ix,None]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if epoch in [4,10,epochs]:
                import copy
                models.append((seed,epoch,copy.deepcopy(model).eval()))
    return models,avg,sd,names

def predict(d,fit,val,trained):
    models,avg,sd,names=trained
    a,_,rev,cols=build(d,fit,val)
    assert cols==names
    with torch.no_grad():
        out={}
        for seed,epoch,model in models:
            pieces=[]
            for batch in np.array_split(a,max(1,len(a)//160)):
                t=torch.as_tensor(batch,device=avg.device)
                v=model(((t-avg)/sd).clamp(-5,5)).squeeze(-1)
                pieces.append(v.cpu().numpy()+batch[:,:,names.index('clean_avg')])
            out.setdefault(epoch,[]).append(np.vstack(pieces))
    return {k:np.mean(v,axis=0)[rev] for k,v in out.items()}
