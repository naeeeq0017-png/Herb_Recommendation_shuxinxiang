"""Build evidence for every symptom-set / herb pair without any saved model scores."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.ndimage import uniform_filter1d

def build(d,fit,query):
    assert np.intersect1d(fit,query).size==0
    _, ix, rev=np.unique(d.case[query],return_index=True,return_inverse=True)
    x=d.x[fit]
    y=d.y[fit]
    q=d.x[query[ix]]
    l=q.sum(1,keepdims=True)
    X=csr_matrix(x)
    n=x.sum(0)[:,None]
    f=y.mean(0,keepdims=True)
    idf=1+np.log((len(x)+1)/(n.ravel()+1))
    j=csr_matrix(q*idf)@X.T
    i,h=j.nonzero()
    j.data/=((q@idf)[i]+(x@idf)[h]-j.data)
    exact=j.copy()
    exact.data=(j.data>.9999).astype('f')
    exact.eliminate_zeros()
    kernels=[j.power(1.5),j.power(5),exact]
    counts=[np.asarray(k.sum(1)) for k in kernels]
    lengths=y.sum(1,keepdims=True)
    w=11.5/(5+lengths)
    # Estimate the reliability of a positive item observation, separately for each item.
    local=uniform_filter1d(y,61,axis=0)
    cluster=1/(1+3*np.maximum(0,local-f-.10))
    _,groups,copies=np.unique(np.packbits(y.astype(bool),axis=1),axis=0,return_inverse=True,return_counts=True)
    uniq=copies[groups,None].astype('f')**(-.5)
    out={}
    def add(k,v):
        out[k]=np.broadcast_to(np.asarray(v,dtype='f'),(len(q),805))
    def log(k,v):
        add(k,np.log(np.maximum(v,0)+.0003))
    add('query_size',np.log(l))
    add('mean_support',np.log1p(q@n/l))
    add('log_support',q@np.log1p(n)/l)
    for k,c in enumerate(counts):
        add(f'density{k}',np.log1p(c))
    log('prior',f)
    for name,labels in [('raw',y),('clean',y*cluster*uniq**.5*w**.55)]:
        z=csr_matrix(labels)
        freq=labels.mean(0,keepdims=True)
        co=(X.T@z).toarray()
        a=(co+12*freq)/(n+12)
        mean=q@a/l
        geom=q@np.log(a+.0001)/l
        log(name+'_avg',mean)
        add(name+'_geom',geom)
        add(name+'_lift',geom-np.log(freq+.0001))
        add(name+'_scatter',np.log(mean+.0001)-geom)
        for k,(J,c) in enumerate(zip(kernels,counts)):
            votes=(J@z).toarray()
            log(name+'_near'+str(k),(votes+(.5 if k==2 else 3)*mean)/(c+(.5 if k==2 else 3)))
        # Joint ridge to account for redundant symptoms in strongly correlated groups.
        gram=(X.T@X).toarray()
        for reg in (8,80):
            ridge=freq+q@np.linalg.solve(gram+np.eye(len(n),dtype='f')*reg,co-n*freq)
            add(f'{name}_ridge{reg}',np.arcsinh(20*ridge))
        if name=='raw':
            rough=geom*.4+np.log(mean+.0001)*.2+np.log((votes+5*mean)/(c+5)+.0001)*.4
        else:
            # Predict a drug from the other drugs in a related symptom profile.
            hh=(z.T@z).toarray()
            np.fill_diagonal(hh,0)
            trans=hh/(hh.sum(1,keepdims=True)+.001)
            log('co_rx',mean@trans)
            add('relative',np.log((freq+.0003)/(f+.0003)))
            base=(co+10*freq)/(n+10)
            # Rank-reduced symptom-herb interaction matrix.
            den=(n+25)**.5
            scale=(freq+.003)**.4
            u,s,v=np.linalg.svd(co/den/scale,full_matrices=False)
            for r in (12,40):
                estimate=q@(u[:,:r]*s[:r]/den)@v[:r]*scale/l
                add(f'latent{r}',np.arcsinh(20*estimate))
            # Smooth along symptom co-occurrences estimated from fit only.
            np.fill_diagonal(gram,0)
            adj=gram/(n.T+15)**.5
            adj/=np.maximum(adj.sum(1,keepdims=True),1e-6)
            log('similar',q@adj@base/l)
    for name,m in [('cluster',cluster),('length',w),('unique',uniq),('single',(x.sum(1,keepdims=True)==1).astype('f'))]:
        sub=y*m
        add(name+'_global',np.log((sub.sum(0)+2)/(y.sum(0)+2)))
        a=(X.T@sub+12*f)/(n+12)
        log(name+'_cond',q@a/l)
    features=np.stack(list(out.values()),axis=-1)
    assert np.isfinite(features).all()
    return features,rough,rev,list(out)
