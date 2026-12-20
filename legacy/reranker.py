"""Learn a symptom-herb scorer on contiguous out-of-fold examples."""
import lightgbm as lgb
from scipy.sparse import csr_matrix
from scipy.ndimage import uniform_filter1d
from dataset import ROOT, np

K=40

def design(d,fit,val):
    # Unique queries reduce memory. Training inputs are computed solely on fit.
    ts=[d.raw[i] for i in val]
    idx={t:i for i,t in enumerate(dict.fromkeys(ts))}
    rev=np.array([idx[t] for t in ts])
    uid=val[np.unique(rev,return_index=True)[1]]
    Q=d.X[uid]
    X,Y=d.X[fit],d.Y[fit]
    F=csr_matrix(X)
    Z=csr_matrix(Y)
    n=X.sum(0)[:,None]
    qn=Q.sum(1,keepdims=True)
    freq=Y.mean(0,keepdims=True)
    idf=1+np.log((len(X)+1)/(1+n.ravel()))
    sim=csr_matrix(Q*idf)@F.T
    i,j=sim.nonzero()
    sim.data/=(Q@idf)[i]+(X@idf)[j]-sim.data
    kernel=sim.power(4)
    kernel2=sim.power(1.5)
    exact=sim.copy()
    exact.data=(sim.data>.9999).astype("f")
    exact.eliminate_zeros()
    ne=np.asarray(exact.sum(1))
    nk=np.asarray(kernel.sum(1))
    co=(F.T@Z).toarray()
    a=(co+6*freq)/(n+6)
    mean=Q@a/qn
    lift=np.log((a+1e-8)/(freq+1e-8))
    geom=Q@lift/(qn**.35)+np.log(freq+1e-8)
    kn=(kernel@Z).toarray()
    sm=(kn+4*mean)/(nk+4)
    rough=.50*np.log(sm+1e-7)+.35*geom+.15*np.log(mean+1e-7)
    cand=np.argsort(-rough,axis=1,kind="stable")[:,:K]
    out={}
    def add(key,mat):
        out[key]=np.take_along_axis(np.broadcast_to(mat,rough.shape),cand,axis=1).astype("f")
    add("size",qn)
    add("support",ne)
    add("density",nk)
    add("prevalence",freq)
    add("mean",mean)
    add("geom",geom)
    add("knn",(kn+.2*mean)/(nk+.2))
    add("smooth",sm)
    add("knn2",(kernel2@Z).toarray()/(np.asarray(kernel2.sum(1))+1e-5))
    add("exact",(exact@Z).toarray()/(ne+.001))
    add("heuristic",rough)
    add("support_sym",Q@n/qn)
    add("harmonic",qn/(Q@(1/(n+1))))
    for alpha in [1,30,150]:
        conditional=(co+alpha*freq)/(n+alpha)
        add(f"avg{alpha}",Q@conditional/qn)
        add(f"log{alpha}",Q@np.log(conditional+1e-8)/qn)
    # Kernel ridge on multi-hot features, including correlations between symptoms.
    gram=(F.T@F).toarray()
    for reg in [5,100]:
        add(f"ridge{reg}",freq+Q@np.linalg.solve(gram+reg*np.eye(len(n)),co-n*freq))
    # Estimate how strongly a label is concentrated in neighboring training rows.
    loc=uniform_filter1d(Y,41,axis=0)
    bias=np.maximum(loc-freq-.1,0)
    du=np.unique(np.packbits(Y.astype(bool),axis=1),axis=0,return_inverse=True,return_counts=True)
    wlen=11.5/(5+Y.sum(1,keepdims=True))
    for key,weight in [('length',wlen),('cluster',1/(1+4*bias)),('repeat',du[2][du[1]][:,None]**-.7)]:
        wy=csr_matrix((Y*weight).astype('f'))
        pr=np.asarray(wy.mean(0))
        add(key+"_prior",pr)
        add(key+"_ratio",pr/(freq+1e-7))
        cond=((F.T@wy).toarray()+10*pr)/(n+10)
        avg=Q@cond/qn
        add(key+"_avg",avg)
        add(key+"_knn",((kernel@wy).toarray()+5*avg)/(nk+5))
    # Text similarity and Qwen evidence. Mark uncached rows as missing.
    add("bge",Q@d.cross/qn)
    valid=d.case[uid]>=0
    lp=np.full_like(rough,np.nan)
    lp[valid]=d.logp[d.case[uid[valid]]]
    add("t1",lp)
    add("rel",lp-d.logp.mean(0))
    add("std",(lp-lp.mean(1,keepdims=True))/(lp.std(1,keepdims=True)+1e-5))
    add("t0",np.where(valid[:,None],d.t0[d.case[uid].clip(min=0)],np.nan))
    return cand,rev,np.stack(list(out.values()),axis=2),list(out)

def prepare(d):
    def vectors(name):
        return np.load(ROOT/f"data/features/{name}_bge.npz")["vectors"]
    d.cross=vectors("symptom")@vectors("herb").T
    d.t0=np.load(ROOT/"qwen/llm_logp_t0.npy")

def train(d,ids,nfold=7):
    xx,yy,ww=[],[],[]
    for val in np.array_split(ids,nfold):
        fit=np.setdiff1d(ids,val)
        cand,rev,feat,names=design(d,fit,val)
        # Weighted conditional hit rate is proportional to expected F1 contribution.
        w=11.5/(5+d.Y[val].sum(1))
        y=np.take_along_axis(d.Y[val],cand[rev],axis=1)*w[:,None]
        sums=np.bincount(rev,weights=w)
        target=np.zeros(cand.shape)
        np.add.at(target,rev,y)
        xx.append(feat.reshape(-1,len(names)))
        yy.append((target/sums[:,None]).ravel())
        ww.append(np.repeat(sums,K))
    X=np.vstack(xx)
    trainset=lgb.Dataset(X,label=np.concatenate(yy),weight=np.concatenate(ww),feature_name=names)
    models=[]
    for seed in [11,29,43]:
        params=dict(objective="cross_entropy",num_leaves=10,min_data_in_leaf=160,
                    learning_rate=.06,feature_fraction=.65,lambda_l2=5,
                    seed=seed,num_threads=5,deterministic=True,force_col_wise=True,verbosity=-1)
        models.append(lgb.train(params,trainset,num_boost_round=105))
    return models

def score(d,models,fit,val):
    cand,rev,x,names=design(d,fit,val)
    assert models[0].feature_name()==names
    p=np.mean([m.predict(x.reshape(-1,len(names)),num_threads=5).reshape(cand.shape) for m in models],axis=0)
    z=np.zeros((len(cand),805))
    np.put_along_axis(z,cand,p,axis=1)
    return z[rev]


WEIGHT=.002

def rerank(v, p):
    # Both ranks use ascending item ID to break ties, including after the correction.
    shortlist=np.argsort(-v,axis=1,kind='stable')[:,:60]
    b=np.take_along_axis(v,shortlist,axis=1)
    pp=np.take_along_axis(p,shortlist,axis=1)
    adj=b+WEIGHT*pp/(pp[:,:10].std(1,keepdims=True)+.01)
    ix=np.lexsort((shortlist,-adj),axis=1)[:,:5]
    return np.take_along_axis(shortlist,ix,axis=1)
