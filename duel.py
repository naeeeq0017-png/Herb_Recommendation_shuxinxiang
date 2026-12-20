"""Learn expected gain for an exchange of two herbs on old cross-fitted rankings."""
from dataset import Data,ROOT,np,f1
from scipy.sparse import csr_matrix
from scipy.ndimage import uniform_filter1d

def pairs(p13,p11):
    rows=[]; left=[]; right=[]; rl=[]; rr=[]
    for k,(a,b) in enumerate(zip(p13,p11)):
        only_a=[j for j,h in enumerate(a) if h not in b]
        only_b=[j for j,h in enumerate(b) if h not in a]
        assert len(only_a)==len(only_b)
        for i,j in zip(only_a,only_b):
            rows.append(k)
            left.append(a[i]);right.append(b[j]);rl.append(i);rr.append(j)
    return tuple(np.asarray(a,int) for a in [rows,left,right,rl,rr])

def design(d,fit,v,p13,p11):
    assert not np.intersect1d(fit,v).size
    _,ix,rev=np.unique(d.case[v],return_index=True,return_inverse=True)
    q=d.x[v[ix]]
    raw=d.x[fit]
    y=d.y[fit]
    x=csr_matrix(raw)
    lengths=y.sum(1,keepdims=True)
    f=y.mean(0,keepdims=True)
    w=11.5/(5+lengths)
    sup=raw.sum(0)[:,None]
    l=q.sum(1,keepdims=True)
    z=csr_matrix((np.ones(len(fit),'f'),(d.case[fit],np.arange(len(fit)))),shape=(int(d.case.max())+1,len(fit)))[d.case[v[ix]]]
    n=np.asarray(z.sum(1))
    i,a,b,ra,rb=pairs(p13,p11)
    u=rev[i]
    cols=[]
    def add(mat):
        cols.append(np.broadcast_to(mat,(len(q),805))[u,a]-np.broadcast_to(mat,(len(q),805))[u,b])
    add(np.log(f+.0002))
    add(np.log((w.T@y+5)/(y.sum(0)+5)))
    _,groups,r=np.unique(np.packbits(y.astype(bool),axis=1),axis=0,return_inverse=True,return_counts=True)
    uniq=r[groups,None].astype('f')**-.5
    add(np.log((uniq.T@y+5)/(y.sum(0)+5)))
    cluster=1/(1+4*np.maximum(0,uniform_filter1d(y,61,axis=0)-f-.1))
    add(np.log(((y*cluster).sum(0)+2)/(y.sum(0)+2)))
    for labels in [y,y*w,y*cluster*w*uniq**.5]:
        co=x.T@labels
        prior=labels.mean(0,keepdims=True)
        cond=(co+12*prior)/(sup+12)
        avg=q@cond/l
        log_avg=np.log(avg+.0002)
        geom=q@np.log(cond+.0002)/l
        votes=z@labels
        add(log_avg);add(geom)
        add(np.log((votes+3*avg)/(n+3)+.0002))
        add(np.arcsinh(15*(votes-n*avg)/(n+5)))
    count=n[u,0]
    size=l[u,0]
    base=np.column_stack([np.ones(len(i)),ra,rb])
    effects=np.column_stack(cols)
    # Smooth varying coefficients for evidence quality, case size and ranks.
    return dict(v=v,fit=fit,p13=p13,p11=p11,i=i,a=a,b=b,ra=ra,rb=rb,
                count=count,size=size,base=base,effects=effects)

def train(d,blocks):
    def extract(a):
        i=a['i'];v=a['v'][i]
        y=d.y[v]
        diff=(y[np.arange(len(i)),a['a']]-y[np.arange(len(i)),a['b']])*11.5/(5+y.sum(1))
        return diff
    X=np.vstack([np.hstack([a['base'],a['effects']]) for a in blocks])
    mean=X.mean(0)
    mean[0]=0
    scale=X.std(0).clip(.05)
    scale[0]=1
    def transform(a):
        raw=np.hstack([a['base'],a['effects']])
        normal=((raw-mean)/scale).clip(-4,4)
        n=a['count']
        multi=a['size']>1
        quality=np.column_stack([np.ones(len(n)),multi,n==0,1/(n+1)**.5,n/(n+40),np.log(a['size'])])
        return (quality[:,:,None]*normal[:,None,:]).reshape(len(n),-1)
    X=np.vstack([transform(a) for a in blocks])
    y=np.concatenate([extract(a) for a in blocks])
    # Ridge penalty stabilizes relative effects on sparse disagreements.
    coef=np.linalg.solve(X.T@X+np.eye(X.shape[1])*250,X.T@y)
    return lambda block:transform(block)@coef

def choose(a,gain,threshold):
    seen=a['count']>0
    # If training evidence for a switch is weak retain the old expert.
    exchange=np.where(seen,gain < -threshold,gain > threshold)
    use13=seen^exchange
    result=a['p13'].copy()
    rows=a['i'][~use13]
    result[rows,a['ra'][~use13]]=a['b'][~use13]
    assert (np.diff(np.sort(result),axis=1)>0).all()
    return result

def old(d,a):
    mask=np.isin(d.case[a['v']],d.case[a['fit']])
    return np.where(mask[:,None],a['p13'],a['p11'])

def calibrate(d,blocks):
    # Inner folds provide a development diagnostic only. The rolling folds
    # never enter the regression or threshold selection.
    grid=[0.,.015,.03,.05,.08]
    pooled=[]
    for k,block in enumerate(blocks):
        est=train(d,blocks[:k]+blocks[k+1:])
        gain=est(block)
        y=d.y[block['v']]
        ref=f1(y,old(d,block))
        pooled.append(np.array([f1(y,choose(block,gain,t))-ref for t in grid]))
    curves=np.hstack(pooled).mean(1)
    print('threshold grid',grid,curves,flush=True)
    return grid[np.argmax(curves)]

