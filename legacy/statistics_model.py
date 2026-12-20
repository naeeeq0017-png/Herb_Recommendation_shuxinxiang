from dataset import ROOT,np
import v6_common as C
from v6_mlp import build_features,train_and_predict

def baseline(d, fit, val):
    fts = dict(enumerate(d.raw))
    lbs = {u:np.flatnonzero(d.Y[u]).tolist() for u in fit}
    knn,assoc = C.v5_components(fts,lbs,fit,val)
    stat = C.v5_base(knn,assoc,d.X[val].sum(1))
    X = build_features(d,np.arange(len(d.raw)),np.load(ROOT/"data/features/symptom_bge.npz")["vectors"])
    mlp = np.mean([train_and_predict(X[fit],d.Y[fit],X[val],seed=i)[0].astype(float)
                   for i in range(2026,2031)],axis=0).astype("f")
    return .8*C.rank01(stat)+.2*C.rank01(mlp)
