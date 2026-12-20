"""Course data only. Input IDs are checked before use."""
from pathlib import Path
import csv
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/'data'/f'{name}.csv').open(encoding='utf-8-sig',newline='') as f:
        return list(csv.reader(f, strict=True))[1:]

class Data:
    def __init__(self):
        rows=read('user_features')
        self.items=[h for i,h in read('items')]
        self.sym=[s for i,s in read('symptoms')]
        assert [int(i) for i,h in read('items')]==list(range(805))
        assert [int(i) for i,h in read('symptoms')]==list(range(390))
        self.raw=[tuple(sorted(json.loads(s))) for i,s in rows]
        assert [int(i) for i,s in rows]==list(range(33765))
        test=read('test')
        self.test=np.array([int(i) for i,s in test])
        self.n=27012
        assert np.array_equal(self.test,np.arange(self.n,len(rows)))
        assert all(tuple(sorted(json.loads(s)))==self.raw[int(i)] for i,s in test)
        self.x=np.zeros((len(rows),390),'f')
        for i,t in enumerate(self.raw):
            assert t and len(t)==len(set(t)) and min(t)>=0
            self.x[i,list(t)]=1
        self.y=np.zeros((self.n,805),'f')
        for i,h in read('train_interactions'):
            self.y[int(i),int(h)]=1
        assert self.y.sum()==175943 and self.y.sum(1).min()>0
        classes={t:i for i,t in enumerate(sorted(set(self.raw)))}
        self.case=np.array([classes[t] for t in self.raw])

def top(scores):
    return np.argsort(-scores,axis=1,kind='stable')[:,:5]
def f1(y,pred):
    return 2*np.take_along_axis(y,pred,axis=1).sum(1,dtype=float)/(5+y.sum(1,dtype=float))
