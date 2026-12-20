"""Train two independent cross-fitted networks and keep their snapshot mean."""
from dataset import Data, ROOT, np, top, f1
from learn13 import training, train, predict

def branch(d,fit,val,grouped):
    samples,names=training(d,fit,parts=4 if grouped else 6,grouped=grouped)
    outputs=predict(d,fit,val,train(samples,names))
    return (outputs[10]+outputs[20])/2

def fit_predict(d,fit,val):
    a=branch(d,fit,val,False)
    b=branch(d,fit,val,True)
    return a,b
