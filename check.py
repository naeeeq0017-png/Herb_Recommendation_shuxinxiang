"""Validate the course CSV contract by reading it back."""
import hashlib
import csv
import json
import numpy as np
from dataset import ROOT,Data

def valid(path,d):
    ordered=[]
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f,strict=True)
        if next(reader)!=['user_id','item_ids']:
            raise ValueError('Wrong header')
        for row,uid in zip(reader,d.test,strict=True):
            if len(row)!=2 or row[0]!=str(uid):
                raise ValueError(f'Wrong ID or column count at {uid}')
            items=json.loads(row[1])
            if type(items) is not list or len(items)!=5 or not all(type(k) is int and 0<=k<805 for k in items) or len(set(items))!=5:
                raise ValueError(f'Invalid recommendation at {uid}')
            ordered.append(items)
    return np.array(ordered)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
