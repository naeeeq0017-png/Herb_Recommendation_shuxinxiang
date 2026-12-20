# -*- coding: utf-8 -*-
"""Train v5 MLP and pair-augmented MLP on chronological windows; cache logits."""
from __future__ import annotations
import sys, time, argparse, json
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v6_common import FRACS, SCORES_DIR, N_SYMPTOMS, N_HERBS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'baseline_v5') if (HERE / 'baseline_v5').exists() else str(HERE))
from symptom_mlp import SymptomMLP, rank_normalize


def build_features(data, uids, sym_vec, pair_vocab=None):
    n = len(uids)
    base = N_SYMPTOMS + sym_vec.shape[1] + 1
    npair = len(pair_vocab) if pair_vocab is not None else 0
    X = np.zeros((n, base + npair), np.float32)
    for r, u in enumerate(uids):
        ss = np.nonzero(data.X[u])[0].tolist()
        X[r, ss] = 1.0
        X[r, N_SYMPTOMS:N_SYMPTOMS + sym_vec.shape[1]] = sym_vec[ss].mean(axis=0)
        if pair_vocab:
            for a, b in combinations(sorted(ss), 2):
                j = pair_vocab.get((a, b))
                if j is not None:
                    X[r, base + j] = 1.0
        X[r, -1] = (len(ss) - 1.5) / 0.6
    return X


def make_pair_vocab(data, fit_ids, min_count):
    c = Counter()
    for u in fit_ids:
        ss = np.nonzero(data.X[u])[0].tolist()
        c.update(combinations(sorted(ss), 2))
    return {p: i for i, (p, n) in enumerate((q for q in c.items() if q[1] >= min_count))}


def train_and_predict(Xtr, Ytr, Xva, seed=2026, epochs=3, batch=512, lr=1e-3,
                      hidden=(512, 256), threads=4, dropout=(0.25, 0.20)):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    prior = Ytr.mean(0)
    pc = Ytr.sum(0)
    pw = np.sqrt((len(Ytr) - pc + 1.0) / (pc + 1.0)).clip(1.0, 8.0).astype(np.float32)
    model = SymptomMLP(Xtr.shape[1], Ytr.shape[1], prior)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    Xt = torch.from_numpy(Xtr); Yt = torch.from_numpy(Ytr); pw_t = torch.from_numpy(pw)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        ls = 0.0
        for st in range(0, len(Xt), batch):
            ix = perm[st:st + batch]
            logits = model(Xt[ix])
            loss = F.binary_cross_entropy_with_logits(logits, Yt[ix], pos_weight=pw_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ls += float(loss.detach()) * len(ix)
        hist.append(ls / len(Xt))
    model.eval()
    with torch.inference_mode():
        out = np.concatenate([model(torch.from_numpy(Xva[s:s + 512])).numpy()
                              for s in range(0, len(Xva), 512)], axis=0)
    return out, hist
