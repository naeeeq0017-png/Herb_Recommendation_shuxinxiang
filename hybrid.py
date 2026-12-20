"""Score novel symptom sets with a separately trained model. No submitted CSV is read."""
from pathlib import Path
import sys
import numpy as np
from dataset import ROOT, Data, top
from network import fit_predict


def case_index(data):
    """Reconstruct the 2,909 cached prompt indices in order of first occurrence."""
    requested = set(data.raw[int(.7 * data.n):])
    vocab = dict.fromkeys(t for t in data.raw if t in requested)
    lookup = {t: i for i, t in enumerate(vocab)}
    return list(vocab), np.array([lookup.get(t, -1) for t in data.raw], dtype=np.int32)


def train_specialist(data, fit, query):
    """Refit the V11 estimator, including its MLP and LightGBM members."""
    sys.path.insert(0, str(ROOT / 'legacy'))
    from gate import Gate
    from gate_lib import fit_shift
    from statistics_model import baseline
    from reranker import prepare, train, score, rerank

    class Inputs(Gate):
        pass

    d = Inputs()
    d.X, d.Y, d.raw = data.x, data.y, data.raw
    cases, d.case = case_index(data)
    if (d.case[query] < 0).any():
        raise ValueError("This comparison requires a prompt score for each query.")
    d.logp = np.load(ROOT / 'qwen/llm_logp_t1.npy')
    prepare(d)
    for arr in (d.t0, d.logp):
        if arr.shape != (len(cases), 805) or not np.isfinite(arr).all():
            raise ValueError('Invalid language model features.')
    # Only symptom inputs, never the hidden test labels, enter this classifier.
    left, right, _ = fit_shift(data.x[:data.n], data.x[data.test], maxiter=1000)
    d.shift = np.concatenate([left, right])
    stat = baseline(d, fit, query)
    gated = d.gate(fit, query, stat)
    probability = score(d, train(d, fit), fit, query)
    return rerank(gated, probability)


def combine(data, fit, query, primary, specialist):
    """Choose one whole ranked list. Membership is computed on fit only."""
    known = np.isin(data.case[query], data.case[fit])
    return np.where(known[:, None], primary, specialist), known


def recommend(data, fit, query, pure=False):
    if np.intersect1d(fit, query).size:
        raise ValueError('Fit and query sets must be disjoint.')
    print('Training the two V13 networks on cross-fitted evidence...', flush=True)
    blocked, grouped = fit_predict(data, fit, query)
    primary = top(blocked + grouped)
    if pure:
        return primary, None
    # The original gate calibrates its scale over the entire query set.
    print('Training V11 statistical, neural and tree models...', flush=True)
    fallback = train_specialist(data, fit, query)
    return combine(data, fit, query, primary, fallback)
