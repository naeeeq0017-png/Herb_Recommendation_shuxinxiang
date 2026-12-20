# -*- coding: utf-8 -*-
"""Shared helpers for v6 experiments: data, chronological windows, v5 components, caching."""
from __future__ import annotations
import sys, json, time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
BASELINE = HERE
SCORES_DIR = HERE / 'scores'
N_SYMPTOMS, N_HERBS = 390, 805
FRACS = (0.7, 0.8, 0.9)


def windows(data, fracs=FRACS):
    ids = data.train_ids.tolist()
    out = {}
    for frac in fracs:
        k = int(len(ids) * frac)
        out[frac] = (ids[:k], ids[k:])
    return out


def f1_topk(scores, uids, data, k=5):
    total = 0.0
    for row, uid in zip(scores, uids):
        order = np.lexsort((np.arange(scores.shape[1]), -row))[:k]
        truth = data.Y[uid] > 0
        hits = int(truth[order].sum())
        total += 2.0 * hits / (5.0 + truth.sum())
    return total / len(uids)


def top5(scores):
    return np.array([np.lexsort((np.arange(scores.shape[1]), -row))[:5] for row in scores])


def rank01(s):
    return ((rankdata(s, method='average', axis=1) - 1.0) / float(s.shape[1] - 1)).astype(np.float32)


def zscore(s):
    return ((s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)).astype(np.float32)


def save_scores(name, frac, scores):
    np.save(SCORES_DIR / f'{name}__{frac:.2f}.npy', scores.astype(np.float32))


def load_scores(name, frac):
    return np.load(SCORES_DIR / f'{name}__{frac:.2f}.npy')


def v5_components(features, labels, fit_ids, val_ids, alpha=20.0, idf_power=1.0,
                  similarity_gamma=5.0, association_length_power=0.25, chunk_size=256):
    """Replicates SymptomHybridRecommender.predict_scores internals; returns (knn_raw, assoc_raw)."""
    from hybrid_knn import _matrix_from_records, _labels_matrix
    X_train = _matrix_from_records(features, fit_ids, N_SYMPTOMS)
    Y_train = _labels_matrix(labels, fit_ids, N_HERBS)
    X_query = _matrix_from_records(features, val_ids, N_SYMPTOMS)
    n = len(fit_ids)
    df = np.asarray(X_train.sum(axis=0)).ravel().astype(np.float64)
    idf = (np.log((n + 1.0) / (df + 1.0)) + 1.0)
    idf = np.power(idf, idf_power).astype(np.float32)
    X_weighted = X_train.multiply(np.sqrt(idf).astype(np.float32)).tocsr()
    Xq_weighted = X_query.multiply(np.sqrt(idf).astype(np.float32)).tocsr()
    row_weight_sum = np.asarray(X_train @ idf, dtype=np.float32).ravel()
    query_weight_sum = np.asarray(X_query @ idf, dtype=np.float32).ravel()
    herb_count = np.asarray(Y_train.sum(axis=0)).ravel().astype(np.float64)
    prior = np.maximum(herb_count / float(n), 1e-10)
    prior /= prior.sum()
    symptom_count = np.asarray(X_train.sum(axis=0)).ravel().astype(np.float64)
    cooc = (X_train.T @ Y_train).toarray().astype(np.float64)
    cond = (cooc + alpha * prior[None, :]) / (symptom_count[:, None] + alpha)
    cond = np.maximum(cond, 1e-12)
    log_prior = np.log(prior).astype(np.float32)
    log_cond_lift = (np.log(cond) - np.log(prior[None, :])).astype(np.float32)
    global_prior = prior.astype(np.float32)

    knn_raw = np.empty((len(val_ids), N_HERBS), dtype=np.float32)
    assoc_raw = np.empty((len(val_ids), N_HERBS), dtype=np.float32)
    for start in range(0, len(val_ids), chunk_size):
        end = min(len(val_ids), start + chunk_size)
        q_binary = X_query[start:end]
        q_weighted = Xq_weighted[start:end]
        intersection = (q_weighted @ X_weighted.T).tocsr()
        row_counts = np.diff(intersection.indptr)
        repeated_qsum = np.repeat(query_weight_sum[start:end], row_counts)
        train_cols = intersection.indices
        train_sum_for_entries = row_weight_sum[train_cols]
        denom_entries = repeated_qsum + train_sum_for_entries - intersection.data
        sims = np.divide(intersection.data, np.maximum(denom_entries, 1e-12), dtype=np.float32)
        sims = np.power(sims, similarity_gamma, dtype=np.float32)
        weighted_sim = csr_matrix((sims, train_cols.copy(), intersection.indptr.copy()), shape=intersection.shape)
        knn_sum = np.asarray(weighted_sim.sum(axis=1)).ravel()
        knn_scores = (weighted_sim @ Y_train).toarray().astype(np.float32, copy=False)
        nonzero = knn_sum > 1e-12
        if np.any(nonzero):
            knn_scores[nonzero] /= knn_sum[nonzero, None]
        knn_scores[~nonzero] = global_prior
        assoc_scores = np.asarray(q_binary @ log_cond_lift, dtype=np.float32)
        if association_length_power:
            q_counts = np.diff(q_binary.indptr).astype(np.float32)
            assoc_scores /= np.maximum(q_counts[:, None], 1.0) ** association_length_power
        assoc_scores += log_prior[None, :]
        knn_raw[start:end] = knn_scores
        assoc_raw[start:end] = assoc_scores
    return knn_raw, assoc_raw


def symptom_counts(data, uids):
    return np.asarray([int((data.X[u] > 0).sum()) for u in uids], dtype=np.int64)


def v5_base(knn_raw, assoc_raw, counts, knn_weight_one=0.4, knn_weight_two_plus=0.5):
    knn_rank = rank01(knn_raw)
    assoc_rank = rank01(assoc_raw)
    w = np.where(counts == 1, knn_weight_one, knn_weight_two_plus).astype(np.float32)
    return w[:, None] * knn_rank + (1.0 - w[:, None]) * assoc_rank
