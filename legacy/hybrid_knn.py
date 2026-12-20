"""Chronology-robust symptom-only herbal recommender (no dual tower).

The model combines (1) smoothed symptom-herb conditional association and
(2) weighted-Jaccard nearest-neighbour prescription evidence. No user_id,
record position, or test labels are used as predictive features.
"""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import rankdata


def _matrix_from_records(features: dict[int, list[int]], ids: list[int], n_symptoms: int) -> csr_matrix:
    indptr = [0]
    indices = []
    for uid in ids:
        row = sorted(set(features[uid]))
        indices.extend(row)
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.float32)
    return csr_matrix((data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
                      shape=(len(ids), n_symptoms), dtype=np.float32)


def _labels_matrix(labels: dict[int, set[int]], ids: list[int], n_herbs: int) -> csr_matrix:
    indptr = [0]
    indices = []
    for uid in ids:
        indices.extend(sorted(labels[uid]))
        indptr.append(len(indices))
    data = np.ones(len(indices), dtype=np.float32)
    return csr_matrix((data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int64)),
                      shape=(len(ids), n_herbs), dtype=np.float32)


def _rank01(scores: np.ndarray) -> np.ndarray:
    """Convert rows to [0,1] percentile ranks, averaging exact ties."""
    if scores.shape[1] <= 1:
        return np.zeros_like(scores, dtype=np.float32)
    ranks = rankdata(scores, method="average", axis=1)
    return ((ranks - 1.0) / float(scores.shape[1] - 1)).astype(np.float32)



class SymptomHybridRecommender:
    def __init__(self, n_symptoms: int, n_herbs: int, alpha: float = 10.0,
                 idf_power: float = 1.0, similarity_gamma: float = 5.0,
                 knn_weight_one: float = 0.4, knn_weight_two_plus: float = 0.5,
                 association_length_power: float = 0.0):
        self.n_symptoms = n_symptoms
        self.n_herbs = n_herbs
        self.alpha = float(alpha)
        self.idf_power = float(idf_power)
        self.similarity_gamma = float(similarity_gamma)
        self.knn_weight_one = float(knn_weight_one)
        self.knn_weight_two_plus = float(knn_weight_two_plus)
        self.association_length_power = float(association_length_power)

    def fit(self, features: dict[int, list[int]], labels: dict[int, set[int]], train_ids: list[int]):
        self.train_ids = list(train_ids)
        self.X_train = _matrix_from_records(features, self.train_ids, self.n_symptoms)
        self.Y_train = _labels_matrix(labels, self.train_ids, self.n_herbs)
        n = len(self.train_ids)
        if n == 0:
            raise ValueError("训练集不能为空")

        # Inverse document frequency computed strictly on the training fold.
        df = np.asarray(self.X_train.sum(axis=0)).ravel().astype(np.float64)
        idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
        idf = np.power(idf, self.idf_power).astype(np.float32)
        self.idf = idf
        self.X_weighted = self.X_train.multiply(np.sqrt(idf).astype(np.float32)).tocsr()
        self.row_weight_sum = np.asarray(self.X_train @ idf, dtype=np.float32).ravel()

        # P(herb | symptom) with empirical-Bayes smoothing toward global herb prior.
        herb_count = np.asarray(self.Y_train.sum(axis=0)).ravel().astype(np.float64)
        prior = herb_count / float(n)
        prior = np.maximum(prior, 1e-10)
        prior /= prior.sum()
        symptom_count = np.asarray(self.X_train.sum(axis=0)).ravel().astype(np.float64)
        cooc = (self.X_train.T @ self.Y_train).toarray().astype(np.float64)
        cond = (cooc + self.alpha * prior[None, :]) / (symptom_count[:, None] + self.alpha)
        cond = np.maximum(cond, 1e-12)
        self.log_prior = np.log(prior).astype(np.float32)
        self.log_cond_lift = (np.log(cond) - np.log(prior[None, :])).astype(np.float32)
        self.global_prior = prior.astype(np.float32)
        return self

    def predict_scores(self, features: dict[int, list[int]], query_ids: list[int], chunk_size: int = 256):
        X_query = _matrix_from_records(features, query_ids, self.n_symptoms)
        Xq_weighted = X_query.multiply(np.sqrt(self.idf).astype(np.float32)).tocsr()
        query_weight_sum = np.asarray(X_query @ self.idf, dtype=np.float32).ravel()
        result = np.empty((len(query_ids), self.n_herbs), dtype=np.float32)

        for start in range(0, len(query_ids), chunk_size):
            end = min(len(query_ids), start + chunk_size)
            q_binary = X_query[start:end]
            q_weighted = Xq_weighted[start:end]
            # Weighted Jaccard over symptom sets, then emphasize near-duplicates.
            intersection = (q_weighted @ self.X_weighted.T).tocsr()
            # Sparse elementwise operations on stored overlaps only.
            row_counts = np.diff(intersection.indptr)
            repeated_qsum = np.repeat(query_weight_sum[start:end], row_counts)
            # Build aligned train-row indices for sparse entries.
            train_cols = intersection.indices
            train_sum_for_entries = self.row_weight_sum[train_cols]
            denom_entries = repeated_qsum + train_sum_for_entries - intersection.data
            sims = np.divide(intersection.data, np.maximum(denom_entries, 1e-12), dtype=np.float32)
            sims = np.power(sims, self.similarity_gamma, dtype=np.float32)
            weighted_sim = csr_matrix((sims, train_cols.copy(), intersection.indptr.copy()), shape=intersection.shape)
            knn_sum = np.asarray(weighted_sim.sum(axis=1)).ravel()
            knn_scores = (weighted_sim @ self.Y_train).toarray().astype(np.float32, copy=False)
            nonzero = knn_sum > 1e-12
            if np.any(nonzero):
                knn_scores[nonzero] /= knn_sum[nonzero, None]
            # For no-overlap queries the KNN signal is deliberately neutral (prior).
            knn_scores[~nonzero] = self.global_prior

            assoc_scores = np.asarray(q_binary @ self.log_cond_lift, dtype=np.float32)
            if self.association_length_power:
                q_counts = np.diff(q_binary.indptr).astype(np.float32)
                assoc_scores /= np.maximum(q_counts[:, None], 1.0) ** self.association_length_power
            assoc_scores += self.log_prior[None, :]

            # Rank-normalize the two signals so their scales do not dominate each other.
            knn_rank = _rank01(knn_scores)
            assoc_rank = _rank01(assoc_scores)
            counts = np.diff(q_binary.indptr)
            weights = np.where(counts == 1, self.knn_weight_one, self.knn_weight_two_plus).astype(np.float32)
            result[start:end] = weights[:, None] * knn_rank + (1.0 - weights[:, None]) * assoc_rank
        return result

    def predict(self, features: dict[int, list[int]], query_ids: list[int], chunk_size: int = 256):
        scores = self.predict_scores(features, query_ids, chunk_size=chunk_size)
        # Stable deterministic ordering; reverse argsort may reverse tie order,
        # so lexicographic sort makes herb_id an explicit tie breaker.
        predictions = {}
        herb_ids = np.arange(self.n_herbs)
        for uid, row in zip(query_ids, scores):
            order = np.lexsort((herb_ids, -row))[:5]
            predictions[uid] = order.astype(int).tolist()
        return predictions

    def config(self):
        return {
            "model": "weighted-Jaccard symptom KNN + smoothed symptom-herb conditional association",
            "uses_user_id_as_feature": False,
            "uses_test_labels": False,
            "dual_tower": False,
            "alpha": self.alpha,
            "idf_power": self.idf_power,
            "similarity_gamma": self.similarity_gamma,
            "knn_weight_one_symptom": self.knn_weight_one,
            "knn_weight_two_or_more_symptoms": self.knn_weight_two_plus,
            "association_length_power": self.association_length_power,
            "top_k": 5,
        }


def evaluate_chronological(features, labels, n_symptoms, n_herbs,
                           train_fraction: float, config: dict | None = None):
    from metrics import f1_at_5
    ids = sorted(labels)
    split = int(len(ids) * train_fraction)
    train_ids, val_ids = ids[:split], ids[split:]
    model = SymptomHybridRecommender(n_symptoms, n_herbs, **(config or {})).fit(features, labels, train_ids)
    predictions = model.predict(features, val_ids)
    truth = {uid: labels[uid] for uid in val_ids}
    return f1_at_5(predictions, truth), len(train_ids), len(val_ids)
