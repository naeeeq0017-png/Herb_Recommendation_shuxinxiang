# -*- coding: utf-8 -*-
"""v9 gating library: faithful numpy port of Zhan-qwe's continuous PMI gate
(step4_final_ensemble.py: log_distribution / lambda_vector / threshold_for_first_swap /
strength_at_budget / adjust / row_z) plus a small logistic "shift" model (cv_split.fit_shift).

Everything here is label-free (only symptom features & train/test membership are used for p_test).
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp
from scipy.optimize import minimize

MASKED_SCORE = np.float32(-1e9)

BANDS = {'mid': (0.10, 0.18, 0.14), 'strong': (0.22, 0.30, 0.26)}
SHAPES = (
    (1.0, 0.000, 0.92, 0.010, 0.18),
    (2.5, 0.003, 0.88, 0.025, 0.30),
    (5.0, 0.010, 0.73, 0.090, 0.35),
    (10.0, 0.020, 0.55, 0.30, 0.33),
    (5.0, 0.025, 0.55, 0.54, 0.30),
    (12.0, 0.055, 0.40, 0.42, 0.25),
    (5.0, 0.210, 0.45, 0.40, 0.25),
)


# ---------- Zhan's gate primitives (numpy port) ----------
def row_z(raw):
    mask = raw > MASKED_SCORE
    count = np.maximum(mask.sum(axis=1, keepdims=True), 1)
    mean = np.where(mask, raw, 0).sum(axis=1, keepdims=True) / count
    delta = np.where(mask, raw - mean, 0)
    dev = np.sqrt(np.square(delta).sum(axis=1, keepdims=True) / count)
    return np.where(mask, delta / np.maximum(dev, 1e-6), 0).astype(np.float32)


def log_distribution(prob, active):
    # NOTE: float64 on purpose. Our V6 score is a rank blend whose adjacent gaps can be
    # ~1e-7; doing log/normalise in float32 collapses near-ties and reorders the top-5.
    prob = np.asarray(prob, dtype=np.float64)
    logp = np.log(np.maximum(prob, 1e-300))
    logp[:, ~active] = -1e9
    logp -= logsumexp(logp, axis=1, keepdims=True)
    logp[:, ~active] = -1e9
    return logp


def lambda_vector(profile, cases, p_test, shape):
    kappa, zero, rare, domain, cold = shape
    count = profile['count'][cases]
    unknown = profile['unknown'][cases] > 0
    return np.asarray(zero + rare * kappa / (count + kappa) + domain * p_test[cases] + cold * unknown,
                      dtype=np.float32)


def threshold_for_first_swap(base, z):
    """Per row: the smallest strength s such that adding s*z to base changes the top-5 set."""
    output = np.empty(len(base), np.float64)
    for start in range(0, len(base), 400):
        end = min(len(base), start + 400)
        values, direction = base[start:end], z[start:end]
        best = np.argsort(-values, axis=1, kind='stable')[:, :5]
        outside = values > MASKED_SCORE
        np.put_along_axis(outside, best, False, axis=1)
        sel = np.take_along_axis(values, best, axis=1)
        margin = sel[:, :, None] - values[:, None, :]
        slope = direction[:, None, :] - np.take_along_axis(direction, best, axis=1)[:, :, None]
        eligible = outside[:, None, :] & (slope > 1e-10)
        ratios = np.full(slope.shape, np.inf, np.float32)
        np.divide(np.maximum(margin, 0), slope, out=ratios, where=eligible)
        output[start:end] = ratios.min(axis=(1, 2))
    return output


def strength_at_budget(threshold, amplitude, bounds, aim, back=None):
    events = threshold / np.maximum(amplitude, 1e-22)
    if back is not None:
        events = events[back]
    unique, counts = np.unique(events[np.isfinite(events)], return_counts=True)
    cum = counts.cumsum()
    low, high = int(np.ceil(len(events) * bounds[0])), int(np.floor(len(events) * bounds[1]))
    good = np.flatnonzero((low <= cum) & (cum <= high))
    if not len(good):
        return None
    i = good[np.argmin(abs(cum[good] - round(aim * len(events))))]
    if i + 1 < len(unique):
        return float(0.5 * (unique[i] + unique[i + 1]))
    return float(unique[i] + max(1e-5, 1e-4 * unique[i]))


def adjust(base, z, amplitude, strength):
    result = base + np.float32(strength) * amplitude[:, None] * z
    result[base <= MASKED_SCORE] = MASKED_SCORE
    return result


def changed(before, after):
    return np.any(np.sort(before, axis=1) != np.sort(after, axis=1), axis=1)


# ---------- domain-shift logistic (Zhan cv_split.fit_shift, numpy/sklearn-free) ----------
def fit_shift(X_a, X_b, C=1.0, maxiter=200):
    """Logistic classifier: label 0 for rows of X_a, 1 for rows of X_b.
    Features are the raw symptom multi-hot block; a length column is appended.
    Returns p_a, p_b (probabilities for each row)."""
    Xa = np.asarray(X_a, np.float32)
    Xb = np.asarray(X_b, np.float32)
    la = Xa.sum(1, keepdims=True)
    lb = Xb.sum(1, keepdims=True)
    X = np.vstack([np.hstack([Xa, la]), np.hstack([Xb, lb])]).astype(np.float64)
    y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    n, d = X.shape
    X_aug = np.hstack([X, np.ones((n, 1))])
    yc = 2.0 * y - 1.0

    def loss_grad(theta):
        z = X_aug @ theta
        # log(1+exp(-y*z)) with stable form
        loss = 0.5 * np.dot(theta[:-1], theta[:-1]) + C * np.sum(np.logaddexp(0.0, -yc * z))
        r = C * yc * expit(-yc * z)  # d/dz of C*log(1+exp(-y z)) = -C*y*expit(-y z)
        g = X_aug.T @ (-r)
        g[:-1] += theta[:-1]
        return loss, g

    theta0 = np.zeros(d + 1)
    res = minimize(loss_grad, theta0, jac=True, method='L-BFGS-B',
                   options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-7})
    z = X_aug @ res.x
    p = expit(z)
    return p[:len(Xa)].astype(np.float32), p[len(Xa):].astype(np.float32), res
