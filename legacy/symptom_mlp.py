"""A compact non-dual-tower multilabel MLP for symptom-to-herb prediction."""
import numpy as np
import torch
from torch import nn


class SymptomMLP(nn.Module):
    def __init__(self, input_dim: int, num_herbs: int, prior: np.ndarray):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, num_herbs),
        )
        with torch.no_grad():
            p = torch.as_tensor(prior, dtype=torch.float32).clamp(1e-5, 1 - 1e-5)
            self.net[-1].bias.copy_(torch.logit(p))

    def forward(self, x):
        return self.net(x)


def build_symptom_features(features: dict[int, list[int]], user_ids: list[int],
                           num_symptoms: int, symptom_vectors: np.ndarray) -> np.ndarray:
    """Concatenate multi-hot IDs, mean BGE symptom vector, and symptom count."""
    x = np.zeros((len(user_ids), num_symptoms), dtype=np.float32)
    pooled = np.zeros((len(user_ids), symptom_vectors.shape[1]), dtype=np.float32)
    counts = np.zeros((len(user_ids), 1), dtype=np.float32)
    for row, user_id in enumerate(user_ids):
        symptom_ids = features[user_id]
        x[row, symptom_ids] = 1.0
        pooled[row] = symptom_vectors[symptom_ids].mean(axis=0)
        counts[row, 0] = len(symptom_ids)
    counts = (counts - 1.5) / 0.6
    return np.concatenate([x, pooled, counts], axis=1)


def rank_normalize(scores: np.ndarray) -> np.ndarray:
    """Convert class scores to row-wise percentile ranks, averaging ties."""
    from scipy.stats import rankdata
    if scores.ndim != 2:
        raise ValueError('scores 必须是二维矩阵')
    if scores.shape[1] <= 1:
        return np.zeros_like(scores, dtype=np.float32)
    return ((rankdata(scores, method='average', axis=1) - 1.0) /
            float(scores.shape[1] - 1)).astype(np.float32)
