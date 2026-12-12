"""
metrics.py

Greedy one-to-one source matching metrics for star detection evaluation.
"""

import numpy as np
from scipy.spatial import cKDTree


def match_sources(xy_pred, xy_ref, r=3.0):
    """Greedy one-to-one matching of predicted vs reference source positions.

    Returns dict with tp, fp, fn, precision, recall, f1.
    """
    xy_pred = np.asarray(xy_pred, dtype=np.float64).reshape(-1, 2)
    xy_ref = np.asarray(xy_ref, dtype=np.float64).reshape(-1, 2)
    n_pred, n_ref = len(xy_pred), len(xy_ref)
    tp = 0
    if n_pred and n_ref:
        tree = cKDTree(xy_ref)
        dists, idxs = tree.query(xy_pred, k=min(5, n_ref), distance_upper_bound=r)
        dists = np.atleast_2d(dists.reshape(n_pred, -1))
        idxs = np.atleast_2d(idxs.reshape(n_pred, -1))
        used = np.zeros(n_ref, dtype=bool)
        for i in np.argsort(dists[:, 0]):
            for d, j in zip(dists[i], idxs[i]):
                if not np.isfinite(d):
                    break
                if not used[j]:
                    used[j] = True
                    tp += 1
                    break
    fp = n_pred - tp
    fn = n_ref - tp
    precision = tp / n_pred if n_pred else 1.0
    recall = tp / n_ref if n_ref else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
