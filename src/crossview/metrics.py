"""Ranking metrics (precision@k, MRR) and bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np

NEG_INF = -np.inf


def ranking_arrays(
    similarity: np.ndarray,
    true_index: np.ndarray,
    allowed: np.ndarray | None = None,
) -> dict:
    """Per-query ranking outcomes for a similarity matrix.

    ``similarity`` is (queries, gallery), higher is better. ``true_index[i]`` is
    the gallery column that matches query ``i``. ``allowed`` (bool, same shape)
    marks pairs the matcher may use; a disallowed true pair counts as a miss.
    """
    sim = np.asarray(similarity, dtype=float)
    true_index = np.asarray(true_index, dtype=int)
    if sim.ndim != 2:
        raise ValueError("similarity must be 2-D")
    n_queries, n_gallery = sim.shape
    if true_index.shape != (n_queries,):
        raise ValueError("true_index must have one entry per query")
    if allowed is None:
        allowed = np.ones_like(sim, dtype=bool)
    allowed = np.asarray(allowed, dtype=bool)
    if allowed.shape != sim.shape:
        raise ValueError("allowed must have the same shape as similarity")

    hit1 = np.zeros(n_queries, dtype=bool)
    hit5 = np.zeros(n_queries, dtype=bool)
    reciprocal_rank = np.zeros(n_queries, dtype=float)
    rank = np.full(n_queries, n_gallery, dtype=int)

    for i in range(n_queries):
        scores = np.where(allowed[i], sim[i], NEG_INF)
        order = np.argsort(-scores, kind="stable")
        target = int(true_index[i])
        position = int(np.flatnonzero(order == target)[0])
        if scores[target] == NEG_INF:
            position = n_gallery
        rank[i] = position
        hit1[i] = position == 0
        hit5[i] = position < 5
        reciprocal_rank[i] = 0.0 if position >= n_gallery else 1.0 / (position + 1)

    return {
        "hit1": hit1,
        "hit5": hit5,
        "rr": reciprocal_rank,
        "rank": rank,
        "queries": int(n_queries),
        "gallery": int(n_gallery),
    }


def bootstrap_ci(
    values: np.ndarray,
    resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> list[float]:
    """Percentile bootstrap CI for the mean of ``values``."""
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        return [0.0, 0.0]
    if arr.size == 1:
        return [float(arr[0]), float(arr[0])]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, arr.size, size=(int(resamples), arr.size))
    means = arr[draws].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    return [float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))]


def summarise(
    arrays: dict,
    resamples: int = 1000,
    seed: int = 0,
) -> dict:
    """Point estimates plus bootstrap CIs for one experiment cell."""
    out = {
        "queries": int(arrays["queries"]),
        "gallery": int(arrays["gallery"]),
        "random_precision_at_1": float(1.0 / arrays["gallery"]) if arrays["gallery"] else 0.0,
    }
    for name, key in (("precision_at_1", "hit1"), ("precision_at_5", "hit5"), ("mrr", "rr")):
        values = np.asarray(arrays[key], dtype=float)
        out[name] = float(values.mean()) if values.size else 0.0
        out[f"{name}_ci95"] = bootstrap_ci(values, resamples=resamples, seed=seed)
    return out


def random_rank_of_chance(n_gallery: int) -> float:
    """Expected MRR of a uniformly random ranking (documented baseline)."""
    if n_gallery <= 0:
        return 0.0
    return float(np.mean([1.0 / (i + 1) for i in range(n_gallery)]))
