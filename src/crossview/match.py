"""Association between views: cost matrix, team gating, one-to-one assignment.

The original project greedily took the best partner for every query, which lets
several players share one partner. This module solves a single global assignment
with ``scipy.optimize.linear_sum_assignment`` and keeps the greedy rule as a
measured baseline.

Team labels come from ONE joint k-means over both views (``teams.json``), so a
cluster id means the same kit group in both views. ``TEAM_GATE_DEFAULT`` says
whether gating is on by default after the visual cluster check.

The default cost threshold is derived from the E1 split-track distances: the
95th percentile of the early-vs-late cosine distance of the same track, over
both views and the chosen feature. Nothing is hand-picked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import features, io

LARGE_PENALTY = 1e6
# Contact sheets of the joint clusters show the red outfield cluster agrees in
# both views, but the third cluster mixes white players with yellow-green staff
# and dark tracks in tacticam. Gating stays off by default; enable with
# --team-gate on (the label space is shared either way).
TEAM_GATE_DEFAULT = False
DEFAULT_MAX_COST_PERCENTILE = 95.0
SENSITIVITY_COSTS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)


def resolve_feature(available: list[str], requested: str) -> str:
    """Pick the requested feature, or the best cached one when set to 'auto'."""
    if requested != "auto":
        if requested not in available:
            raise KeyError(f"Feature '{requested}' is not available; cached: {available}")
        return requested
    for candidate in ("dino", "hsvhist", "meanbgr"):
        if candidate in available:
            return candidate
    raise KeyError("No appearance feature is cached; run `python -m crossview features`.")


def similarity(matrix_a: np.ndarray, matrix_b: np.ndarray) -> np.ndarray:
    """Cosine similarity between L2-normalised feature matrices."""
    if matrix_a.size == 0 or matrix_b.size == 0:
        return np.zeros((matrix_a.shape[0], matrix_b.shape[0]))
    return np.clip(np.asarray(matrix_a, float) @ np.asarray(matrix_b, float).T, -1.0, 1.0)


def cost_matrix(matrix_a: np.ndarray, matrix_b: np.ndarray) -> np.ndarray:
    return np.clip(1.0 - similarity(matrix_a, matrix_b), 0.0, 2.0)


def team_gate(
    ids_a: list[int],
    teams_a: dict[int, int],
    ids_b: list[int],
    teams_b: dict[int, int],
    gate: bool = True,
) -> np.ndarray:
    """Boolean matrix: may these two tracks be paired?"""
    if not gate:
        return np.ones((len(ids_a), len(ids_b)), dtype=bool)
    allowed = np.zeros((len(ids_a), len(ids_b)), dtype=bool)
    for i, track_a in enumerate(ids_a):
        cluster_a = teams_a.get(int(track_a))
        for j, track_b in enumerate(ids_b):
            if cluster_a is not None and cluster_a == teams_b.get(int(track_b)):
                allowed[i, j] = True
    return allowed


def assign_one_to_one(cost: np.ndarray, allowed: np.ndarray, max_cost: float) -> dict:
    """Global one-to-one assignment, leaving expensive or forbidden pairs unmatched.

    ``scipy.optimize.linear_sum_assignment`` rejects an infeasible matrix, so
    forbidden / over-threshold cells get a large finite penalty instead of inf.
    After the solve, every pair whose original cost is above ``max_cost`` or
    whose cell is forbidden by the gate is dropped.
    """
    cost = np.asarray(cost, dtype=float)
    allowed = np.asarray(allowed, dtype=bool)
    if cost.size == 0:
        return {"pairs": {}, "unmatched_a": [], "unmatched_b": []}
    if allowed.shape != cost.shape:
        raise ValueError("allowed must have the same shape as cost")
    valid = allowed & np.isfinite(cost) & (cost <= float(max_cost))
    result = {
        "pairs": {},
        "unmatched_a": list(range(cost.shape[0])),
        "unmatched_b": list(range(cost.shape[1])),
    }
    if not valid.any():
        return result
    penalty = max(LARGE_PENALTY, float(max_cost) + 1.0)
    work = np.where(valid, cost, penalty)
    rows, cols = linear_sum_assignment(work)
    pairs = {
        int(r): int(c)
        for r, c in zip(rows, cols)
        if valid[r, c]
    }
    used = set(pairs.values())
    return {
        "pairs": pairs,
        "unmatched_a": [i for i in range(cost.shape[0]) if i not in pairs],
        "unmatched_b": [j for j in range(cost.shape[1]) if j not in used],
    }


def greedy_assign(similarity_matrix: np.ndarray, allowed: np.ndarray | None = None) -> dict:
    """The original rule: best partner per row, shared partners allowed."""
    sim = np.asarray(similarity_matrix, dtype=float)
    if sim.size == 0:
        return {"pairs": {}, "unmatched_a": []}
    if allowed is None:
        allowed = np.ones_like(sim, dtype=bool)
    pairs: dict[int, int] = {}
    for i in range(sim.shape[0]):
        row = np.where(allowed[i], sim[i], -np.inf)
        if not np.isfinite(row).any() or np.all(row == -np.inf):
            continue
        pairs[i] = int(np.argmax(row))
    return {"pairs": pairs, "unmatched_a": [i for i in range(sim.shape[0]) if i not in pairs]}


def assignment_stats(
    cost: np.ndarray,
    allowed: np.ndarray,
    result: dict,
    ids_a: list[int],
    ids_b: list[int],
) -> dict:
    """Summary of one assignment, including winner margins."""
    pairs = result["pairs"]
    sims = []
    margins = []
    for i, j in pairs.items():
        sims.append(1.0 - float(cost[i, j]))
        alternatives = np.where(allowed[i], cost[i], np.inf)
        alternatives = np.delete(alternatives, j)
        competitor = float(np.min(alternatives)) if alternatives.size and np.isfinite(alternatives).any() else float("nan")
        margins.append(competitor - float(cost[i, j]) if np.isfinite(competitor) else float("nan"))
    margins_arr = np.asarray([m for m in margins if np.isfinite(m)], dtype=float)
    return {
        "pairs": len(pairs),
        "matched_a": len(pairs),
        "unmatched_a": len(result["unmatched_a"]),
        "unmatched_b": len(result.get("unmatched_b", [])),
        "one_to_one": len(set(pairs.values())) == len(pairs),
        "coverage_of_smaller_view": float(len(pairs) / max(1, min(len(ids_a), len(ids_b)))),
        "similarity_mean": float(np.mean(sims)) if sims else 0.0,
        "similarity_min": float(np.min(sims)) if sims else 0.0,
        "similarity_max": float(np.max(sims)) if sims else 0.0,
        "margin_mean": float(margins_arr.mean()) if margins_arr.size else 0.0,
        "margin_median": float(np.median(margins_arr)) if margins_arr.size else 0.0,
        "margin_min": float(margins_arr.min()) if margins_arr.size else 0.0,
    }


def split_track_distances(
    data_by_view: dict[str, dict],
    feature: str,
    min_frames: int = 8,
    percentile: float = DEFAULT_MAX_COST_PERCENTILE,
) -> dict:
    """Cosine distances between the early and late half of the same track (E1).

    Returns the chosen percentile over all eligible tracks of both views and the
    per-view summary, so the threshold can be documented and audited.
    """
    per_view: dict[str, dict] = {}
    pooled: list[np.ndarray] = []
    for view in sorted(data_by_view):
        ids, early, late = features.split_track_level(data_by_view[view], feature, min_frames)
        if not len(ids):
            per_view[view] = {"tracks": 0, "median": None, "p95": None}
            continue
        sims = np.clip(np.sum(early * late, axis=1), -1.0, 1.0)
        distances = 1.0 - sims
        pooled.append(distances)
        per_view[view] = {
            "tracks": int(len(ids)),
            "median": float(np.median(distances)),
            "p95": float(np.percentile(distances, percentile)),
        }
    if pooled:
        all_distances = np.concatenate(pooled)
        value = float(np.percentile(all_distances, percentile))
        count = int(all_distances.size)
        median = float(np.median(all_distances))
    else:
        value, count, median = 0.35, 0, None
    return {
        "feature": feature,
        "percentile": float(percentile),
        "value": value,
        "tracks": count,
        "median": median,
        "per_view": per_view,
        "rule": "95th percentile of early-vs-late cosine distance of the same track (E1 split-track proxy, both views)",
    }


def sensitivity_table(
    cost: np.ndarray,
    allowed: np.ndarray,
    default_max_cost: float,
    max_costs: tuple[float, ...] = SENSITIVITY_COSTS,
) -> list[dict]:
    """Matched pairs and mean similarity for several max_cost values."""
    default_value = round(float(default_max_cost), 4)
    values = sorted({round(float(v), 4) for v in max_costs} | {default_value})
    rows = []
    for max_cost in values:
        result = assign_one_to_one(cost, allowed, max_cost)
        sims = [1.0 - float(cost[i, j]) for i, j in result["pairs"].items()]
        rows.append(
            {
                "max_cost": float(max_cost),
                "matched_pairs": int(len(result["pairs"])),
                "unmatched_query": int(len(result["unmatched_a"])),
                "unmatched_gallery": int(len(result["unmatched_b"])),
                "mean_similarity": float(np.mean(sims)) if sims else 0.0,
                "is_default": bool(abs(max_cost - default_value) < 1e-9),
            }
        )
    return rows


def run(
    root: str | Path | None = None,
    feature: str = "auto",
    max_cost: float | None = None,
    team_gate_on: bool | None = None,
    min_frames: int = 8,
    match_view: str = "tacticam",
    other_view: str = "broadcast",
) -> dict:
    """Match every track of one view to at most one track of the other view."""
    out = io.outputs_dir(root)
    data_a = features.load_view(match_view, root)
    data_b = features.load_view(other_view, root)
    feature = resolve_feature(data_a["meta"]["available"], feature)
    if feature not in data_b["meta"]["available"]:
        raise KeyError(f"Feature '{feature}' missing for {other_view}; rerun features for both views.")
    if team_gate_on is None:
        team_gate_on = TEAM_GATE_DEFAULT

    ids_a, mat_a, _ = features.track_level(data_a, feature, min_frames)
    ids_b, mat_b, _ = features.track_level(data_b, feature, min_frames)
    team_labels = io.load_json(out / "teams.json")["views"]
    teams_a = {int(k): int(v) for k, v in team_labels[match_view]["labels"].items()}
    teams_b = {int(k): int(v) for k, v in team_labels[other_view]["labels"].items()}

    derivation = None
    if max_cost is None:
        derivation = split_track_distances({match_view: data_a, other_view: data_b}, feature, min_frames)
        max_cost = derivation["value"]

    cost = cost_matrix(mat_a, mat_b)
    allowed = team_gate(ids_a, teams_a, ids_b, teams_b, gate=team_gate_on)
    new = assign_one_to_one(cost, allowed, max_cost)
    greedy = greedy_assign(similarity(mat_a, mat_b), allowed)

    payload = {
        "feature": feature,
        "max_cost": float(max_cost),
        "max_cost_source": "derived from E1 split-track distances" if derivation else "user supplied",
        "max_cost_derivation": derivation,
        "team_gate": bool(team_gate_on),
        "min_frames": int(min_frames),
        "views": {"query": match_view, "gallery": other_view},
        "ids": {"query": [int(i) for i in ids_a], "gallery": [int(i) for i in ids_b]},
        "coverage": {"allowed_pairs": int(allowed.sum()), "possible_pairs": int(allowed.size)},
        "sensitivity": sensitivity_table(cost, allowed, max_cost),
        "new": {
            "stats": assignment_stats(cost, allowed, new, ids_a, ids_b),
            "pairs": {int(ids_a[i]): int(ids_b[j]) for i, j in new["pairs"].items()},
            "unmatched_query": [int(ids_a[i]) for i in new["unmatched_a"]],
        },
        "greedy": {
            "stats": {
                "pairs": len(greedy["pairs"]),
                "distinct_partners": len(set(greedy["pairs"].values())),
                "shared_partners": len(greedy["pairs"]) - len(set(greedy["pairs"].values())),
                "unmatched_a": len(greedy["unmatched_a"]),
            },
            "pairs": {int(ids_a[i]): int(ids_b[j]) for i, j in greedy["pairs"].items()},
        },
    }
    io.save_json(out / "matches.json", payload)
    io.save_json(io.reports_dir(root) / "matching.json", payload)
    return payload
