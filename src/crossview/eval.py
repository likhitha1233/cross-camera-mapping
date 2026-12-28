"""Evaluation: split-track proxy (E1), perturbation proxy (E2), labels (E3)."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from . import features, io, match as match_mod, metrics

LABELS_COLUMNS = ("tacticam_track", "broadcast_track")


def _team_labels(root: str | Path | None, view: str) -> dict[int, int]:
    payload = io.load_json(io.outputs_dir(root) / "teams.json")
    return {int(k): int(v) for k, v in payload["views"][view]["labels"].items()}


def _gate_same_view(ids: list[int], labels: dict[int, int], gate: bool) -> np.ndarray:
    if not gate:
        return np.ones((len(ids), len(ids)), dtype=bool)
    allowed = np.zeros((len(ids), len(ids)), dtype=bool)
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            allowed[i, j] = labels.get(int(a)) is not None and labels.get(int(a)) == labels.get(int(b))
    return allowed


def split_track_proxy(
    data: dict,
    labels: dict[int, int],
    feature: str,
    min_frames: int = 8,
    resamples: int = 1000,
    seed: int = 0,
) -> dict:
    """E1: does a track's early half find its own late half?"""
    ids, early, late = features.split_track_level(data, feature, min_frames)
    if len(ids) < 2:
        return {"status": "too_few_tracks", "tracks": len(ids)}
    similarity = match_mod.similarity(early, late)
    targets = np.arange(len(ids))
    cells = {}
    for gate in (False, True):
        allowed = _gate_same_view(ids, labels, gate)
        arrays = metrics.ranking_arrays(similarity, targets, allowed)
        cell = metrics.summarise(arrays, resamples=resamples, seed=seed)
        cell["gated"] = bool(gate)
        cell["tracks"] = int(len(ids))
        cells["gated" if gate else "ungated"] = cell
    return cells


def _perturb(crop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Seeded synthetic cross-view change: scale, blur, colour, perspective."""
    height, width = crop.shape[:2]
    if height < 2 or width < 2:
        return crop.copy()
    small = cv2.resize(crop, (max(1, width // 2), max(1, height // 2)), interpolation=cv2.INTER_AREA)
    image = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    gain = 1.0 + float(rng.uniform(-0.15, 0.15))
    shift = float(rng.uniform(-12, 12))
    image = np.clip(image.astype(np.float32) * gain + shift, 0, 255)
    channel_gain = 1.0 + rng.uniform(-0.08, 0.08, size=3).astype(np.float32)
    image = np.clip(image * channel_gain, 0, 255).astype(np.uint8)
    source = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    margin = 0.04
    target = np.float32(
        [
            [rng.uniform(0, margin) * width, rng.uniform(0, margin) * height],
            [width - 1 - rng.uniform(0, margin) * width, rng.uniform(0, margin) * height],
            [width - 1 - rng.uniform(0, margin) * width, height - 1 - rng.uniform(0, margin) * height],
            [rng.uniform(0, margin) * width, height - 1 - rng.uniform(0, margin) * height],
        ]
    )
    matrix = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)


def perturbation_proxy(
    view: str,
    data: dict,
    labels: dict[int, int],
    feature: str,
    root: str | Path | None = None,
    min_frames: int = 8,
    resamples: int = 1000,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """E2: does a track's crop still match itself after a synthetic change?"""
    from . import viz

    # Keep the crop rule of each feature: whole person box for meanbgr, torso
    # crop for hsvhist and dino.
    crops = viz.medoid_crops(view, root, min_frames, torso=(feature != "meanbgr"))
    ids = sorted(crops)
    if len(ids) < 2:
        return {"status": "too_few_tracks", "tracks": len(ids)}
    rng = np.random.default_rng(seed)
    originals = [crops[t] for t in ids]
    perturbed = [_perturb(crop, rng) for crop in originals]

    if feature == "meanbgr":
        query = np.asarray([features.feat_meanbgr(c) for c in originals])
        gallery = np.asarray([features.feat_meanbgr(c) for c in perturbed])
    elif feature == "hsvhist":
        query = np.asarray([features.feat_hsvhist(c) for c in originals])
        gallery = np.asarray([features.feat_hsvhist(c) for c in perturbed])
    else:
        encoder = features.DinoEncoder(device=device)
        query = encoder.encode(originals)
        gallery = encoder.encode(perturbed)

    similarity = match_mod.similarity(features.l2_normalise(query), features.l2_normalise(gallery))
    targets = np.arange(len(ids))
    cells = {}
    for gate in (False, True):
        allowed = _gate_same_view(ids, labels, gate)
        arrays = metrics.ranking_arrays(similarity, targets, allowed)
        cell = metrics.summarise(arrays, resamples=resamples, seed=seed)
        cell["gated"] = bool(gate)
        cell["tracks"] = int(len(ids))
        cells["gated" if gate else "ungated"] = cell
    return cells


def load_labels(root: str | Path | None = None) -> dict[int, int] | None:
    """Read data/labels.csv (tacticam_track,broadcast_track) if it exists."""
    path = io.root_path(root) / "data" / "labels.csv"
    if not path.is_file():
        return None
    labels: dict[int, int] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in LABELS_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"data/labels.csv is missing columns: {missing}")
        for row in reader:
            try:
                labels[int(row["tacticam_track"])] = int(row["broadcast_track"])
            except (TypeError, ValueError):
                continue
    return labels


def labels_eval(
    root: str | Path | None = None,
    feature: str = "auto",
    min_frames: int = 8,
    max_cost: float | None = None,
    team_gate_on: bool | None = None,
) -> dict:
    """E3: accuracy against hand labels, when they exist."""
    labels = load_labels(root)
    if not labels:
        return {
            "status": "not_measured",
            "reason": "no ground truth file data/labels.csv",
            "documentation": "docs/LABELLING.md",
            "labelled_pairs": 0,
        }
    data_a = features.load_view("tacticam", root)
    data_b = features.load_view("broadcast", root)
    feature = match_mod.resolve_feature(data_a["meta"]["available"], feature)
    if team_gate_on is None:
        team_gate_on = match_mod.TEAM_GATE_DEFAULT
    ids_a, mat_a, _ = features.track_level(data_a, feature, min_frames)
    ids_b, mat_b, _ = features.track_level(data_b, feature, min_frames)
    derivation = None
    if max_cost is None:
        derivation = match_mod.split_track_distances({"tacticam": data_a, "broadcast": data_b}, feature, min_frames)
        max_cost = derivation["value"]
    cost = match_mod.cost_matrix(mat_a, mat_b)
    allowed = match_mod.team_gate(
        ids_a, _team_labels(root, "tacticam"), ids_b, _team_labels(root, "broadcast"), team_gate_on
    )
    result = match_mod.assign_one_to_one(cost, allowed, max_cost)
    predicted = {int(ids_a[i]): int(ids_b[j]) for i, j in result["pairs"].items()}

    evaluated = [t for t in labels if t in ids_a and labels[t] in ids_b]
    hits = [t for t in evaluated if predicted.get(t) == labels[t]]
    matched_labelled = [t for t in labels if t in ids_a and t in predicted]
    index_a = {t: i for i, t in enumerate(ids_a)}
    targets = [ids_b.index(labels[t]) for t in evaluated]
    rows = [index_a[t] for t in evaluated]
    ranking = None
    if rows:
        arrays = metrics.ranking_arrays(match_mod.similarity(mat_a[rows], mat_b), np.asarray(targets), allowed[rows])
        ranking = metrics.summarise(arrays, resamples=1000, seed=0)
    return {
        "status": "measured",
        "feature": feature,
        "max_cost": float(max_cost),
        "max_cost_source": "derived from E1 split-track distances" if derivation else "user supplied",
        "max_cost_derivation": derivation,
        "team_gate": bool(team_gate_on),
        "labelled_pairs": len(labels),
        "evaluated_pairs": len(evaluated),
        "matched_labelled": len(matched_labelled),
        "correct": len(hits),
        "precision_at_1": float(len(hits) / len(evaluated)) if evaluated else 0.0,
        "one_to_one_accuracy": float(len(hits) / len(labels)) if labels else 0.0,
        "coverage": float(len(matched_labelled) / len(labels)) if labels else 0.0,
        "ranking": ranking,
    }


def run(
    root: str | Path | None = None,
    min_frames: int = 8,
    resamples: int = 1000,
    seed: int = 0,
    max_cost: float | None = None,
    feature: str = "auto",
    team_gate_on: bool | None = None,
    device: str = "cpu",
) -> dict:
    if team_gate_on is None:
        team_gate_on = match_mod.TEAM_GATE_DEFAULT
    materialised = {}
    for view in io.VIEWS:
        data = features.load_view(view, root)
        materialised[view] = data["meta"]["available"]

    payload: dict = {
        "seed": int(seed),
        "min_frames": int(min_frames),
        "resamples": int(resamples),
        "e1": {},
        "e2": {},
    }
    available = sorted({name for names in materialised.values() for name in names})
    for view in io.VIEWS:
        data = features.load_view(view, root)
        labels = _team_labels(root, view)
        payload["e1"][view] = {}
        payload["e2"][view] = {}
        for name in data["meta"]["available"]:
            if feature != "auto" and name != feature:
                continue
            payload["e1"][view][name] = split_track_proxy(
                data, labels, name, min_frames=min_frames, resamples=resamples, seed=seed
            )
            payload["e2"][view][name] = perturbation_proxy(
                view, data, labels, name, root=root, min_frames=min_frames, resamples=resamples, seed=seed,
                device=device,
            )

    matches_path = io.outputs_dir(root) / "matches.json"
    matches = io.load_json(matches_path) if matches_path.exists() else None
    if max_cost is None:
        if matches is not None:
            max_cost = float(matches["max_cost"])
            derivation = matches.get("max_cost_derivation")
            source = matches.get("max_cost_source", "derived from E1 split-track distances")
        else:
            data_a = features.load_view("tacticam", root)
            data_b = features.load_view("broadcast", root)
            resolved = match_mod.resolve_feature(data_a["meta"]["available"], feature)
            derivation = match_mod.split_track_distances({"tacticam": data_a, "broadcast": data_b}, resolved, min_frames)
            max_cost = derivation["value"]
            source = "derived from E1 split-track distances"
    else:
        derivation = None
        source = "user supplied"

    payload["e3"] = labels_eval(
        root, feature=feature, min_frames=min_frames, max_cost=max_cost, team_gate_on=team_gate_on
    )
    payload["max_cost_default"] = float(max_cost)
    payload["max_cost_source"] = source
    payload["max_cost_derivation"] = derivation
    payload["threshold"] = {
        "feature": matches.get("feature") if matches else None,
        "max_cost_default": float(max_cost),
        "source": source,
        "derivation": derivation,
    }
    payload["sensitivity"] = matches.get("sensitivity") if matches else []
    payload["matching"] = {
        "feature": matches["feature"] if matches else None,
        "team_gate": matches["team_gate"] if matches else bool(team_gate_on),
        "max_cost": matches["max_cost"] if matches else float(max_cost),
        "new": matches["new"]["stats"] if matches else {},
        "greedy": matches["greedy"]["stats"] if matches else {},
        "sensitivity": matches.get("sensitivity", []) if matches else [],
        "max_cost_derivation": matches.get("max_cost_derivation") if matches else derivation,
    }
    payload["features_available"] = available
    io.save_json(io.reports_dir(root) / "metrics.json", payload)
    return payload
