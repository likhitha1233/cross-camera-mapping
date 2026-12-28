"""Team clustering from a torso colour descriptor.

Each track becomes one descriptor (the median over its torso crops). The final
payload clusters the tracks of BOTH views together in one k-means, so a cluster
id has the same meaning in ``broadcast`` and ``tacticam``. Per-view clustering
is kept in ``cluster_tracks`` for tests and single-view use only.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import io

TORSO_ROWS = (0.10, 0.55)
TORSO_COLS = (0.18, 0.82)


def torso_box(box: list[float] | np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """Upper-body region of a person box, in image pixels."""
    x1, y1, x2, y2 = io.clip_box(box, width, height)
    box_h = y2 - y1
    box_w = x2 - x1
    ty1 = y1 + int(round(TORSO_ROWS[0] * box_h))
    ty2 = y1 + int(round(TORSO_ROWS[1] * box_h))
    tx1 = x1 + int(round(TORSO_COLS[0] * box_w))
    tx2 = x1 + int(round(TORSO_COLS[1] * box_w))
    ty1 = max(y1, min(ty1, y2 - 1))
    ty2 = max(ty1 + 1, min(ty2, y2))
    tx1 = max(x1, min(tx1, x2 - 1))
    tx2 = max(tx1 + 1, min(tx2, x2))
    return tx1, ty1, tx2, ty2


def crop_box(frame: np.ndarray, box: list[float] | np.ndarray, torso: bool = True) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = torso_box(box, width, height) if torso else io.clip_box(box, width, height)
    return frame[y1:y2, x1:x2]


def colour_descriptor(crops: list[np.ndarray]) -> np.ndarray:
    """Median HSV summary of a track's torso crops.

    Hue is circular, so it enters as weighted cosine and sine. Saturation and
    value enter as medians. Low-saturation pixels (white kits, skin, grass)
    contribute little hue.
    """
    if not crops:
        return np.zeros(4, dtype=float)
    per_crop = []
    for crop in crops:
        if crop.size == 0:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue = hsv[..., 0].astype(np.float64) * (2.0 * np.pi / 180.0)
        sat = hsv[..., 1].astype(np.float64) / 255.0
        val = hsv[..., 2].astype(np.float64) / 255.0
        weight = np.maximum(sat, 0.05)
        per_crop.append(
            [
                float(np.average(np.cos(hue), weights=weight)),
                float(np.average(np.sin(hue), weights=weight)),
                float(np.median(sat)),
                float(np.median(val)),
            ]
        )
    if not per_crop:
        return np.zeros(4, dtype=float)
    return np.median(np.asarray(per_crop, dtype=float), axis=0)


def descriptor_for_tracks(video: str, tracks: list[dict], stride: int = 1) -> dict[int, np.ndarray]:
    """One descriptor per track, read straight from the clip."""
    wanted: dict[int, list[int]] = {}
    for track in tracks:
        frames = track["frames"][::stride]
        for frame_index, box in zip(frames, track["boxes"][::stride]):
            wanted.setdefault(int(frame_index), []).append((int(track["id"]), box))

    buckets: dict[int, list[np.ndarray]] = {int(t["id"]): [] for t in tracks}
    for frame_index, frame in io.iter_frames(video):
        items = wanted.get(frame_index)
        if not items:
            continue
        for track_id, box in items:
            crop = crop_box(frame, box, torso=True)
            if crop.size:
                buckets[track_id].append(crop)
    return {track_id: colour_descriptor(crops) for track_id, crops in buckets.items()}


def _standardise(matrix: np.ndarray) -> np.ndarray:
    return (matrix - matrix.mean(axis=0)) / (matrix.std(axis=0) + 1e-9)


def cluster_tracks(
    descriptors: dict[int, np.ndarray],
    k: int = 3,
    seed: int = 0,
) -> dict:
    """k-means over one view's track descriptors; returns labels, sizes and silhouette."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    track_ids = sorted(descriptors)
    if not track_ids:
        return {"labels": {}, "sizes": [], "silhouette": None, "k_used": 0}
    matrix = np.asarray([descriptors[t] for t in track_ids], dtype=float)
    k_used = int(max(1, min(k, matrix.shape[0])))
    if k_used == 1:
        labels = np.zeros(matrix.shape[0], dtype=int)
        silhouette = None
    else:
        standardised = _standardise(matrix)
        labels = KMeans(n_clusters=k_used, n_init=10, random_state=seed).fit_predict(standardised)
        silhouette = (
            float(silhouette_score(standardised, labels)) if len(set(labels)) > 1 and matrix.shape[0] > k_used else None
        )

    sizes = [int((labels == c).sum()) for c in range(int(labels.max()) + 1)]
    return {
        "labels": {int(t): int(c) for t, c in zip(track_ids, labels)},
        "sizes": sizes,
        "silhouette": silhouette,
        "k_used": k_used,
        "k_requested": int(k),
    }


def cluster_tracks_joint(
    descriptors_by_view: dict[str, dict[int, np.ndarray]],
    k: int = 3,
    seed: int = 0,
) -> dict:
    """One k-means over the track descriptors of BOTH views.

    Cluster ids therefore live in one label space: cluster 0 in ``broadcast``
    is the same team/kit group as cluster 0 in ``tacticam``.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    rows: list[np.ndarray] = []
    keys: list[tuple[str, int]] = []
    for view in sorted(descriptors_by_view):
        for track_id in sorted(descriptors_by_view[view]):
            rows.append(np.asarray(descriptors_by_view[view][track_id], dtype=float))
            keys.append((view, int(track_id)))
    views: dict[str, dict] = {}
    if not rows:
        for view in descriptors_by_view:
            views[view] = {"labels": {}, "sizes": [], "silhouette": None, "k_used": 0, "k_requested": int(k)}
        return {"views": views, "joint_silhouette": None, "k_used": 0, "k_requested": int(k)}

    matrix = np.asarray(rows, dtype=float)
    k_used = int(max(1, min(k, matrix.shape[0])))
    # The descriptor components are already comparable (cos/sin in [-1, 1],
    # sat/val in [0, 1]). Do not rescale per dimension: a tiny cross-view
    # variance in one component would otherwise dominate the clustering.
    standardised = matrix
    if k_used == 1:
        labels = np.zeros(matrix.shape[0], dtype=int)
    else:
        labels = KMeans(n_clusters=k_used, n_init=10, random_state=seed).fit_predict(standardised)
    joint_silhouette = (
        float(silhouette_score(standardised, labels)) if len(set(labels)) > 1 and matrix.shape[0] > k_used else None
    )

    label_map = {key: int(label) for key, label in zip(keys, labels)}
    for view in descriptors_by_view:
        view_tracks = sorted(descriptors_by_view[view])
        view_labels = {int(t): label_map[(view, int(t))] for t in view_tracks}
        indices = [i for i, (v, _) in enumerate(keys) if v == view]
        view_lab = labels[indices] if indices else np.zeros(0, dtype=int)
        sizes = [int((view_lab == c).sum()) for c in range(k_used)]
        silhouette = None
        if len(indices) > k_used and len(set(view_lab.tolist())) > 1:
            silhouette = float(silhouette_score(standardised[indices], view_lab))
        views[view] = {
            "labels": view_labels,
            "sizes": sizes,
            "silhouette": silhouette,
            "k_used": k_used,
            "k_requested": int(k),
        }
    return {"views": views, "joint_silhouette": joint_silhouette, "k_used": k_used, "k_requested": int(k)}
