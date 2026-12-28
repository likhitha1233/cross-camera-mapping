"""Appearance feature registry.

Crops used by each feature (also written to the feature cache metadata):

- ``meanbgr``: the ORIGINAL rule, mean BGR of the whole person box.
- ``hsvhist``: joint HSV histogram of the torso crop.
- ``dino``: pretrained DINOv2 ViT-S/14 embedding through timm (loaded only
  when asked) of the torso crop.

Team clustering also uses the torso crop. Track-level features are the median
over the track's crops, L2-normalised. The cache is valid only when the cache
key (min_frames, use_dino, crop settings, model and histogram settings)
matches; a mismatch recomputes it.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import io, teams, track as track_mod

FEATURE_TYPES: tuple[str, ...] = ("meanbgr", "hsvhist", "dino")
DINO_MODEL = "vit_small_patch14_dinov2.lvd142m"
DINO_DIM = 384
DINO_INPUT_SIZE = 84
HSV_BINS = (8, 4, 4)


def feat_meanbgr(crop_bgr: np.ndarray) -> np.ndarray:
    """Mean BGR of the WHOLE person box, scaled to 0..1 (the original rule)."""
    if crop_bgr is None or crop_bgr.size == 0:
        return np.zeros(3, dtype=float)
    return np.asarray(cv2.mean(crop_bgr)[:3], dtype=float) / 255.0


def feat_hsvhist(crop_bgr: np.ndarray) -> np.ndarray:
    """Joint 8x4x4 HSV histogram of a torso crop, L1-normalised."""
    if crop_bgr is None or crop_bgr.size == 0:
        return np.zeros(int(np.prod(HSV_BINS)), dtype=float)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        list(HSV_BINS),
        [0, 180, 0, 256, 0, 256],
    ).ravel()
    hist = hist.astype(np.float64)
    total = hist.sum()
    return hist / total if total > 0 else hist


def _square_pad(crop_bgr: np.ndarray, size: int) -> np.ndarray:
    """Aspect-preserving resize to (size, size) with edge padding."""
    height, width = crop_bgr.shape[:2]
    if height == 0 or width == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    scale = size / max(height, width)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


class DinoEncoder:
    """DINOv2 ViT-S/14 through timm, CPU by default."""

    def __init__(self, device: str = "cpu", batch_size: int = 4, input_size: int = DINO_INPUT_SIZE) -> None:
        import timm  # heavy
        import torch  # heavy

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.input_size = input_size
        # The pretrained checkpoint is trained at 518 px; dynamic_img_size
        # interpolates the position embeddings so 84 px works and is far
        # cheaper on CPU (6x6 patches). Torso crops are about 34x44 px, so
        # 84 px keeps their detail and fits the CPU time budget.
        self.model = (
            timm.create_model(
                DINO_MODEL,
                pretrained=True,
                num_classes=0,
                img_size=input_size,
                dynamic_img_size=True,
            )
            .to(device)
            .eval()
        )
        self.mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

    def encode(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, DINO_DIM), dtype=np.float32)
        outputs = []
        with self.torch.no_grad():
            for start in range(0, len(crops), self.batch_size):
                batch = crops[start : start + self.batch_size]
                stacked = np.stack([_square_pad(c, self.input_size) for c in batch])[..., ::-1]
                rgb = stacked.astype(np.float32) / 255.0
                rgb = (rgb - self.mean) / self.std
                tensor = self.torch.from_numpy(np.ascontiguousarray(rgb.transpose(0, 3, 1, 2)))
                outputs.append(self.model(tensor.to(self.device)).cpu().numpy())
                del batch, stacked, rgb, tensor
        return np.concatenate(outputs, axis=0)


def feature_cache_config(min_frames: int, use_dino: bool, device: str = "cpu") -> dict:
    """Everything that changes the cached features besides the video rows."""
    return {
        "min_frames": int(min_frames),
        "use_dino": bool(use_dino),
        "crops": {
            "meanbgr": "whole_person_box",
            "hsvhist": "torso",
            "dino": "torso",
            "torso_rows": list(teams.TORSO_ROWS),
            "torso_cols": list(teams.TORSO_COLS),
        },
        "hsv_bins": list(HSV_BINS),
        "dino_model": DINO_MODEL if use_dino else None,
        "dino_input_size": DINO_INPUT_SIZE if use_dino else None,
        "device": device if use_dino else None,
    }


def extract_view(
    view: str,
    root: str | Path | None = None,
    min_frames: int = 8,
    use_dino: bool = True,
    device: str = "cpu",
    force: bool = False,
) -> dict:
    """Compute and cache per-crop and per-track features for one view."""
    out = io.outputs_dir(root)
    cache = out / f"features_{view}.npz"
    meta_path = out / f"features_{view}.json"
    expected = feature_cache_config(min_frames, use_dino, device)
    if cache.exists() and meta_path.exists() and not force:
        cached_meta = io.load_json(meta_path)
        has_dino = "dino" in cached_meta.get("available", [])
        if cached_meta.get("cache_config") == expected and (not use_dino or has_dino):
            return cached_meta

    detections = io.load_json(out / f"detections_{view}.json")
    rows = detections["rows"]
    tracks = track_mod.filter_tracks(track_mod.build_tracks(rows), min_frames)
    kept_ids = {int(t["id"]) for t in tracks}
    rows = [r for r in rows if int(r["track"]) in kept_ids]
    rows.sort(key=lambda r: (int(r["frame"]), int(r["track"])))

    video = io.video_path(view, root)
    by_frame: dict[int, list[tuple[int, list[float]]]] = {}
    for index, row in enumerate(rows):
        by_frame.setdefault(int(row["frame"]), []).append((index, row["box"]))
    torso_crops: list[np.ndarray | None] = [None] * len(rows)
    whole_crops: list[np.ndarray | None] = [None] * len(rows)
    for frame_index, frame in io.iter_frames(video):
        items = by_frame.get(frame_index)
        if not items:
            continue
        for index, box in items:
            torso_crops[index] = teams.crop_box(frame, box, torso=True)
            whole_crops[index] = teams.crop_box(frame, box, torso=False)

    sizes = [(c.shape[0], c.shape[1]) for c in torso_crops if c is not None and c.size]
    torso_usable = [c if c is not None and c.size else np.zeros((2, 2, 3), np.uint8) for c in torso_crops]
    whole_usable = [c if c is not None and c.size else np.zeros((2, 2, 3), np.uint8) for c in whole_crops]

    # meanbgr follows the original rule: the mean colour of the whole person box.
    meanbgr = np.asarray([feat_meanbgr(c) for c in whole_usable], dtype=np.float32)
    hsvhist = np.asarray([feat_hsvhist(c) for c in torso_usable], dtype=np.float32)

    dino = None
    dino_error = None
    if use_dino:
        try:
            encoder = DinoEncoder(device=device)
            dino = encoder.encode(torso_usable).astype(np.float32)
        except Exception as exc:  # pragma: no cover - depends on network or torch
            dino_error = f"{type(exc).__name__}: {exc}"

    track_ids = np.asarray([int(r["track"]) for r in rows], dtype=np.int64)
    frames = np.asarray([int(r["frame"]) for r in rows], dtype=np.int64)
    boxes = np.asarray([r["box"] for r in rows], dtype=np.float32).reshape(-1, 4)

    payload = {
        "tracks": track_ids,
        "frames": frames,
        "boxes": boxes,
        "meanbgr": meanbgr,
        "hsvhist": hsvhist,
    }
    if dino is not None and dino.shape[0] == len(rows):
        payload["dino"] = dino

    np.savez_compressed(cache, **payload)

    meta = {
        "view": view,
        "video": io.relative_to_root(video, root),
        "rows": int(len(rows)),
        "tracks": int(len(kept_ids)),
        "min_frames": int(min_frames),
        "cache_config": expected,
        "crop_rule": {
            "meanbgr": "whole person box (original method)",
            "hsvhist": "torso crop",
            "dino": "torso crop",
            "team_clustering": "torso crop",
        },
        "crop_height_px_median": float(np.median([h for h, _ in sizes])) if sizes else 0.0,
        "crop_width_px_median": float(np.median([w for _, w in sizes])) if sizes else 0.0,
        "feature_dims": {
            "meanbgr": int(meanbgr.shape[1]),
            "hsvhist": int(hsvhist.shape[1]),
            "dino": int(dino.shape[1]) if dino is not None else None,
        },
        "dino_model": DINO_MODEL if dino is not None else None,
        "dino_error": dino_error,
        "available": [name for name in FEATURE_TYPES if name in payload],
    }
    io.save_json(meta_path, meta)
    return meta


def load_view(view: str, root: str | Path | None = None) -> dict:
    out = io.outputs_dir(root)
    data = dict(np.load(out / f"features_{view}.npz"))
    data["meta"] = io.load_json(out / f"features_{view}.json")
    return data


def l2_normalise(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def track_level(
    data: dict,
    feature: str,
    min_frames: int = 8,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Median per-track feature, L2-normalised. Returns (ids, matrix, frames)."""
    if feature not in data:
        raise KeyError(f"Feature '{feature}' is not cached for view {data['meta']['view']}")
    rows = np.asarray(data[feature], dtype=float)
    track_ids = np.asarray(data["tracks"], dtype=int)
    frames = np.asarray(data["frames"], dtype=int)
    ids: list[int] = []
    vectors: list[np.ndarray] = []
    median_frame: list[float] = []
    for track_id in sorted(set(track_ids.tolist())):
        mask = track_ids == track_id
        if int(mask.sum()) < min_frames:
            continue
        ids.append(int(track_id))
        vectors.append(np.median(rows[mask], axis=0))
        median_frame.append(float(np.median(frames[mask])))
    matrix = l2_normalise(np.asarray(vectors, dtype=float)) if vectors else np.zeros((0, rows.shape[1]))
    return ids, matrix, np.asarray(median_frame, dtype=float)


def split_track_level(
    data: dict,
    feature: str,
    min_frames: int = 8,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Early-half and late-half median features for every long enough track."""
    rows = np.asarray(data[feature], dtype=float)
    track_ids = np.asarray(data["tracks"], dtype=int)
    frames = np.asarray(data["frames"], dtype=int)
    early: list[np.ndarray] = []
    late: list[np.ndarray] = []
    ids: list[int] = []
    for track_id in sorted(set(track_ids.tolist())):
        mask = track_ids == track_id
        if int(mask.sum()) < min_frames:
            continue
        order = np.argsort(frames[mask])
        selected = rows[mask][order]
        half = selected.shape[0] // 2
        if half < 1:
            continue
        ids.append(int(track_id))
        early.append(np.median(selected[:half], axis=0))
        late.append(np.median(selected[half:], axis=0))
    return (
        ids,
        l2_normalise(np.asarray(early, dtype=float)) if early else np.zeros((0, rows.shape[1])),
        l2_normalise(np.asarray(late, dtype=float)) if late else np.zeros((0, rows.shape[1])),
    )
