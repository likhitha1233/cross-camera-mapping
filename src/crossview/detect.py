"""Person detection with tracking (YOLOv8 + ByteTrack).

Heavy imports stay inside the functions so that tests and CI never load torch.
Outputs are cached in ``outputs/`` and reused only when EVERY detector setting
matches the cache key. A mismatch recomputes the cache.
"""

from __future__ import annotations

from importlib import metadata
from pathlib import Path

from . import io

DEFAULT_WEIGHTS = "yolov8s.pt"
PERSON_CLASS = 0
# Detector post-filter, chosen by looking at annotated frames (not at matching
# scores): distant players are about 35-45 px tall, while the smallest people in
# the stands are about 20-25 px tall and mostly landscape is wider than tall.
MIN_BOX_HEIGHT_PX = 30.0
MIN_ASPECT = 1.2
MIN_GRASS_FRACTION = 0.4

# Every field that changes the detection output. The cache is valid only when
# all of them match.
CACHE_KEYS = (
    "weights",
    "conf",
    "imgsz",
    "device",
    "classes",
    "tracker",
    "min_box_height_px",
    "min_aspect",
    "min_grass_fraction",
)


def _grass_fraction(frame, box: list[float]) -> float:
    """Fraction of grass-coloured pixels in the strip just below a person box.

    Players stand on the pitch, so the pixels under their feet are green.
    Stewards and spectators behind the advertising boards are not. This single
    cue removed most crowd detections in a quick visual check; a box whose
    strip falls outside the frame is kept.
    """
    import numpy as np

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
    box_h = max(1, y2 - y1)
    strip_top = min(height, y2)
    strip_bottom = min(height, y2 + max(3, int(0.5 * box_h)))
    left = max(0, x1)
    right = min(width, x2)
    if strip_bottom - strip_top < 3 or right - left < 3:
        return 1.0
    strip = frame[strip_top:strip_bottom, left:right]
    import cv2

    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    green = (
        (hsv[..., 0] >= 35)
        & (hsv[..., 0] <= 95)
        & (hsv[..., 1] >= 35)
        & (hsv[..., 2] >= 35)
    )
    return float(np.mean(green))


def _versions() -> dict:
    versions = {}
    for dist in ("torch", "torchvision", "ultralytics", "timm", "numpy", "scipy", "scikit-learn", "opencv-python-headless"):
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[dist] = None
    return versions


def cache_matches(cached: dict, config: dict) -> bool:
    """True only when every detector setting in ``CACHE_KEYS`` is equal."""
    old = cached.get("config", {})
    for key in CACHE_KEYS:
        if old.get(key) != config.get(key):
            return False
    return True


def run_view(
    view: str,
    root: str | Path | None = None,
    weights: str | None = None,
    conf: float = 0.25,
    imgsz: int = 1920,
    device: str = "cpu",
    tracker: str = "bytetrack.yaml",
    min_box_height: float = MIN_BOX_HEIGHT_PX,
    min_aspect: float = MIN_ASPECT,
    min_grass_fraction: float = MIN_GRASS_FRACTION,
    force: bool = False,
) -> dict:
    """Detect and track people in one clip; cache the rows as JSON."""
    out = io.outputs_dir(root)
    cache = out / f"detections_{view}.json"
    video = io.video_path(view, root)
    meta = io.video_meta(video)
    weights = weights or DEFAULT_WEIGHTS
    config = {
        "weights": weights,
        "conf": float(conf),
        "imgsz": int(imgsz),
        "device": device,
        "classes": [PERSON_CLASS],
        "tracker": tracker,
        "min_box_height_px": float(min_box_height),
        "min_aspect": float(min_aspect),
        "min_grass_fraction": float(min_grass_fraction),
        "detector": "ultralytics YOLOv8 (COCO 'person')",
    }

    if cache.exists() and not force:
        cached = io.load_json(cache)
        if cache_matches(cached, config):
            return cached

    from ultralytics import YOLO  # heavy

    model = YOLO(weights)
    rows: list[dict] = []
    filtered_size = 0
    filtered_grass = 0
    seen_frames = 0
    for index, result in enumerate(
        model.track(
            source=str(video),
            stream=True,
            persist=True,
            classes=[PERSON_CLASS],
            conf=float(conf),
            imgsz=int(imgsz),
            device=device,
            tracker=tracker,
            verbose=False,
            save=False,
        )
    ):
        seen_frames = index + 1
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
        for det_index, (box, score) in enumerate(zip(xyxy, confs)):
            width = float(box[2] - box[0])
            height = float(box[3] - box[1])
            if height < min_box_height or height < min_aspect * width:
                filtered_size += 1
                continue
            if _grass_fraction(result.orig_img, box) < min_grass_fraction:
                filtered_grass += 1
                continue
            track_id = int(ids[det_index]) if ids is not None else -1
            rows.append(
                {
                    "frame": int(index),
                    "det_index": int(det_index),
                    "track": track_id,
                    "box": [float(v) for v in box],
                    "conf": float(score),
                }
            )

    payload = {
        "view": view,
        "video": io.relative_to_root(video, root),
        "meta": meta,
        "frames_processed": int(seen_frames),
        "detections_filtered_size": int(filtered_size),
        "detections_filtered_grass": int(filtered_grass),
        "config": config,
        "versions": _versions(),
        "rows": rows,
    }
    io.save_json(cache, payload)
    return payload


def run(
    root: str | Path | None = None,
    weights: str | None = None,
    conf: float = 0.25,
    imgsz: int = 1920,
    device: str = "cpu",
    tracker: str = "bytetrack.yaml",
    min_box_height: float = MIN_BOX_HEIGHT_PX,
    min_aspect: float = MIN_ASPECT,
    min_grass_fraction: float = MIN_GRASS_FRACTION,
    force: bool = False,
    views: tuple[str, ...] = io.VIEWS,
) -> dict:
    summary = {
        "config": {
            "weights": weights or DEFAULT_WEIGHTS,
            "conf": float(conf),
            "imgsz": int(imgsz),
            "device": device,
            "tracker": tracker,
            "min_box_height_px": float(min_box_height),
            "min_aspect": float(min_aspect),
            "min_grass_fraction": float(min_grass_fraction),
        },
        "views": {},
    }
    for view in views:
        payload = run_view(
            view,
            root,
            weights=weights,
            conf=conf,
            imgsz=imgsz,
            device=device,
            tracker=tracker,
            min_box_height=min_box_height,
            min_aspect=min_aspect,
            min_grass_fraction=min_grass_fraction,
            force=force,
        )
        rows = payload["rows"]
        summary["views"][view] = {
            "video": payload["video"],
            "frames_processed": payload.get("frames_processed", payload["meta"]["frames"]),
            "fps": payload["meta"]["fps"],
            "rows": len(rows),
            "tracks_seen": len({int(r["track"]) for r in rows if int(r["track"]) >= 0}),
            "frames_with_detections": len({int(r["frame"]) for r in rows}),
        }
        summary["versions"] = payload.get("versions", {})
    io.save_json(io.reports_dir(root) / "detection.json", summary)
    return summary
