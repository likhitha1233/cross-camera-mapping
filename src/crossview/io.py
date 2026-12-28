"""Paths, seeding, JSON and video helpers shared by every command."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

VIEWS: tuple[str, ...] = ("broadcast", "tacticam")
GIF_MAX_BYTES = 3 * 1024 * 1024


def project_root() -> Path:
    """Repository root, or $CROSSVIEW_ROOT when it is set."""
    env = os.environ.get("CROSSVIEW_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def root_path(root: str | Path | None = None) -> Path:
    return Path(root).expanduser().resolve() if root else project_root()


def video_path(view: str, root: str | Path | None = None) -> Path:
    """Find one input clip. The clips live at data/<view>.mp4 or <view>.mp4."""
    base = root_path(root)
    for candidate in (base / "data" / f"{view}.mp4", base / f"{view}.mp4"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No clip for view '{view}'. Expected data/{view}.mp4 or {view}.mp4 under "
        f"{base}. The clips are not redistributable; see DATA_NOTICE.md."
    )


_OUTPUTS_OVERRIDE: Path | None = None


def set_outputs_dir(path: str | Path | None) -> None:
    """Override the outputs directory for this process (``run-all --out``)."""
    global _OUTPUTS_OVERRIDE
    _OUTPUTS_OVERRIDE = Path(path).expanduser().resolve() if path else None


def outputs_dir(root: str | Path | None = None) -> Path:
    if _OUTPUTS_OVERRIDE is not None:
        _OUTPUTS_OVERRIDE.mkdir(parents=True, exist_ok=True)
        return _OUTPUTS_OVERRIDE
    path = root_path(root) / "outputs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def reports_dir(root: str | Path | None = None) -> Path:
    path = root_path(root) / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def docs_assets_dir(root: str | Path | None = None) -> Path:
    path = root_path(root) / "docs" / "assets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and (when already imported) torch."""
    random.seed(seed)
    np.random.seed(seed)
    import sys

    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    return value


def save_json(path: str | Path, payload: Any) -> Path:
    """Write JSON with rounded floats so diffs stay readable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_clean(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def video_meta(path: str | Path) -> dict:
    """Frame count, size and fps of a clip, read with OpenCV."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    meta = {
        "path": str(path),
        "fps": float(capture.get(cv2.CAP_PROP_FPS) or 0.0),
        "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
    }
    capture.release()
    return meta


def iter_frames(path: str | Path) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (index, BGR frame) for every decoded frame."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield index, frame
            index += 1
    finally:
        capture.release()


def clip_box(box: list[float] | np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """Integer, in-image (x1, y1, x2, y2) from a float box."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(x1 + 1, min(int(round(x2)), width))
    y2 = max(y1 + 1, min(int(round(y2)), height))
    return x1, y1, x2, y2


def relative_to_root(path: str | Path, root: str | Path | None = None) -> str:
    try:
        return str(Path(path).resolve().relative_to(root_path(root)))
    except ValueError:
        return str(path)
