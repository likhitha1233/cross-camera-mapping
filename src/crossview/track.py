"""Group frame detections into tracks and describe them."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def build_tracks(rows: list[dict]) -> list[dict]:
    """Group detection rows by track id.

    Rows are the records written by ``crossview.detect``. Rows without a track
    id (``track < 0``) are ignored: they were never long enough for ByteTrack to
    confirm them, so they carry no temporal information.
    """
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        track_id = int(row.get("track", -1))
        if track_id < 0:
            continue
        grouped[track_id].append(row)

    tracks = []
    for track_id, items in grouped.items():
        items.sort(key=lambda r: int(r["frame"]))
        tracks.append(
            {
                "id": int(track_id),
                "frames": [int(r["frame"]) for r in items],
                "boxes": [[float(v) for v in r["box"]] for r in items],
                "confs": [float(r["conf"]) for r in items],
            }
        )
    tracks.sort(key=lambda t: t["id"])
    return tracks


def track_lengths(tracks: list[dict]) -> np.ndarray:
    return np.asarray([len(t["frames"]) for t in tracks], dtype=int)


def filter_tracks(tracks: list[dict], min_frames: int) -> list[dict]:
    return [t for t in tracks if len(t["frames"]) >= min_frames]


def track_boxes(tracks: list[dict]) -> np.ndarray:
    """All boxes of all tracks, shape (N, 4)."""
    boxes = [box for track in tracks for box in track["boxes"]]
    if not boxes:
        return np.zeros((0, 4), dtype=float)
    return np.asarray(boxes, dtype=float)


def track_summary(tracks: list[dict], frames: int, min_frames: int = 8) -> dict:
    """Length statistics for one view."""
    lengths = track_lengths(tracks)
    boxes = track_boxes(tracks)
    boxes = boxes.reshape(-1, 4) if boxes.size else np.zeros((0, 4))
    if boxes.size:
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        areas = widths * heights
    else:
        areas = np.zeros(0)

    summary = {
        "frames": int(frames),
        "detections": int(lengths.sum()) if lengths.size else 0,
        "tracks": int(lengths.size),
        "tracks_at_least_min_frames": int((lengths >= min_frames).sum()) if lengths.size else 0,
        "min_frames_used": int(min_frames),
        "track_length_min": int(lengths.min()) if lengths.size else 0,
        "track_length_median": float(np.median(lengths)) if lengths.size else 0.0,
        "track_length_max": int(lengths.max()) if lengths.size else 0,
        "detections_per_frame_mean": float(lengths.sum() / frames) if frames else 0.0,
        "detections_per_frame_max": 0,
        "box_area_px_median": float(np.median(areas)) if areas.size else 0.0,
        "box_height_px_median": float(np.median(heights)) if boxes.size else 0.0,
    }
    per_frame: dict[int, int] = defaultdict(int)
    for track in tracks:
        for frame in track["frames"]:
            per_frame[int(frame)] += 1
    summary["detections_per_frame_max"] = int(max(per_frame.values())) if per_frame else 0
    summary["frames_without_detections"] = int(frames - len(per_frame))
    return summary
