"""Rendering: annotated samples, contact sheets, side-by-side video, demo GIF."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import features, io, teams

PALETTE = [
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (52, 147, 26),
    (187, 212, 0),
    (168, 153, 44),
    (255, 194, 0),
    (255, 155, 66),
    (255, 112, 66),
    (216, 38, 208),
    (204, 0, 142),
    (192, 0, 60),
    (165, 0, 30),
    (140, 0, 140),
    (110, 30, 190),
]


def _colour(index: int) -> tuple[int, int, int]:
    return PALETTE[index % len(PALETTE)]


def _draw(frame: np.ndarray, box, label: str, colour, thickness: int = 2) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)
    if label:
        size = 0.45
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
        top = max(0, y1 - th - 4)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 4, top + th + 4), colour, -1)
        cv2.putText(frame, label, (x1 + 2, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 1, cv2.LINE_AA)


def annotate_sample_frames(view: str, root: str | Path | None = None, count: int = 4) -> list[str]:
    """Write a few frames with track ids drawn, for a human to look at."""
    out = io.outputs_dir(root) / "annotated"
    out.mkdir(parents=True, exist_ok=True)
    detections = io.load_json(io.outputs_dir(root) / f"detections_{view}.json")
    by_frame: dict[int, list[dict]] = {}
    for row in detections["rows"]:
        by_frame.setdefault(int(row["frame"]), []).append(row)
    frames_with = sorted(by_frame)
    if not frames_with:
        return []
    picks = [frames_with[round(i * (len(frames_with) - 1) / max(1, count - 1))] for i in range(count)]
    wanted = set(picks)
    written = []
    for index, frame in io.iter_frames(io.video_path(view, root)):
        if index not in wanted:
            continue
        for row in by_frame[index]:
            track_id = int(row["track"])
            label = f"id {track_id}" if track_id >= 0 else "no id"
            _draw(frame, row["box"], label, _colour(max(0, track_id)), 2)
        cv2.putText(
            frame,
            f"{view} frame {index}  detections {len(by_frame[index])}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        path = out / f"{view}_frame{index:04d}.jpg"
        cv2.imwrite(str(path), frame)
        written.append(io.relative_to_root(path, root))
        if index == max(picks):
            break
        wanted.discard(index)
    return written


def _medoid_rows(data: dict, min_frames: int) -> dict[int, int]:
    """Row index of the crop closest to each track's median HSV histogram."""
    rows = features.l2_normalise(np.asarray(data["hsvhist"], dtype=float))
    track_ids = np.asarray(data["tracks"], dtype=int)
    picked: dict[int, int] = {}
    for track_id in sorted(set(track_ids.tolist())):
        mask = np.flatnonzero(track_ids == track_id)
        if mask.size < min_frames:
            continue
        median = np.median(rows[mask], axis=0)
        norm = np.linalg.norm(median)
        if norm > 0:
            median = median / norm
        picked[int(track_id)] = int(mask[int(np.argmax(rows[mask] @ median))])
    return picked


def medoid_crops(
    view: str,
    root: str | Path | None = None,
    min_frames: int = 8,
    torso: bool = True,
) -> dict[int, np.ndarray]:
    """One representative crop image per track (torso by default)."""
    data = features.load_view(view, root)
    picked = _medoid_rows(data, min_frames)
    wanted: dict[int, tuple[int, list[float]]] = {}
    for track_id, row in picked.items():
        wanted[int(data["frames"][row])] = (track_id, [float(v) for v in data["boxes"][row]])
    crops: dict[int, np.ndarray] = {}
    remaining = set(wanted)
    if not remaining:
        return crops
    last = max(remaining)
    for index, frame in io.iter_frames(io.video_path(view, root)):
        item = wanted.get(index)
        if item is not None:
            track_id, box = item
            crops[track_id] = teams.crop_box(frame, box, torso=torso).copy()
            remaining.discard(index)
        if index >= last or not remaining:
            break
    return crops


def _write_sheet(items: list[tuple[str, np.ndarray]], destination: Path, cell: int, cols: int) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not items:
        cv2.imwrite(str(destination), np.zeros((cell, cell, 3), dtype=np.uint8))
        return destination
    cols = max(1, min(cols, len(items)))
    rows = int(np.ceil(len(items) / cols))
    sheet = np.full((rows * (cell + 22), cols * cell, 3), 32, dtype=np.uint8)
    for index, (label, crop) in enumerate(items):
        row = index // cols
        col = index % cols
        tile = np.full((cell, cell, 3), 48, dtype=np.uint8)
        if crop is not None and crop.size:
            scale = min(cell / crop.shape[1], cell / crop.shape[0])
            width = max(1, int(crop.shape[1] * scale))
            height = max(1, int(crop.shape[0] * scale))
            resized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_NEAREST)
            top = (cell - height) // 2
            left = (cell - width) // 2
            tile[top : top + height, left : left + width] = resized
        top_y = row * (cell + 22)
        left_x = col * cell
        sheet[top_y : top_y + cell, left_x : left_x + cell] = tile
        cv2.putText(
            sheet,
            label,
            (left_x + 4, top_y + cell + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(destination), sheet)
    return destination


def contact_sheet(
    view: str,
    root: str | Path | None = None,
    min_frames: int = 8,
    cell: int = 112,
    cols: int = 8,
    destination: str | Path | None = None,
) -> Path:
    """Grid of every track's representative crop, labelled with its track id."""
    crops = medoid_crops(view, root, min_frames, torso=True)
    out = Path(destination) if destination else io.outputs_dir(root) / f"labelsheet_{view}.jpg"
    items = [(f"id {track_id}", crop) for track_id, crop in sorted(crops.items())]
    return _write_sheet(items, out, cell, cols)


def labelsheet(root: str | Path | None = None, min_frames: int = 8, cell: int = 112, cols: int = 8) -> dict:
    written = {}
    for view in io.VIEWS:
        full = contact_sheet(view, root, min_frames, cell, cols)
        small = io.docs_assets_dir(root) / f"labelsheet_{view}.jpg"
        image = cv2.imread(str(full))
        if image is not None:
            height, width = image.shape[:2]
            scale = min(1.0, 1100 / width)
            cv2.imwrite(str(small), cv2.resize(image, (int(width * scale), int(height * scale))))
        written[view] = io.relative_to_root(full, root)
    return written


def cluster_sheets(root: str | Path | None = None, min_frames: int = 8, cell: int = 112, cols: int = 8) -> dict:
    """Contact sheet per team cluster, with tracks from BOTH views side by side.

    Used to check that a cluster id means the same kit colour in both views.
    """
    payload = io.load_json(io.outputs_dir(root) / "teams.json")
    labels = {
        view: {int(k): int(v) for k, v in payload["views"].get(view, {}).get("labels", {}).items()}
        for view in io.VIEWS
    }
    crops = {view: medoid_crops(view, root, min_frames, torso=True) for view in io.VIEWS}
    clusters = sorted({c for per_view in labels.values() for c in per_view.values()})
    written = {}
    for cluster in clusters:
        items: list[tuple[str, np.ndarray]] = []
        for view in io.VIEWS:
            prefix = "B" if view == "broadcast" else "T"
            for track_id in sorted(t for t, c in labels[view].items() if c == cluster):
                crop = crops[view].get(track_id)
                if crop is not None:
                    items.append((f"{prefix} {track_id}", crop))
        path = io.outputs_dir(root) / f"cluster_sheet_{cluster}.jpg"
        _write_sheet(items, path, cell, cols)
        written[f"cluster_{cluster}"] = io.relative_to_root(path, root)
    return written


def _team_colours(teams_payload: dict, view: str) -> dict[int, int]:
    return {int(k): int(v) for k, v in teams_payload["views"].get(view, {}).get("labels", {}).items()}


def render_side_by_side(
    root: str | Path | None = None,
    size: tuple[int, int] = (960, 540),
    write_gif: bool = True,
) -> dict:
    """Render both views side by side with shared ids and colours."""
    out = io.outputs_dir(root)
    matches = io.load_json(out / "matches.json")
    teams_payload = io.load_json(out / "teams.json")
    teams_a = _team_colours(teams_payload, "broadcast")
    teams_b = _team_colours(teams_payload, "tacticam")

    pair_by_query = {int(k): int(v) for k, v in matches["new"]["pairs"].items()}
    shared: dict[int, int] = {}
    for index, (query_id, gallery_id) in enumerate(sorted(pair_by_query.items(), key=lambda kv: kv[1])):
        shared[query_id] = index
        shared[gallery_id] = index

    detections = {view: io.load_json(out / f"detections_{view}.json") for view in io.VIEWS}
    rows_by_frame = {}
    for view, payload in detections.items():
        per_frame: dict[int, list[dict]] = {}
        for row in payload["rows"]:
            per_frame.setdefault(int(row["frame"]), []).append(row)
        rows_by_frame[view] = per_frame

    video_a = io.video_path("broadcast", root)
    video_b = io.video_path("tacticam", root)
    meta_a = io.video_meta(video_a)
    meta_b = io.video_meta(video_b)
    fps = float(meta_a["fps"] or meta_b["fps"] or 25.0)
    frames_a = meta_a["frames"]
    frames_b = meta_b["frames"]
    total = max(frames_a, frames_b)

    target = out / "side_by_side.mp4"
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size[0] * 2, size[1]))
    if not writer.isOpened():
        raise RuntimeError("Cannot open a VideoWriter for outputs/side_by_side.mp4")

    cap_a = cv2.VideoCapture(str(video_a))
    cap_b = cv2.VideoCapture(str(video_b))
    last_a = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    last_b = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    try:
        for index in range(total):
            ok_a, frame_a = cap_a.read()
            ok_b, frame_b = cap_b.read()
            if ok_a:
                last_a = cv2.resize(frame_a, size)
            if ok_b:
                last_b = cv2.resize(frame_b, size)
            canvas = np.hstack([last_a, last_b]).copy()
            sources = {
                "broadcast": (0, meta_a, teams_a),
                "tacticam": (size[0], meta_b, teams_b),
            }
            for view, (offset, meta_view, labels) in sources.items():
                rows = rows_by_frame[view].get(index, [])
                for row in rows:
                    track_id = int(row["track"])
                    if track_id < 0:
                        continue
                    scale_x = size[0] / max(1, meta_view["width"])
                    scale_y = size[1] / max(1, meta_view["height"])
                    box = [row["box"][0] * scale_x + offset, row["box"][1] * scale_y,
                           row["box"][2] * scale_x + offset, row["box"][3] * scale_y]
                    if track_id in shared:
                        colour = _colour(shared[track_id])
                        label = f"P{shared[track_id] + 1}"
                    else:
                        colour = (170, 170, 170)
                        label = f"team{labels.get(track_id, '?')}"
                    _draw(canvas, box, label, colour, 2)
            cv2.putText(canvas, f"frame {index}", (12, size[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            writer.write(canvas)
    finally:
        cap_a.release()
        cap_b.release()
        writer.release()

    result = {"video": io.relative_to_root(target, root), "frames": int(total), "fps": fps, "size": [size[0] * 2, size[1]]}
    if write_gif:
        gif = io.docs_assets_dir(root) / "demo.gif"
        result["gif"] = io.relative_to_root(make_gif(target, gif, fps), root)
        result["gif_bytes"] = int(gif.stat().st_size)
    io.save_json(out / "render.json", result)
    return result


def make_gif(video: str | Path, destination: str | Path, fps: float = 25.0, max_bytes: int = io.GIF_MAX_BYTES) -> Path:
    """Make a small looping GIF, shrinking until it fits the byte budget."""
    from PIL import Image

    capture = cv2.VideoCapture(str(video))
    width = 480
    step = max(1, int(round(fps / 8.0)))
    frames = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            height = int(frame.shape[0] * width / frame.shape[1])
            small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        index += 1
    capture.release()
    while frames:
        duration = int(1000 * step / max(fps, 1.0))
        frames[0].save(
            str(destination),
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=0,
            optimize=True,
        )
        if Path(destination).stat().st_size <= max_bytes or len(frames) <= 6:
            break
        frames = frames[::2] if len(frames) > 30 else frames[:-1]
    return Path(destination)
