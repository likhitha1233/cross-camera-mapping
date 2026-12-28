"""Detection statistics and team clustering for both views."""

from __future__ import annotations

from pathlib import Path

from . import io, teams, track as track_mod


def cluster(root: str | Path | None = None, k: int = 3, seed: int = 0, min_frames: int = 8) -> dict:
    """Cluster the tracks of both views jointly, in one shared label space."""
    descriptors_by_view = {}
    for view in io.VIEWS:
        detections = io.load_json(io.outputs_dir(root) / f"detections_{view}.json")
        tracks = track_mod.build_tracks(detections["rows"])
        video = io.video_path(view, root)
        descriptors_by_view[view] = teams.descriptor_for_tracks(str(video), tracks, stride=2)
    result = teams.cluster_tracks_joint(descriptors_by_view, k=k, seed=seed)
    payload: dict = {
        "k": int(k),
        "seed": int(seed),
        "min_frames": int(min_frames),
        "joint": True,
        "label_space": "one k-means over the track descriptors of both views",
        "joint_silhouette": result.get("joint_silhouette"),
        "views": result["views"],
    }
    io.save_json(io.outputs_dir(root) / "teams.json", payload)
    return payload


def stats(root: str | Path | None = None, min_frames: int = 8) -> dict:
    """Detection statistics per view, merged with team cluster sizes."""
    out = io.outputs_dir(root)
    team_payload = io.load_json(out / "teams.json")
    payload: dict = {
        "min_frames": int(min_frames),
        "k_teams": team_payload.get("k"),
        "seed": team_payload.get("seed"),
        "team_clustering": "joint k-means over both views" if team_payload.get("joint") else "per view",
        "joint_silhouette": team_payload.get("joint_silhouette"),
        "views": {},
    }
    for view in io.VIEWS:
        detections = io.load_json(out / f"detections_{view}.json")
        tracks = track_mod.build_tracks(detections["rows"])
        summary = track_mod.track_summary(tracks, detections["meta"]["frames"], min_frames=min_frames)
        summary["video"] = detections["video"]
        summary["fps"] = detections["meta"]["fps"]
        summary["width"] = detections["meta"]["width"]
        summary["height"] = detections["meta"]["height"]
        summary["frames_processed"] = detections.get("frames_processed", detections["meta"]["frames"])
        summary["detector"] = detections["config"]
        team_view = team_payload["views"].get(view, {})
        summary["team_cluster_sizes"] = team_view.get("sizes", [])
        summary["team_silhouette"] = team_view.get("silhouette")
        payload["views"][view] = summary
    io.save_json(io.reports_dir(root) / "detection_stats.json", payload)
    return payload
