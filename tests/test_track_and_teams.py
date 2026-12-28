import numpy as np

from crossview import teams, track


def test_build_tracks_groups_and_ignores_untracked_rows():
    rows = [
        {"frame": 1, "track": 4, "box": [0, 0, 10, 40], "conf": 0.9},
        {"frame": 0, "track": 4, "box": [0, 0, 10, 40], "conf": 0.8},
        {"frame": 2, "track": -1, "box": [5, 5, 15, 45], "conf": 0.2},
        {"frame": 2, "track": 9, "box": [1, 1, 11, 41], "conf": 0.7},
    ]

    tracks = track.build_tracks(rows)

    assert [t["id"] for t in tracks] == [4, 9]
    assert tracks[0]["frames"] == [0, 1]
    assert tracks[1]["frames"] == [2]


def test_track_summary_counts():
    tracks = [
        {"id": 1, "frames": [0, 1, 2, 3], "boxes": [[0, 0, 10, 40]] * 4, "confs": [0.9] * 4},
        {"id": 2, "frames": [0, 1], "boxes": [[0, 0, 10, 40]] * 2, "confs": [0.9] * 2},
    ]

    summary = track.track_summary(tracks, frames=4, min_frames=3)

    assert summary["detections"] == 6
    assert summary["tracks"] == 2
    assert summary["tracks_at_least_min_frames"] == 1
    assert summary["track_length_max"] == 4
    assert summary["detections_per_frame_mean"] == 1.5
    assert summary["frames_without_detections"] == 0
    assert summary["box_height_px_median"] == 40


def test_filter_tracks():
    tracks = [{"id": 1, "frames": [0]}, {"id": 2, "frames": [0, 1, 2]}]

    assert [t["id"] for t in track.filter_tracks(tracks, 2)] == [2]


def test_torso_box_stays_inside_the_person_box():
    x1, y1, x2, y2 = teams.torso_box([100, 100, 140, 200], width=1920, height=1080)

    assert 100 <= x1 < x2 <= 140
    assert 100 <= y1 < y2 <= 200


def test_colour_descriptor_separates_red_and_blue_kits():
    red = np.zeros((40, 20, 3), dtype=np.uint8)
    red[:, :] = (0, 0, 200)
    blue = np.zeros((40, 20, 3), dtype=np.uint8)
    blue[:, :] = (200, 0, 0)

    descriptor_red = teams.colour_descriptor([red])
    descriptor_blue = teams.colour_descriptor([blue])

    assert descriptor_red.shape == (4,)
    assert np.linalg.norm(descriptor_red - descriptor_blue) > 0.5


def test_cluster_tracks_sizes_cover_all_tracks():
    descriptors = {
        1: np.asarray([1.0, 0.0, 0.2, 0.8]),
        2: np.asarray([0.9, 0.1, 0.2, 0.8]),
        3: np.asarray([-1.0, 0.0, 0.2, 0.8]),
        4: np.asarray([0.0, 1.0, 0.9, 0.2]),
        5: np.asarray([0.1, 0.9, 0.9, 0.2]),
    }

    result = teams.cluster_tracks(descriptors, k=2, seed=0)

    assert result["k_used"] == 2
    assert sum(result["sizes"]) == 5
    assert set(result["labels"]) == {1, 2, 3, 4, 5}
    assert result["silhouette"] is not None


def test_joint_clustering_uses_one_label_space_for_both_views():
    from crossview import detect

    descriptors = {
        "broadcast": {
            1: np.asarray([1.0, 0.0, 0.2, 0.8]),
            2: np.asarray([-1.0, 0.0, 0.2, 0.8]),
        },
        "tacticam": {
            11: np.asarray([0.95, 0.05, 0.2, 0.8]),
            12: np.asarray([-0.95, 0.05, 0.2, 0.8]),
        },
    }

    result = teams.cluster_tracks_joint(descriptors, k=2, seed=0)

    assert result["views"]["broadcast"]["labels"][1] == result["views"]["tacticam"]["labels"][11]
    assert result["views"]["broadcast"]["labels"][2] == result["views"]["tacticam"]["labels"][12]
    assert result["views"]["broadcast"]["labels"][1] != result["views"]["broadcast"]["labels"][2]
    assert isinstance(detect.MIN_BOX_HEIGHT_PX, float)
