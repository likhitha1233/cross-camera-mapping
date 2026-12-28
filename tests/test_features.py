import numpy as np

from crossview import features


def solid(bgr, size=(32, 16)):
    image = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    image[:, :] = bgr
    return image


def test_meanbgr_returns_scaled_bgr():
    vector = features.feat_meanbgr(solid((255, 0, 0)))

    assert vector.shape == (3,)
    assert np.allclose(vector, [1.0, 0.0, 0.0])


def test_hsvhist_shape_and_normalisation():
    histogram = features.feat_hsvhist(solid((255, 0, 0)))

    assert histogram.shape == (128,)
    assert abs(histogram.sum() - 1.0) < 1e-9


def test_hsvhist_separates_red_and_blue():
    red = features.feat_hsvhist(solid((255, 0, 0)))
    blue = features.feat_hsvhist(solid((0, 0, 255)))

    assert np.abs(red - blue).sum() > 1.0


def test_empty_crop_is_safe():
    empty = np.zeros((0, 0, 3), dtype=np.uint8)

    assert features.feat_meanbgr(empty).shape == (3,)
    assert features.feat_hsvhist(empty).shape == (128,)
    assert not features.feat_meanbgr(empty).any()


def test_l2_normalise_rows():
    matrix = np.asarray([[3.0, 4.0], [0.0, 0.0]])
    normalised = features.l2_normalise(matrix)

    assert abs(np.linalg.norm(normalised[0]) - 1.0) < 1e-9
    assert np.isfinite(normalised).all()


def synthetic_view():
    rows = np.asarray(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.5],
        ],
        dtype=np.float32,
    )
    return {
        "tracks": np.asarray([7, 7, 7, 8, 8, 8, 9]),
        "frames": np.asarray([0, 2, 4, 1, 3, 5, 6]),
        "meanbgr": rows,
        "meta": {"view": "tacticam"},
    }


def test_track_level_uses_median_and_drops_short_tracks():
    ids, matrix, frames = features.track_level(synthetic_view(), "meanbgr", min_frames=3)

    assert ids == [7, 8]
    assert matrix.shape == (2, 2)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)
    assert frames.tolist() == [2.0, 3.0]


def test_split_track_level_returns_early_and_late():
    ids, early, late = features.split_track_level(synthetic_view(), "meanbgr", min_frames=3)

    assert ids == [7, 8]
    assert early.shape == late.shape == (2, 2)
    assert np.allclose(early, late)


def test_missing_feature_raises():
    try:
        features.track_level(synthetic_view(), "dino", min_frames=1)
    except KeyError:
        return
    raise AssertionError("expected KeyError")
