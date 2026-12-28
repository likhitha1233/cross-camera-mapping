import numpy as np

from crossview import metrics


def test_ranking_arrays_perfect_ranking():
    similarity = np.eye(3)
    arrays = metrics.ranking_arrays(similarity, np.arange(3))

    assert arrays["hit1"].all()
    assert arrays["hit5"].all()
    assert np.allclose(arrays["rr"], 1.0)
    assert arrays["rank"].tolist() == [0, 0, 0]


def test_ranking_arrays_known_failure_positions():
    similarity = np.asarray(
        [
            [0.95, 0.90, 0.20, 0.30],  # true column 1 is ranked second -> rr 1/2
            [0.90, 0.10, 0.20, 0.30],  # true column 0 is ranked first
            [0.90, 0.80, 0.70, 0.60],  # true column 3 is ranked last -> rr 1/4
        ]
    )
    arrays = metrics.ranking_arrays(similarity, np.asarray([1, 0, 3]))

    assert arrays["rank"].tolist() == [1, 0, 3]
    assert np.allclose(arrays["rr"], [1 / 2, 1.0, 1 / 4])
    assert arrays["hit1"].tolist() == [False, True, False]
    assert arrays["hit5"].all()


def test_ranking_arrays_disallowed_true_pair_counts_as_miss():
    similarity = np.asarray([[1.0, 0.9, 0.0]])
    allowed = np.asarray([[False, False, True]])
    arrays = metrics.ranking_arrays(similarity, np.asarray([0]), allowed)

    assert arrays["rank"].tolist() == [3]
    assert arrays["rr"].tolist() == [0.0]
    assert arrays["hit1"].tolist() == [False]


def test_bootstrap_ci_is_degenerate_for_constant_values():
    values = np.ones(10)
    low, high = metrics.bootstrap_ci(values, resamples=100, seed=0)

    assert low == high == 1.0


def test_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    values = rng.integers(0, 2, size=200)
    low, high = metrics.bootstrap_ci(values, resamples=500, seed=1)

    assert low <= values.mean() <= high
    assert low < high


def test_summarise_reports_random_baseline():
    arrays = metrics.ranking_arrays(np.eye(5), np.arange(5))
    summary = metrics.summarise(arrays, resamples=50, seed=0)

    assert summary["queries"] == 5
    assert summary["gallery"] == 5
    assert abs(summary["random_precision_at_1"] - 0.2) < 1e-9
    assert summary["precision_at_1"] == 1.0
    assert summary["precision_at_1_ci95"] == [1.0, 1.0]


def test_random_rank_of_chance():
    assert abs(metrics.random_rank_of_chance(1) - 1.0) < 1e-9
    assert abs(metrics.random_rank_of_chance(2) - 0.75) < 1e-9
    assert metrics.random_rank_of_chance(0) == 0.0
