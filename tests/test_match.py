import numpy as np

from crossview import match


def unit_features(n, dim=8, seed=0):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(n, dim))
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def test_assignment_recovers_known_permutation_under_noise():
    features = unit_features(5, seed=1)
    permutation = np.array([2, 0, 4, 1, 3])
    noisy = features + np.random.default_rng(2).normal(scale=0.01, size=features.shape)
    noisy /= np.linalg.norm(noisy, axis=1, keepdims=True)

    gallery = noisy[permutation]
    cost = match.cost_matrix(features, gallery)
    allowed = np.ones_like(cost, dtype=bool)
    result = match.assign_one_to_one(cost, allowed, max_cost=0.35)

    # gallery[j] is query permutation[j], so query i belongs to gallery column
    # argsort(permutation)[i].
    inverse = np.argsort(permutation)
    assert result["pairs"] == {i: int(inverse[i]) for i in range(5)}
    assert result["unmatched_a"] == []


def test_team_gate_forbids_cross_team_pairs():
    query = [10, 11, 12]
    gallery = [20, 21, 22]
    teams_query = {10: 0, 11: 0, 12: 1}
    teams_gallery = {20: 0, 21: 1, 22: 1}

    allowed = match.team_gate(query, teams_query, gallery, teams_gallery, gate=True)

    assert allowed.shape == (3, 3)
    assert allowed[0].tolist() == [True, False, False]
    assert allowed[1].tolist() == [True, False, False]
    assert allowed[2].tolist() == [False, True, True]

    ungated = match.team_gate(query, teams_query, gallery, teams_gallery, gate=False)
    assert ungated.all()


def test_assignment_respects_team_gate():
    features = unit_features(4, seed=3)
    cost = match.cost_matrix(features, features)
    query = [0, 1, 2, 3]
    teams_query = {0: 0, 1: 0, 2: 1, 3: 1}
    teams_gallery = {0: 1, 1: 1, 2: 0, 3: 0}

    allowed = match.team_gate(query, teams_query, query, teams_gallery, gate=True)
    result = match.assign_one_to_one(cost, allowed, max_cost=0.5)

    for left, right in result["pairs"].items():
        assert teams_query[query[left]] == teams_gallery[query[right]]


def test_one_to_one_never_shares_a_partner():
    query = np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    gallery = np.asarray([[1.0, 0.0], [0.9, 0.1], [0.95, 0.05]])
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    cost = match.cost_matrix(query, gallery)
    allowed = np.ones_like(cost, dtype=bool)

    new = match.assign_one_to_one(cost, allowed, max_cost=0.5)
    greedy = match.greedy_assign(1.0 - cost, allowed)

    assert len(new["pairs"]) == 3
    assert len(set(new["pairs"].values())) == 3
    assert len(greedy["pairs"]) == 3
    assert len(set(greedy["pairs"].values())) == 1


def test_max_cost_leaves_tracks_unmatched():
    cost = np.full((3, 2), 1.5)
    allowed = np.ones_like(cost, dtype=bool)

    result = match.assign_one_to_one(cost, allowed, max_cost=0.35)

    assert result["pairs"] == {}
    assert result["unmatched_a"] == [0, 1, 2]
    assert result["unmatched_b"] == [0, 1]


def test_empty_cost_matrix_is_safe():
    result = match.assign_one_to_one(np.zeros((0, 0)), np.zeros((0, 0), dtype=bool), 0.3)
    assert result == {"pairs": {}, "unmatched_a": [], "unmatched_b": []}


def test_row_with_no_allowed_partner_does_not_raise():
    cost = np.asarray([[0.1, 0.2], [0.05, 0.4]])
    allowed = np.asarray([[False, False], [True, True]])

    result = match.assign_one_to_one(cost, allowed, max_cost=0.5)

    assert result["pairs"] == {1: 0}
    assert result["unmatched_a"] == [0]
    assert result["unmatched_b"] == [1]


def test_more_queries_than_gallery_tracks():
    cost = np.zeros((5, 2))
    allowed = np.ones_like(cost, dtype=bool)

    result = match.assign_one_to_one(cost, allowed, max_cost=0.5)

    assert len(result["pairs"]) == 2
    assert len(set(result["pairs"].values())) == 2
    assert len(result["unmatched_a"]) == 3
    assert result["unmatched_b"] == []


def test_gate_forbids_everything_returns_empty():
    cost = np.zeros((3, 3))
    allowed = np.zeros((3, 3), dtype=bool)

    result = match.assign_one_to_one(cost, allowed, max_cost=1.0)

    assert result["pairs"] == {}
    assert result["unmatched_a"] == [0, 1, 2]
    assert result["unmatched_b"] == [0, 1, 2]


def test_resolve_feature_prefers_dino_then_falls_back():
    assert match.resolve_feature(["meanbgr", "hsvhist", "dino"], "auto") == "dino"
    assert match.resolve_feature(["meanbgr", "hsvhist"], "auto") == "hsvhist"
    assert match.resolve_feature(["meanbgr"], "auto") == "meanbgr"
    assert match.resolve_feature(["hsvhist"], "hsvhist") == "hsvhist"


def test_assignment_stats_report_margins():
    query = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    gallery = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    cost = match.cost_matrix(query, gallery)
    allowed = np.ones_like(cost, dtype=bool)
    result = match.assign_one_to_one(cost, allowed, max_cost=0.4)

    stats = match.assignment_stats(cost, allowed, result, [1, 2], [3, 4, 5])

    assert stats["pairs"] == 2
    assert stats["one_to_one"] is True
    assert stats["similarity_min"] > 0.99
    assert stats["margin_median"] > 0.0
