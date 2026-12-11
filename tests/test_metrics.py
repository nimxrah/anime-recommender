import math

import pytest

import metrics as M


def test_perfect_list():
    rec, rel = [1, 2, 3], {1, 2, 3}
    assert M.precision_at_k(rec, rel, 3) == 1
    assert M.recall_at_k(rec, rel, 3) == 1
    assert M.ndcg_at_k(rec, rel, 3) == pytest.approx(1)
    assert M.average_precision_at_k(rec, rel, 3) == pytest.approx(1)


def test_no_hits():
    rec, rel = [1, 2, 3], {9}
    for f in (M.precision_at_k, M.recall_at_k, M.ndcg_at_k, M.average_precision_at_k, M.hit_rate_at_k):
        assert f(rec, rel, 3) == 0


def test_precision_and_recall_values():
    rec, rel = [1, 2, 3, 4], {2, 4, 9, 10}
    assert M.precision_at_k(rec, rel, 4) == 0.5
    assert M.recall_at_k(rec, rel, 4) == 0.5
    assert M.hit_rate_at_k(rec, rel, 1) == 0


def test_ndcg_rewards_early_hits():
    assert M.ndcg_at_k([1, 9, 9], {1}, 3) > M.ndcg_at_k([9, 9, 1], {1}, 3)
    assert M.ndcg_at_k([9, 1], {1}, 2) == pytest.approx(1 / math.log2(3))


def test_average_precision():
    # hits at ranks 1 and 3 -> (1/1 + 2/3) / 2
    assert M.average_precision_at_k([1, 9, 2], {1, 2}, 3) == pytest.approx((1 + 2 / 3) / 2)


def test_empty_relevant_is_safe():
    assert M.recall_at_k([1], set(), 1) == 0
    assert M.ndcg_at_k([1], set(), 1) == 0
    assert M.average_precision_at_k([1], set(), 1) == 0


def test_diversity():
    genres = [{"A"}, {"A"}, {"B"}]
    assert M.diversity([0, 1], genres) == 0          # identical genres
    assert M.diversity([0, 2], genres) == 1          # nothing in common
    assert M.diversity([0], genres) == 0             # a single item has no pairs


def test_novelty_prefers_rare_items():
    share = [0.5, 0.01]
    assert M.novelty([1], share) > M.novelty([0], share)
    assert M.novelty([0], share) == pytest.approx(1.0)


def test_coverage():
    assert M.coverage([1, 2, 2, 3], 10) == 0.3
    assert M.coverage([], 0) == 0
