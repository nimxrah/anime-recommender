"""
Ranking metrics used by evaluate.py. Plain functions on plain lists, so they are easy to test (tests/test_metrics.py).

recommended : list of item numbers, best first
relevant    : set of item numbers the user really liked (and we hid)
"""
import math

import numpy as np


def precision_at_k(recommended, relevant, k):
    """Share of the top-k that were relevant."""
    top = recommended[:k]
    return sum(1 for i in top if i in relevant) / k if k else 0.0


def recall_at_k(recommended, relevant, k):
    """Share of the relevant items that appear in the top-k."""
    if not relevant:
        return 0.0
    return sum(1 for i in recommended[:k] if i in relevant) / len(relevant)


def hit_rate_at_k(recommended, relevant, k):
    """1 if at least one relevant item is in the top-k, else 0."""
    return 1.0 if any(i in relevant for i in recommended[:k]) else 0.0


def ndcg_at_k(recommended, relevant, k):
    """Like precision, but a hit near the top counts more (1 / log2(rank+1))."""
    dcg = sum(1.0 / math.log2(r + 2) for r, i in enumerate(recommended[:k]) if i in relevant)
    ideal = sum(1.0 / math.log2(r + 2) for r in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def average_precision_at_k(recommended, relevant, k):
    """Average of precision at each hit's rank (rewards putting hits early)."""
    hits, total = 0, 0.0
    for r, i in enumerate(recommended[:k]):
        if i in relevant:
            hits += 1
            total += hits / (r + 1)
    denom = min(len(relevant), k)
    return total / denom if denom else 0.0


def diversity(recommended, genre_sets):
    """Average genre difference between pairs in the list (1 - Jaccard). 0 = all alike, 1 = nothing in common."""
    items = list(recommended)
    dists = []
    for a in range(len(items)):
        for b in range(a + 1, len(items)):
            ga, gb = genre_sets[items[a]], genre_sets[items[b]]
            union = len(ga | gb)
            dists.append(1 - (len(ga & gb) / union if union else 1.0))
    return float(np.mean(dists)) if dists else 0.0


def novelty(recommended, popularity_share):
    """Average surprise of the list: -log2(share of users who liked each item). Higher = less mainstream."""
    if not len(recommended):
        return 0.0
    return float(np.mean([-math.log2(max(popularity_share[i], 1e-12)) for i in recommended]))


def coverage(all_recommended, catalog_size):
    """Share of the catalog that was recommended to at least one user."""
    return len(set(all_recommended)) / catalog_size if catalog_size else 0.0
