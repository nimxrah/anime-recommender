"""
How good are the recommendations?   Run after build_data.py:   python evaluate.py

Protocol (offline, "leave some out"):
  1. Take real users who were NOT used to learn the fan similarity (user_id % 3 == 1).
  2. For each user: pick 5 anime they liked (rating >= 7) as the SEEDS. Everything else they liked is
     the hidden answer key.
  3. Give each method the 5 seeds and ask for the top K. Compare with the answer key.
Methods: Random, Most popular, Story only, Fans only, Hybrid (several mixes) and the APP DEFAULT,
which is the exact code the website runs (taste_scores + hidden-gems + one anime per show).

Metrics: Precision, Recall, NDCG, MAP, HitRate (accuracy) | Coverage, Diversity, Novelty (beyond accuracy)
         | Latency (ms per recommendation list).
Writes evaluation_results.json and evaluation_results.md. Options: --users 2000 --k 10 --seed 0
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

import metrics as M
from common import (CATALOG_FILE, CF_FILE, EMB_FILE, MAX_POSITIVES_PER_USER, MIN_RATINGS_PER_ANIME,
                    read_positive_pairs, to_rows)
from engine import Engine, Settings
from recs import taste_scores

N_SEEDS = 5


def top_k(scores, exclude, k):
    scores = scores.copy()
    scores[list(exclude)] = -np.inf
    top = np.argpartition(-scores, k)[:k]
    return [int(i) for i in top[np.argsort(-scores[top])]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=2000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    K = args.k

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    eng = Engine.from_files(CATALOG_FILE, EMB_FILE, CF_FILE)
    n, pop = eng.n, eng.popularity
    pop_share = pop / pop.sum()
    eligible = pop >= MIN_RATINGS_PER_ANIME           # the items the fan model knows about

    print("Reading test users' ratings (a few minutes)...")
    users, anime_ids = read_positive_pairs(remainder=1)
    ok, rows = to_rows(anime_ids, eng.df)
    users, rows = users[ok], rows[ok]
    keep = eligible[rows]
    groups = pd.DataFrame({"u": users[keep], "r": rows[keep]}).groupby("u")["r"].agg(list)
    groups = groups[groups.map(len).between(N_SEEDS + 10, MAX_POSITIVES_PER_USER)]
    sample = groups.sample(min(args.users, len(groups)), random_state=args.seed)
    print(f"Testing on {len(sample)} users, K={K}.")

    rng = np.random.default_rng(args.seed)
    app_cfg = Settings(alpha=0.7, gems=0.2, hide_sequels=True)

    def hybrid(alpha):
        return lambda seeds: top_k(taste_scores(eng.emb, eng.cf_idx, eng.cf_sim, list(seeds), [], alpha),
                                   seeds, K)

    methods = {
        "Random": lambda seeds: [int(i) for i in rng.choice(np.flatnonzero(eligible), K, replace=False)],
        "Most popular": lambda seeds: top_k(pop.astype(np.float32), seeds, K),
        "Story only (alpha=0)": hybrid(0.0),
        "Fans only (alpha=1)": hybrid(1.0),
        "Hybrid alpha=0.3": hybrid(0.3),
        "Hybrid alpha=0.5": hybrid(0.5),
        "Hybrid alpha=0.7": hybrid(0.7),
        "Hybrid alpha=0.85": hybrid(0.85),
        "0.7 + one per show (gems 0)": lambda seeds: [i for i, _ in eng.taste(list(seeds), [], K, Settings(0.7, 0.0, True))],
        "0.7 + one per show + gems 0.2 (APP DEFAULT)": lambda seeds: [i for i, _ in eng.taste(list(seeds), [], K, app_cfg)],
        "0.7 + one per show + gems 0.5": lambda seeds: [i for i, _ in eng.taste(list(seeds), [], K, Settings(0.7, 0.5, True))],
        "0.7 + one per show + gems 1.0": lambda seeds: [i for i, _ in eng.taste(list(seeds), [], K, Settings(0.7, 1.0, True))],
    }
    acc = {m: {"precision": [], "recall": [], "ndcg": [], "map": [], "hit": [], "diversity": [],
               "novelty": [], "latency_ms": [], "all": []} for m in methods}

    for liked in sample:
        liked = rng.permutation(np.array(liked))
        seeds, relevant = liked[:N_SEEDS], set(int(i) for i in liked[N_SEEDS:])
        for name, fn in methods.items():
            t0 = time.perf_counter()
            rec = fn(seeds)
            dt = (time.perf_counter() - t0) * 1000
            a = acc[name]
            a["precision"].append(M.precision_at_k(rec, relevant, K))
            a["recall"].append(M.recall_at_k(rec, relevant, K))
            a["ndcg"].append(M.ndcg_at_k(rec, relevant, K))
            a["map"].append(M.average_precision_at_k(rec, relevant, K))
            a["hit"].append(M.hit_rate_at_k(rec, relevant, K))
            a["diversity"].append(M.diversity(rec, eng.genre_sets))
            a["novelty"].append(M.novelty(rec, pop_share))
            a["latency_ms"].append(dt)
            a["all"].extend(rec)

    results = {}
    for name, a in acc.items():
        results[name] = {
            f"Precision@{K}": float(np.mean(a["precision"])), f"Recall@{K}": float(np.mean(a["recall"])),
            f"NDCG@{K}": float(np.mean(a["ndcg"])), f"MAP@{K}": float(np.mean(a["map"])),
            f"HitRate@{K}": float(np.mean(a["hit"])),
            "Coverage": M.coverage(a["all"], n),
            "Diversity": float(np.mean(a["diversity"])), "Novelty": float(np.mean(a["novelty"])),
            "Latency ms": float(np.mean(a["latency_ms"]))}
    meta = {"users": len(sample), "k": K, "seeds_per_user": N_SEEDS, "random_seed": args.seed,
            "catalog_items_known_to_fan_model": int(eligible.sum())}
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2)

    cols = list(next(iter(results.values())))
    lines = [f"# Evaluation results", "",
             f"{meta['users']} held-out users, {N_SEEDS} liked anime shown as seeds, everything else they liked "
             f"is the answer key, K = {K}. Coverage = share of the {n} catalog anime that was recommended to "
             "at least one test user. Diversity = average genre difference inside a list. "
             "Novelty = average -log2(popularity share), higher means less mainstream.", "",
             "| Method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.3f}" if c != "Latency ms" else f"{r[c]:.2f}"
                                                  for c in cols) + " |")
    open("evaluation_results.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nSaved evaluation_results.json and evaluation_results.md")


if __name__ == "__main__":
    main()