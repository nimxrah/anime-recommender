"""Shared test setup: a small made-up catalog (no real data or internet needed)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from engine import Engine  # noqa: E402

NAMES = ["Death Note", "Death Note: Rewrite", "Steins;Gate", "Steins;Gate 0", "Shingeki no Kyojin",
         "Shingeki no Kyojin Season 2", "Cowboy Bebop", "Haikyuu!!", "Haikyuu!! Second Season",
         "Gregory Horror Show", "Code Geass: Hangyaku no Lelouch", "Code Geass: Hangyaku no Lelouch R2"] + \
        [f"Title {chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(48)]


@pytest.fixture(scope="session")
def engine():
    rng = np.random.default_rng(1)
    n = len(NAMES)
    genres = ["Mystery", "Drama", "Action", "Comedy", "Sci-Fi", "Horror"]
    df = pd.DataFrame({
        "MAL_ID": np.arange(1000, 1000 + n), "Name": NAMES,
        "English": ["Death Note" if x == "Death Note" else "" for x in NAMES],
        "Score": rng.uniform(5, 9, n).round(2),
        "Genres": [", ".join(rng.choice(genres, 2, replace=False)) for _ in NAMES],
        "Type": "TV", "Episodes": rng.integers(1, 30, n).astype(float), "Premiered": "", "Studios": "S",
        "Source": "Manga", "synopsis": "A story."})
    emb = rng.normal(size=(n, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    k = 6
    cf_idx = np.array([rng.choice([j for j in range(n) if j != i], k, replace=False) for i in range(n)],
                      dtype=np.int32)
    cf_sim = np.sort(rng.uniform(0.1, 0.6, (n, k)), axis=1)[:, ::-1].astype(np.float32)
    pop = rng.integers(8, 500, n).astype(np.int32)
    return Engine(df, emb, cf_idx, cf_sim, pop)
