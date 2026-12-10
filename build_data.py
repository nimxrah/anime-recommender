"""
Run this ONCE before starting the app:   python build_data.py

It makes three small files the app needs:
    catalog.csv        - clean anime table
    embeddings_v2.npy  - story/genre "meaning numbers" for every anime
    cf_data.npz        - for every anime, the 40 anime that the same fans liked

Needs in this folder: anime.csv, anime_with_synopsis.csv, rating_complete.csv
Takes roughly 5 to 20 minutes the first time. If a step is already done, it is skipped.
"""
import os

import numpy as np
from scipy import sparse

from common import (CATALOG_FILE, CF_FILE, CF_NEIGHBOURS, EMB_FILE, MAX_POSITIVES_PER_USER,
                    MIN_POSITIVES_PER_USER, MIN_RATINGS_PER_ANIME, load_raw_catalog,
                    read_positive_pairs, to_rows)


def build_catalog_and_embeddings():
    df = load_raw_catalog()
    print(f"Catalog has {len(df)} anime.")

    if os.path.exists(EMB_FILE) and os.path.exists(CATALOG_FILE) and len(np.load(EMB_FILE, mmap_mode="r")) == len(df):
        print("Embeddings already built, skipping.")
        return df

    from sentence_transformers import SentenceTransformer
    print("Building embeddings (a few minutes)...")
    text = df["Name"] + ". " + df["Genres"] + ". " + df["synopsis"]
    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = model.encode(text.tolist(), batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    np.save(EMB_FILE, emb.astype(np.float16))          # float16 = half the file size

    small = df.copy()
    small["synopsis"] = small["synopsis"].str.slice(0, 600)   # keep the saved file small
    small.to_csv(CATALOG_FILE, index=False)
    print("Saved", EMB_FILE, "and", CATALOG_FILE)
    return df


def build_fan_similarity(df):
    if os.path.exists(CF_FILE):
        print("Fan similarity already built, skipping. (Delete cf_data.npz to rebuild.)")
        return

    print("Reading ratings (this is the slow part)...")
    users, anime_ids = read_positive_pairs(remainder=0)
    ok, rows = to_rows(anime_ids, df)
    users = users[ok]
    print(f"Kept {len(rows):,} 'liked it' ratings.")

    # give each user a small number 0..n-1
    _, user_idx = np.unique(users, return_inverse=True)
    n_users = int(user_idx.max()) + 1

    # drop users with too few or far too many liked anime
    per_user = np.bincount(user_idx)
    good_user = (per_user >= MIN_POSITIVES_PER_USER) & (per_user <= MAX_POSITIVES_PER_USER)
    keep = good_user[user_idx]
    user_idx, rows = user_idx[keep], rows[keep]
    print(f"{int(good_user.sum()):,} users used.")

    n_items = len(df)
    # table: one row per user, one column per anime, 1 = liked it
    X = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (user_idx, rows)), shape=(n_users, n_items))
    X.data[:] = 1.0
    popularity = np.asarray(X.sum(axis=0)).ravel().astype(np.int32)

    # people who liked a huge number of anime count a bit less
    liked_per_user = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1)
    X = (sparse.diags((1.0 / np.sqrt(liked_per_user)).astype(np.float32)) @ X).tocsr()

    # ignore anime with very few fans
    item_ok = (popularity >= MIN_RATINGS_PER_ANIME).astype(np.float32)
    X = (X @ sparse.diags(item_ok)).tocsr()

    # scale each anime's column to length 1, so that X.T @ X gives cosine similarity
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0))).ravel()
    inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    Xn = (X @ sparse.diags(inv.astype(np.float32))).tocsr().astype(np.float32)
    XnT = Xn.T.tocsr()

    K = CF_NEIGHBOURS
    cf_idx = np.zeros((n_items, K), dtype=np.int32)
    cf_sim = np.zeros((n_items, K), dtype=np.float16)

    print("Finding fan-based neighbours for every anime...")
    step = 1000
    for start in range(0, n_items, step):
        end = min(start + step, n_items)
        block = (XnT[start:end] @ Xn).toarray()                  # similarity of these anime to all anime
        block[np.arange(end - start), np.arange(start, end)] = 0  # an anime is not its own neighbour
        top = np.argpartition(-block, K, axis=1)[:, :K]
        sims = np.take_along_axis(block, top, axis=1)
        order = np.argsort(-sims, axis=1)
        cf_idx[start:end] = np.take_along_axis(top, order, axis=1)
        cf_sim[start:end] = np.take_along_axis(sims, order, axis=1)
        print(f"  {end}/{n_items}")

    np.savez_compressed(CF_FILE, cf_idx=cf_idx, cf_sim=cf_sim, popularity=popularity)
    print("Saved", CF_FILE)


if __name__ == "__main__":
    catalog = build_catalog_and_embeddings()
    build_fan_similarity(catalog)
    print("All done. Now run:  streamlit run app.py")
