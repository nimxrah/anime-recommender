"""
Shared settings and helpers used by build_data.py, evaluate.py and app.py.
"""
import numpy as np
import pandas as pd

# ---- settings for the "people who liked this also liked" part ----
KEEP_EVERY_NTH_USER = 3        # similarity is learned from users with user_id % 3 == 0
                               # evaluate.py tests on users with user_id % 3 == 1 (different people)
POSITIVE_RATING = 7            # a rating of 7 or more counts as "liked it"
MIN_POSITIVES_PER_USER = 5     # ignore users who liked fewer than this
MAX_POSITIVES_PER_USER = 500   # ignore extreme "watched everything" users (they add noise and slow things down)
MIN_RATINGS_PER_ANIME = 50     # anime liked by fewer people than this get no fan-based neighbours
CF_NEIGHBOURS = 40             # how many fan-based neighbours to save per anime

# ---- files made by build_data.py ----
CATALOG_FILE = "catalog.csv"
EMB_FILE = "embeddings_v2.npy"
CF_FILE = "cf_data.npz"


def load_raw_catalog():
    """Read anime.csv + anime_with_synopsis.csv into one clean table (one row per anime)."""
    a = pd.read_csv("anime.csv")
    s = pd.read_csv("anime_with_synopsis.csv")[["MAL_ID", "sypnopsis"]]   # (sic) the dataset spells it this way
    df = a.merge(s, on="MAL_ID", how="left").drop_duplicates("MAL_ID").reset_index(drop=True)
    df = df.rename(columns={"English name": "English", "sypnopsis": "synopsis"})

    keep = ["MAL_ID", "Name", "English", "Score", "Genres", "Type", "Episodes",
            "Premiered", "Studios", "Source", "synopsis"]
    df = df[keep].copy()

    # "Unknown" appears in the data instead of real values
    df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
    df["Episodes"] = pd.to_numeric(df["Episodes"], errors="coerce")
    for col in ["Name", "English", "Genres", "Type", "Premiered", "Studios", "Source", "synopsis"]:
        df[col] = df[col].fillna("").astype(str).replace("Unknown", "")
    return df


def read_positive_pairs(remainder):
    """
    Read rating_complete.csv in pieces (it is huge) and keep only the 'liked it' ratings
    from users whose user_id % KEEP_EVERY_NTH_USER == remainder.
    Returns two arrays: user ids and anime ids.
    """
    users, items = [], []
    reader = pd.read_csv(
        "rating_complete.csv",
        usecols=["user_id", "anime_id", "rating"],
        dtype={"user_id": "int32", "anime_id": "int32", "rating": "int8"},
        chunksize=2_000_000,
    )
    for n, chunk in enumerate(reader):
        keep = (chunk["user_id"] % KEEP_EVERY_NTH_USER == remainder) & (chunk["rating"] >= POSITIVE_RATING)
        users.append(chunk.loc[keep, "user_id"].to_numpy())
        items.append(chunk.loc[keep, "anime_id"].to_numpy())
        if n % 5 == 0:
            print(f"  ...read about {(n + 1) * 2} million rows")
    return np.concatenate(users), np.concatenate(items)


def to_rows(anime_ids, df):
    """
    Turn MAL anime ids into row numbers of our catalog table.
    Returns (ok, rows): 'ok' marks which ids exist in the catalog, 'rows' are their row numbers.
    """
    lookup = pd.Series(np.arange(len(df)), index=df["MAL_ID"].to_numpy())
    rows = lookup.reindex(anime_ids).to_numpy()
    ok = ~np.isnan(rows)
    return ok, rows[ok].astype(np.int64)
