"""
engine.py - the recommendation engine. No Streamlit in here, so it can be tested and evaluated on its own.

What it does
    * loads the catalog, the "story" embeddings and the "fans" neighbour lists made by build_data.py
    * finds anime similar to one anime        -> Engine.similar
    * recommends from many liked / disliked   -> Engine.taste
    * ranks anime for a text query            -> Engine.search
    * explains a recommendation               -> Engine.explain
    * looks up titles safely                  -> Engine.resolve_title*, Engine.did_you_mean

How a score is built (see README, "Recommendation methodology")
    score = (1 - alpha) * story_similarity + alpha * fan_similarity - gems * 0.4 * popularity
    then: hide rare anime, apply filters, keep one anime per show, take the best k.
"""
import difflib
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from recs import explain, franchise_ids, pick_top, popularity_norm, taste_scores

MIN_POP = 5                  # anime liked by fewer than 5 sampled users are never recommended
MIN_POP_FOR_SEARCH = 10      # same idea for text searches, a bit stricter
TEXT_COLUMNS = ["Name", "English", "Genres", "Type", "Studios", "Premiered", "Source", "synopsis"]


def load_encoder():
    """
    Returns a function that turns a list of sentences into unit-length vectors (same model as the catalog).
    Order: (1) sentence-transformers using only files already on this computer (from build_data.py) - no
    internet needed, exactly the catalog's numbers; (2) the lighter fastembed, which downloads the model
    (this is what the online app uses); (3) sentence-transformers with a download.
    """
    os.environ.setdefault("USE_TF", "0")                 # skip TensorFlow: it is not needed and can clash
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        return lambda texts: model.encode(texts, normalize_embeddings=True)
    except Exception:
        pass
    try:
        from fastembed import TextEmbedding
        model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
        return lambda texts: np.array(list(model.embed(texts)), dtype=np.float32)
    except Exception:
        pass
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return lambda texts: model.encode(texts, normalize_embeddings=True)


@dataclass(frozen=True)
class Settings:
    """The knobs a user can turn."""
    alpha: float = 0.7           # 0 = story only, 1 = fans only
    gems: float = 0.2            # 0 = leave popular anime alone, 1 = push them down
    hide_sequels: bool = True    # one anime per show (hides other seasons, movies, OVAs)


def _plain(text):
    """Lower case letters and digits only, so 'Steins Gate' and 'Steins;Gate' look the same."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


class Engine:
    def __init__(self, df, emb, cf_idx, cf_sim, popularity):
        self.df = df
        self.emb = emb
        self.cf_idx = cf_idx
        self.cf_sim = cf_sim
        self.popularity = popularity
        self.n = len(df)

        self.names = df["Name"].tolist()
        self.english = df["English"].tolist()
        self.labels = [e or n for e, n in zip(self.english, self.names)]
        self.row_of = {int(m): i for i, m in enumerate(df["MAL_ID"])}      # MAL id -> row number
        self.franchise = franchise_ids(self.names)                          # same show -> same number
        self.genre_sets = [{g.strip() for g in s.split(",") if g.strip()} for s in df["Genres"]]
        self.pop_norm = popularity_norm(popularity)

        self.name_keys = {}                                                 # lower-case title -> row
        for i in range(self.n):
            self.name_keys.setdefault(self.names[i].lower(), i)
            if self.english[i]:
                self.name_keys.setdefault(self.english[i].lower(), i)
        self.plain_keys = {}
        for key, i in self.name_keys.items():
            self.plain_keys.setdefault(_plain(key), i)
        self.picker_names = sorted(set(self.labels))

    @classmethod
    def from_files(cls, catalog_file, emb_file, cf_file):
        df = pd.read_csv(catalog_file)
        for col in TEXT_COLUMNS:
            df[col] = df[col].fillna("").astype(str)
        emb = np.load(emb_file).astype(np.float32)
        cf = np.load(cf_file)
        return cls(df, emb, cf["cf_idx"], cf["cf_sim"].astype(np.float32), cf["popularity"])

    # ------------------------------------------------------------ finding titles
    def resolve_title_strict(self, title):
        """Only confident matches: exact, same apart from punctuation, or a very close spelling."""
        t = title.strip().lower()
        if len(t) < 3 or not _plain(t):
            return None
        if t in self.name_keys:
            return self.name_keys[t]
        if _plain(t) in self.plain_keys:
            return self.plain_keys[_plain(t)]
        close = difflib.get_close_matches(t, list(self.name_keys), n=1, cutoff=0.88)
        return self.name_keys[close[0]] if close else None

    def resolve_title(self, title):
        """Forgiving lookup for typed input: exact, then 'contains', then fuzzy."""
        t = title.strip().lower()
        if not t or not _plain(t):                   # no letters or digits (e.g. "!!!"): nothing to match
            return None
        if t in self.name_keys:
            return self.name_keys[t]
        if _plain(t) and _plain(t) in self.plain_keys:
            return self.plain_keys[_plain(t)]
        contains = [i for k, i in self.name_keys.items() if t in k]
        if contains:
            return max(contains, key=lambda i: self.popularity[i])
        close = difflib.get_close_matches(t, list(self.name_keys), n=1, cutoff=0.6)
        return self.name_keys[close[0]] if close else None

    def resolve_title_tool(self, title):
        """For the chat AI's tools: confident matches only, never a loose guess."""
        found = self.resolve_title_strict(title)
        if found is not None:
            return found
        t = title.strip().lower()
        if len(t) >= 5:
            contains = [i for k, i in self.name_keys.items() if t in k]
            if contains:
                return max(contains, key=lambda i: self.popularity[i])
        return None

    def did_you_mean(self, title, n=3):
        """Up to n catalog titles that look a bit like the text (to show, never to pick silently)."""
        names = []
        for c in difflib.get_close_matches(title.strip().lower(), list(self.name_keys), n=n * 3, cutoff=0.5):
            if self.labels[self.name_keys[c]] not in names:
                names.append(self.labels[self.name_keys[c]])
        return names[:n]

    def search_titles(self, query, limit=40):
        """
        Titles for a type-ahead box, best first: exact, starts with, contains (each tier: most popular first).
        Empty query -> the most popular titles. Streamlit's own box matches loosely and in alphabetical order,
        which buries the title you typed, so we rank here.
        """
        q = _plain(query or "")
        order = sorted(range(self.n), key=lambda i: -self.popularity[i])
        if not q:
            picks = order
        else:
            tiers = {0: [], 1: [], 2: []}
            for i in order:
                keys = {_plain(self.names[i]), _plain(self.english[i])} - {""}
                if q in keys:
                    tiers[0].append(i)
                elif any(k.startswith(q) for k in keys):
                    tiers[1].append(i)
                elif any(q in k for k in keys):
                    tiers[2].append(i)
            picks = tiers[0] + tiers[1] + tiers[2]
        out = []
        for i in picks:
            if self.labels[i] not in out:
                out.append(self.labels[i])
            if len(out) >= limit:
                break
        return out

    def low_data(self, idx):
        """True if the anime has (almost) no ratings, e.g. an announced or very new entry: only story matches work."""
        return bool(self.popularity[idx] < MIN_POP)

    # ------------------------------------------------------------ filters
    def filter_mask(self, genres=None, max_episodes=None, min_episodes=None, min_score=None, anime_type=None):
        """True for the anime that pass the filters (episodes, score, type, genres)."""
        mask = np.ones(self.n, dtype=bool)
        if isinstance(genres, str):
            genres = [genres]
        for g in genres or []:
            mask &= self.df["Genres"].str.contains(g, case=False, regex=False).to_numpy()
        if max_episodes:
            mask &= (self.df["Episodes"] <= max_episodes).to_numpy()
        if min_episodes:
            mask &= (self.df["Episodes"] >= min_episodes).to_numpy()
        if min_score:
            mask &= (self.df["Score"] >= min_score).to_numpy()
        if anime_type:
            mask &= (self.df["Type"].str.lower() == str(anime_type).lower()).to_numpy()
        return mask

    # ------------------------------------------------------------ ranking
    def finish(self, score, k, settings, banned=(), exclude=(), mask=None):
        """Last step for every ranking: popularity adjustment, hide rare anime, filters, one per show, top k."""
        score = score - settings.gems * 0.4 * self.pop_norm
        score = np.where(self.popularity < MIN_POP, -np.inf, score)
        if mask is not None:
            score = np.where(mask, score, -np.inf)
        return pick_top(score, k, self.franchise, banned=banned if settings.hide_sequels else (),
                        one_per_franchise=settings.hide_sequels, exclude=exclude)

    def similar(self, idx, k, settings, exclude=(), mask=None):
        """The k anime most like anime number idx, as [(row, score), ...]."""
        story = self.emb @ self.emb[idx]
        fans = np.zeros(self.n, dtype=np.float32)
        fans[self.cf_idx[idx]] = self.cf_sim[idx]
        if fans.max() > 0:
            fans = fans / fans.max()
        score = (1 - settings.alpha) * story + settings.alpha * fans
        return self.finish(score, k, settings, banned=[self.franchise[idx]], exclude=[idx, *exclude], mask=mask)

    def taste(self, likes, dislikes, k, settings, mask=None):
        """Recommendations from several liked (and optionally disliked) anime."""
        if not len(likes):
            return []                                                   # nothing to learn from
        score = taste_scores(self.emb, self.cf_idx, self.cf_sim, likes, dislikes, settings.alpha)
        banned = [self.franchise[i] for i in list(likes) + list(dislikes)]
        return self.finish(score, k, settings, banned=banned, exclude=list(likes) + list(dislikes), mask=mask)

    def search(self, query_vec, k, settings, mask=None):
        """
        Anime whose story is closest to a text query (query_vec = its embedding).
        With query_vec=None the anime are ranked by their MyAnimeList score instead.
        """
        ok = self.popularity >= MIN_POP_FOR_SEARCH
        if mask is not None:
            ok = ok & mask
        if query_vec is not None:
            scores = self.emb @ query_vec
        else:
            scores = self.df["Score"].fillna(0).to_numpy() / 10.0
        scores = np.where(ok, scores, -np.inf)
        return pick_top(scores, k, self.franchise, one_per_franchise=settings.hide_sequels)

    # ------------------------------------------------------------ explaining
    def explain(self, j, likes, alpha):
        """(row of the liked anime it comes from, one-line reason) for recommendation j."""
        return explain(j, likes, self.emb, self.cf_idx, self.cf_sim, self.genre_sets, self.labels, alpha)