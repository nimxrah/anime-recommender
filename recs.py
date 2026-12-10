"""
Helper functions for the recommender. No Streamlit in here, so they can be tested on their own.

  franchise_key / franchise_ids : group "Season 2", "Movie", "OVA" with the original show
  pick_top                      : take the best k, with at most one anime per franchise
  popularity_norm               : 0 (rare) .. 1 (most popular), used by the "hidden gems" slider
  taste_scores                  : score every anime against a list of liked / disliked anime
  explain                       : which liked anime a recommendation comes from, and why
"""
import re

import numpy as np

# pieces of a title that only mean "another season / movie / special of the same show"
_DROP = [
    r"\(.*?\)",
    r"\b(second|third|fourth|fifth) season\b",
    r"\b\d+(st|nd|rd|th) season\b",
    r"\bseason \d+\b",
    r"\bfinal season\b",
    r"\bpart \d+\b",
    r"\bs\d+$",
    r"\b(ova|oad|ona|specials?|movie|film|recap|tv)\b.*$",
    r"\bthe movie\b.*$",
    r"\b(ii|iii|iv|vi|v)$",
    r"\br2$",
    r"\b\d+$",
]


def franchise_key(name):
    """'Shingeki no Kyojin Season 2' -> 'shingeki no kyojin'; 'Haikyuu!!: To the Top' -> 'haikyuu!!'."""
    s = str(name).lower().strip()
    s = s.split(": ")[0]                        # keep what comes before "<colon><space>"
    base = s
    for _ in range(3):
        for pat in _DROP:
            s = re.sub(pat, "", s)
        s = re.sub(r"\s+", " ", s).strip(" -:~.")
    return s or base


def franchise_ids(names):
    """One whole number per anime; anime of the same franchise share the same number."""
    seen = {}
    ids = np.zeros(len(names), dtype=np.int32)
    for n, name in enumerate(names):
        ids[n] = seen.setdefault(franchise_key(name), len(seen))
    return ids


def popularity_norm(popularity):
    p = np.asarray(popularity, dtype=np.float32)
    return np.log1p(p) / max(float(np.log1p(p.max())), 1e-9)


def pick_top(score, k, fid, banned=(), one_per_franchise=True, exclude=()):
    """
    Best k rows by score, as [(row, score), ...], best first.
      banned            : franchise numbers that may not appear at all
      one_per_franchise : keep only the best anime of each franchise
      exclude           : rows that may not appear
    Rows scored -inf are never returned.
    """
    s = np.array(score, dtype=np.float32, copy=True)
    if len(exclude):
        s[list(exclude)] = -np.inf
    if len(banned):
        s[np.isin(fid, list(banned))] = -np.inf
    out, used = [], set()
    for i in np.argsort(-s):
        if not np.isfinite(s[i]):
            break
        f = int(fid[i])
        if one_per_franchise and f in used:
            continue
        used.add(f)
        out.append((int(i), float(s[i])))
        if len(out) == k:
            break
    return out


def taste_scores(emb, cf_idx, cf_sim, likes, dislikes, alpha):
    """
    Score of every anime for someone who liked `likes` and disliked `dislikes` (lists of row numbers).
      story part : closeness to the average "meaning" of the liked anime
      fans part  : how strongly fans of the liked anime also liked this one (best = 1)
      dislikes   : a gentle push down for anime close to the disliked ones
    """
    n = emb.shape[0]
    v = emb[likes].mean(axis=0)
    v = v / (np.linalg.norm(v) + 1e-9)
    story = emb @ v

    fans = np.zeros(n, dtype=np.float32)
    for i in likes:
        fans[cf_idx[i]] += cf_sim[i]
    if fans.max() > 0:
        fans = fans / fans.max()

    score = (1 - alpha) * story + alpha * fans

    if len(dislikes):
        dv = emb[dislikes].mean(axis=0)
        dv = dv / (np.linalg.norm(dv) + 1e-9)
        d_story = np.clip(emb @ dv - 0.3, 0, None) / 0.7       # only clearly similar anime count
        d_fans = np.zeros(n, dtype=np.float32)
        for i in dislikes:
            d_fans[cf_idx[i]] += cf_sim[i]
        if d_fans.max() > 0:
            d_fans = d_fans / d_fans.max()
        score = score - 0.6 * ((1 - alpha) * d_story + alpha * d_fans)
    return score


def explain(j, likes, emb, cf_idx, cf_sim, genre_sets, labels, alpha):
    """
    For recommendation j: which liked anime is it closest to, and a one-line reason.
    Returns (row_of_that_liked_anime, text).
    """
    best, best_c, best_fan = likes[0], -1e9, False
    for i in likes:
        story = float(emb[j] @ emb[i])
        hit = np.where(cf_idx[i] == j)[0]
        fan = float(cf_sim[i][hit[0]] / max(float(cf_sim[i].max()), 1e-9)) if len(hit) else 0.0
        c = (1 - alpha) * story + alpha * fan
        if c > best_c:
            best, best_c, best_fan = i, c, fan > 0
    shared = sorted(genre_sets[j] & genre_sets[best])
    bits = []
    if shared:
        bits.append("shares " + ", ".join(shared[:3]))
    if best_fan:
        bits.append("fans of it also liked this")
    text = f"Like {labels[best]}" + (": " + "; ".join(bits) if bits else "")
    return best, text
