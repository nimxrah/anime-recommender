import numpy as np

from engine import Settings

DEFAULT = Settings()


def test_similar_basic_rules(engine):
    idx = engine.resolve_title("Death Note")
    res = engine.similar(idx, 8, DEFAULT)
    rows = [i for i, _ in res]
    assert 0 < len(rows) <= 8
    assert idx not in rows                                           # never recommends itself
    assert 1 not in rows                                             # "Death Note: Rewrite" is the same show
    assert len({engine.franchise[i] for i in rows}) == len(rows)     # one anime per show
    scores = [s for _, s in res]
    assert scores == sorted(scores, reverse=True)                    # best first


def test_sequels_can_be_shown(engine):
    idx = engine.resolve_title("Steins;Gate")
    rows = [i for i, _ in engine.similar(idx, 40, Settings(hide_sequels=False))]
    assert idx not in rows


def test_filters(engine):
    idx = engine.resolve_title("Cowboy Bebop")
    mask = engine.filter_mask(max_episodes=9)
    rows = [i for i, _ in engine.similar(idx, 10, DEFAULT, mask=mask)]
    assert rows and all(engine.df.at[i, "Episodes"] <= 9 for i in rows)
    assert engine.filter_mask(min_score=99).sum() == 0               # impossible filter -> empty
    assert engine.similar(idx, 10, DEFAULT, mask=engine.filter_mask(min_score=99)) == []


def test_taste_excludes_inputs_and_dislikes(engine):
    likes = [engine.resolve_title("Death Note"), engine.resolve_title("Steins;Gate")]
    dislikes = [engine.resolve_title("Cowboy Bebop")]
    rows = [i for i, _ in engine.taste(likes, dislikes, 10, DEFAULT)]
    assert rows
    assert not set(rows) & set(likes + dislikes)


def test_taste_dislike_changes_ranking(engine):
    likes = [engine.resolve_title("Death Note")]
    base = engine.taste(likes, [], 10, DEFAULT)
    top = base[0][0]
    after = engine.taste(likes, [top], 10, DEFAULT)
    assert top not in [i for i, _ in after]


def test_search_with_and_without_query(engine):
    q = engine.emb[5]
    res = engine.search(q, 5, DEFAULT)
    assert res and res[0][0] == 5                                    # its own embedding is the closest
    top_rated = engine.search(None, 3, DEFAULT)
    assert len(top_rated) == 3


def test_title_lookup(engine):
    assert engine.resolve_title("steins gate") == engine.resolve_title("Steins;Gate")   # punctuation ignored
    assert engine.resolve_title_strict("Haikyuu!!") == engine.resolve_title("Haikyuu!!")
    assert engine.resolve_title_tool("Spy x Family") is None                           # not guessed
    assert engine.resolve_title_tool("") is None
    assert engine.resolve_title("zzzzzzzzzz qqqq") is None


def test_hidden_gems_lowers_popular_items(engine):
    idx = engine.resolve_title("Death Note")
    mainstream = [i for i, _ in engine.similar(idx, 10, Settings(gems=0.0))]
    gems = [i for i, _ in engine.similar(idx, 10, Settings(gems=1.0))]
    assert np.mean(engine.popularity[gems]) <= np.mean(engine.popularity[mainstream])


def test_rare_items_never_recommended(engine):
    rare = np.copy(engine.popularity)
    rare[10] = 1
    from engine import Engine
    e2 = Engine(engine.df, engine.emb, engine.cf_idx, engine.cf_sim, rare)
    rows = [i for i, _ in e2.similar(0, 50, Settings(hide_sequels=False))]
    assert 10 not in rows


def test_explain_returns_text(engine):
    idx = engine.resolve_title("Death Note")
    j = engine.similar(idx, 3, DEFAULT)[0][0]
    seed, text = engine.explain(j, [idx], 0.7)
    assert seed == idx and isinstance(text, str) and text


def test_search_titles_ranks_typed_title_first(engine):
    assert engine.search_titles("death note")[0] == "Death Note"
    assert engine.search_titles("steins gate")[0] == "Steins;Gate"          # punctuation ignored
    assert len(engine.search_titles("")) == 40                              # empty query: popular titles
    assert engine.search_titles("zzzzqqqq") == []