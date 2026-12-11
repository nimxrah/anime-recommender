import numpy as np

from recs import franchise_ids, franchise_key, pick_top


def test_franchise_grouping():
    cases = {
        "Shingeki no Kyojin Season 3 Part 2": "shingeki no kyojin",
        "Haikyuu!!: To the Top": "haikyuu!!",
        "Haikyuu!! Second Season": "haikyuu!!",
        "Steins;Gate 0": "steins;gate",
        "Code Geass: Hangyaku no Lelouch R2": "code geass",
        "Death Note": "death note",
        "Naruto (TV)": "naruto",
        "Special A": "special a",
    }
    for title, key in cases.items():
        assert franchise_key(title) == key, title


def test_pick_top_one_per_show():
    names = ["A", "A Season 2", "A Movie", "B", "B OVA", "C", "D"]
    fid = franchise_ids(names)
    score = np.array([.9, .8, .7, .6, .5, .4, -np.inf], dtype=np.float32)
    assert [i for i, _ in pick_top(score, 5, fid)] == [0, 3, 5]              # D is -inf, so never picked
    assert len(pick_top(score, 7, fid, one_per_franchise=False)) == 6
    assert [i for i, _ in pick_top(score, 5, fid, banned=[fid[0]])] == [3, 5]
    assert 3 not in [i for i, _ in pick_top(score, 5, fid, exclude=[3])]
