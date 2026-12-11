# Anime Recommender: story + fans, shown as a graph

**Live demo**: https://anime-recommender-nimra.streamlit.app — no installation needed. (Free hosting: if the app is asleep, click "Yes, get this app back up!" and wait about a minute.)

## Quick start (no Kaggle download needed)

The three derived data files are in this repository, so you can run it directly:

```bash
git clone https://github.com/nimxrah/anime-recommender.git
cd anime-recommender
pip install -r requirements.txt
streamlit run app.py
```

Or use the live app above. Rebuilding the data from Kaggle (section 7) is only needed to reproduce the evaluation.

## Introduction ##
A hybrid recommendation system for anime. Pick an anime (or tell it what you like and dislike, or just chat
with it) and it shows similar anime as a poster graph, with a one-line reason for every pick.
It is built on the Kaggle *Anime Recommendation Database 2020* and runs on free tools only.

---

## 1. Problem statement and motivation

Streaming sites have thousands of titles and people do not know what to watch next. Search needs you to
already know the title. "Popular" lists are the same for everyone. A good recommender should:

* suggest titles that are **actually similar** to something you love,
* **explain why** (so you can trust or reject the suggestion),
* respect real constraints ("under 13 episodes", "no sequels"),
* let you **explore** instead of handing you a flat list.

Use case: *"I just finished Steins;Gate. What next, something short?"*

## 2. Quick tour of the UI (the testing interface)

| Where | What you can do |
|---|---|
| **Graph view** | Chosen anime in the centre, similar anime around it (line thickness = how strong the match). Click any circle to make it the new centre. Hover a line for the reason. |
| **Browse view** | Netflix-style shelves with posters: *Picked for you*, *Because you liked X*, *Short and sweet*, *Hidden gems*. "More like this" opens the graph. |
| **Sidebar sliders** | Story <-> Fans mix, Mainstream <-> Hidden gems, how many results, one-anime-per-show, second ring. |
| **My taste** | Add anime you liked and ones you did not like, press *Recommend for me*. |
| **Chat** | "like Steins;Gate but under 10 episodes", "cozy romance under 13 episodes". Uses a free LLM (Groq) if a key is set; otherwise a keyword fallback. |
| **Details panel / table** | Score, episodes, genres, studio, synopsis and the *Why* column for every result. |

To test failure behaviour, try the chat with `Spy x Family` (not in the 2020 dataset), or set filters that
cannot be met. See [TEST_CASES.md](TEST_CASES.md).

## 3. Approach and recommendation methodology

Two signals are combined (a **hybrid** recommender):

1. **Story similarity (content-based).** Each anime's name + genres + synopsis is turned into 384 numbers by
   the sentence-embedding model `all-MiniLM-L6-v2`. Two anime are similar if their vectors point the same way
   (cosine similarity).
2. **Fan similarity (item-item collaborative filtering).** From `rating_complete.csv` I keep "liked" ratings
   (rating >= 7) of a sample of users (every 3rd user id). Anime A and B are similar if the same users liked
   both (cosine similarity of the user-liked matrix). Users who like very many anime count less
   (weight 1/sqrt(n)). Only the 40 best neighbours per anime are stored.

**Score for one candidate** (for "similar to X"):

```
score = (1 - alpha) * story_similarity + alpha * fan_similarity      (fan part scaled so the best = 1)
score = score - gems * 0.4 * popularity                              (optional "hidden gems" push)
```

`alpha` (default 0.7) is the *Story <-> Fans* slider. Then: drop rarely-liked anime (< 5 fans), apply filters
(episodes, score, type, genres), keep **one anime per show** (see limitations), take the best k.

**Several liked / disliked anime ("My taste").** Story part: closeness to the *average* of the liked anime's
vectors. Fans part: the fan-similarities of all liked anime are *added up* per candidate (so an anime that
fans of several of your likes enjoyed rises), scaled so the best = 1. The same `alpha` mix is applied. Dislikes
subtract a gentle penalty: 0.6 x (the same story/fans mix computed for the disliked anime; only clearly similar
story matches count). Each recommendation gets a reason such as *"Like Death Note: shares Mystery,
Psychological; fans of it also liked this"*, naming the liked anime it is closest to.

**Text search.** A free-text query is embedded with the same model and ranked by story similarity.

**Chat agent.** An LLM (`openai/gpt-oss-20b` through Groq's OpenAI-compatible API) decides which of three tools
to call (`find_similar`, `search_anime`, `recommend_for_taste`). The tools run the same engine as the buttons,
so the LLM never invents titles: it only talks about what the tools returned. Without a key a regex fallback
handles "like X", "under N episodes", etc.

## 4. Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline (build_data.py, once)"]
    K[Kaggle CSVs] --> B[build_data.py]
    B --> C[catalog.csv]
    B --> E[embeddings_v2.npy]
    B --> F[cf_data.npz]
  end
  subgraph App["Streamlit app (app.py)"]
    UI[Graph / Browse / Taste / Chat UI] --> EN[engine.py]
    EN --> R[recs.py: scoring, reasons, one-per-show]
    EN --> C
    EN --> E
    EN --> F
    UI --> G[graph_component: vis-network]
    UI --> P[AniList API: posters]
    UI --> L[Groq LLM: chat tools]
    L --> EN
  end
  EN --> EV[evaluate.py / run_test_cases.py / tests]
```

| File | Job |
|---|---|
| `build_data.py`, `common.py` | One-time data build; shared constants and readers |
| `engine.py` | **The recommender** (no Streamlit): loading, title lookup, filters, similar / taste / search / explain |
| `recs.py` | Scoring maths, "same show" grouping, reason text |
| `app.py` | Streamlit UI, chat agent, posters |
| `graph_component/index.html` | Clickable graph (small custom Streamlit component) |
| `metrics.py`, `evaluate.py` | Offline evaluation |
| `tests/`, `run_test_cases.py` | Unit tests and real-data test cases |
| `check_deploy.py` | Pre-upload checks (file sizes, secrets) |

## 5. Dataset

[Anime Recommendation Database 2020](https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020)
(MyAnimeList data): `anime.csv`, `anime_with_synopsis.csv`, `rating_complete.csv`. About 17k anime and
tens of millions of ratings. Chosen because it has both **content** (synopsis, genres) and **behaviour**
(ratings), which is what a hybrid needs. Check the dataset's licence on its Kaggle page before redistributing;
the raw CSVs are **not** in this repository, only the small derived files.

## 6. Technologies

Python, pandas, NumPy, SciPy (offline sparse maths), sentence-transformers (build) / fastembed (query time,
lighter), Streamlit, vis-network (graph), AniList GraphQL (posters), Groq API (free LLM), pytest.

## 7. Setup (reproduce everything)

```bash
git clone <this repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# 1) get the data from Kaggle (needs a free account) and put these 3 files in this folder:
#    anime.csv  anime_with_synopsis.csv  rating_complete.csv
# 2) build the derived files (5-20 minutes, once). Skip if catalog.csv / embeddings_v2.npy / cf_data.npz exist.
python build_data.py

# 3) run the app
streamlit run app.py

# 4) optional: tests, test cases, evaluation
python -m pytest tests -q          # unit tests, no data needed
python run_test_cases.py           # writes TEST_CASES.md (real data)
python evaluate.py                 # writes evaluation_results.md / .json (a few minutes)
```

Chat AI key (optional, free): create one at <https://console.groq.com>, then either paste it in the sidebar,
export `GROQ_API_KEY`, or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.

**Deploy (Streamlit Community Cloud):** push the repo to GitHub (including `catalog.csv`, `embeddings_v2.npy`,
`cf_data.npz`; run `python check_deploy.py` first), then on <https://share.streamlit.io> choose the repo and
`app.py`, and add `GROQ_API_KEY` under *Secrets*.

## 8. Key design decisions and assumptions

* **Hybrid, not one signal.** Story-only finds look-alikes but misses "what fans really watch next";
  fans-only is accurate for popular anime but blind for niche ones. The slider lets the user choose.
* **Item-item CF with precomputed neighbours.** Cheap at request time (a lookup), tiny files, no GPU.
* **"Liked" = rating >= 7.** Assumption: a 7+ is a positive signal; ratings below 7 are not used as dislikes.
* **Sampling every 3rd user.** Keeps the build fast and memory small. Evaluation uses *other* users (id % 3 == 1)
  so the test never sees data used for training.
* **One anime per show.** Sequels, movies and OVAs of the same show crowd lists, so they are grouped by title
  pattern and only the best one is shown (can be switched off).
* **Engine separate from UI.** `engine.py` has no Streamlit, so it is unit-tested and evaluated with the exact
  code the site runs.
* **LLM only calls tools.** Reduces hallucinated titles; no-key fallback keeps the app usable.
* **Posters at runtime from AniList**, cached; the app works (without images) if AniList is unreachable.

## 9. Evaluation methodology

Offline "hide some likes" test on 2000 held-out users: show 5 liked anime as seeds, hide the rest, and check
whether they appear in the top-K (K = 10). Methods compared: Random, Most popular, Story only, Fans only,
Hybrid at several alphas, and the **app default**. Metrics:

| Group | Metric | Meaning |
|---|---|---|
| Accuracy | Precision@K, Recall@K, HitRate@K | Share of the list that was right / share of hidden likes found / at least one found |
| Ranking | NDCG@K, MAP@K | Same, but hits near the top count more |
| Beyond accuracy | Coverage | Share of the catalog that is ever recommended |
| | Diversity | Average genre difference between items in a list (1 - Jaccard) |
| | Novelty | Average -log2(popularity share): higher = less mainstream |
| Performance | Latency | Milliseconds per recommendation list |

User satisfaction and business metrics (click-through, watch time) cannot be measured offline on a public dataset, and there are no real users yet. The app is designed to collect them next (thumbs up/down per recommendation, see section 12); until then, the offline metrics above and the manual test cases are the evidence.

Run `python evaluate.py` to reproduce; the full output is in [evaluation_results.md](evaluation_results.md).

### Results (2000 held-out users, 5 seeds, K = 10, random seed 0)

| Method | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | HitRate@10 | Coverage | Diversity | Novelty |
|---|---|---|---|---|---|---|---|---|
| Random | 0.021 | 0.002 | 0.021 | 0.007 | 0.178 | 0.351 | 0.890 | 14.55 |
| Most popular | 0.455 | 0.051 | 0.480 | 0.340 | 0.955 | 0.001 | 0.838 | 8.17 |
| Story only (alpha=0) | 0.118 | 0.014 | 0.135 | 0.061 | 0.626 | 0.121 | 0.790 | 14.11 |
| Fans only (alpha=1) | 0.582 | 0.075 | 0.615 | 0.476 | 0.991 | 0.094 | 0.736 | 9.53 |
| Hybrid alpha=0.5 | 0.573 | 0.074 | 0.608 | 0.466 | 0.989 | 0.100 | 0.726 | 9.69 |
| Hybrid alpha=0.7 | 0.580 | 0.075 | 0.614 | 0.473 | 0.990 | 0.097 | 0.731 | 9.60 |
| Hybrid alpha=0.85 | 0.582 | 0.075 | 0.616 | 0.475 | 0.991 | 0.095 | 0.733 | 9.56 |
| 0.7 + one per show (gems 0) | 0.526 | 0.065 | 0.556 | 0.410 | 0.977 | 0.066 | 0.777 | 9.31 |
| **App default** (0.7 + one per show + gems 0.2) | 0.523 | 0.064 | 0.554 | 0.408 | 0.977 | 0.070 | 0.775 | 9.36 |
| 0.7 + one per show + gems 0.5 | 0.517 | 0.064 | 0.548 | 0.402 | 0.976 | 0.078 | 0.773 | 9.48 |
| 0.7 + one per show + gems 1.0 | 0.496 | 0.062 | 0.529 | 0.384 | 0.970 | 0.092 | 0.771 | 9.94 |

Latency is about 0.5 to 0.9 ms per recommendation list (excluding poster downloads).

**What the results say**

* Every real method is far above random (precision 0.02). Fan-based signals carry most of the accuracy;
  story alone is weak (0.118) because similar *wording* is a poor guess for what a person will actually watch.
* Mixing in story (alpha 0.5 to 0.85) costs almost no accuracy compared with fans only (0.573 to 0.582 vs 0.582),
  and it is what lets niche anime (63% of the catalog has too little rating data for fan matches) be
  recommended at all, and gives the readable "why" text. alpha = 0.7 was kept as the default. The data does
  **not** show 0.7 is better than 0.85; they are practically tied.
* "Most popular" is a strong baseline (0.455) because the answer key is what people *chose to rate*, which
  is mostly popular anime. This is also the popularity bias seen in the test cases (41% of recommendations
  come from the most-liked 10% of anime).
* **Trade-off of the app's extras.** Showing one anime per show lowers precision from 0.580 to 0.526, because
  hidden answers that are another season of a seed's show can no longer be found. It raises diversity
  (0.731 to 0.777). The hidden-gems slider is a smooth dial: from 0 to 1.0 precision falls 0.526 to 0.496,
  novelty rises 9.31 to 9.94 and catalog coverage rises from 6.6% to 9.2%. The default of 0.2 costs
  almost nothing (-0.003 precision), so it is a mild nudge; users who want more variety can move the slider.
* Coverage stays below 10% for all fan-based methods: most of the catalog is never recommended, a direct
  consequence of the cold-start limitation below.

Read it with two cautions: (1) the answer key is only what a user *happened to rate*, so unrated-but-good
anime count as misses (offline metrics understate quality); (2) "Most popular" is a strong baseline on
this kind of data, and the app default deliberately gives up some of that accuracy for hidden gems and one-per-show.
The app default also removes sequels of the seed shows, so hidden answers from the same franchise
cannot be found by it, which lowers its offline numbers.

## 10. Test cases

Unit tests: `tests/` (metrics, grouping, engine rules). Real-data scenarios, with success **and** failure
cases (unknown title, garbage input, impossible filters, popularity bias, ...):
[TEST_CASES.md](TEST_CASES.md), generated by `run_test_cases.py` with automatic pass/fail checks.

Two "similar to X" checks (Steins;Gate, Haikyuu!!) fall below my genre-overlap thresholds (4 of 8 and 1 of 8
results share the expected genre) and are therefore recorded as **observed limitations**, not hidden: the
recommender follows what the same fans liked, and fans of these shows also like big mainstream anime
(Attack on Titan, My Hero Academia). The offline evaluation shows this fan signal is also what scores best
on predicting real ratings (Precision@10 0.58 vs 0.12 for story only), so the app keeps it. Raising the
Story slider gives more genre-faithful lists at the cost of accuracy. Another case shows that the data contains
announced shows with no ratings (e.g. Bocchi the Rock!): the app finds them and warns that matches are weak.

## 11. Known limitations

* **2020 catalog.** Newer anime such as Spy x Family are missing. Some newer shows exist only as announced entries with no ratings (e.g. Bocchi the Rock!): the app finds them but warns that the matches are weak. The app says so instead of guessing.
* **Popularity bias.** Fan signals favour well-known anime; the hidden-gems slider only partly offsets this.
* **Cold start for niche anime.** Anime with fewer than 50 likes in the sample have no fan data, so only story
  similarity is used and matches can be weak.
* **No real user accounts.** "My taste" lives in the browser session; nothing is stored.
* **Same-show grouping is a heuristic** on titles (e.g. `Tokyo Ghoul √A` may not group with `Tokyo Ghoul`).
* **Dislike handling is simple and untuned**; no experiments on its weight.
* **Sentence embeddings** capture synopsis wording, not true plot or tone; two runs with fastembed vs
  sentence-transformers differ slightly.
* **Shared free LLM key** on a public deployment can hit rate limits; the fallback then answers.
* **Large multiselects** (17k titles) can be slow on weak machines.
* Offline metrics are not user satisfaction. There was no A/B test or user study.

## 12. Future improvements

1. Refresh the catalog with recent data (AniList / MAL API) and re-run the build.
2. Learn the mixing weight per user or per anime (e.g. more fans signal for popular anime, more story for niche).
3. Replace item-item CF with a learned model (implicit-feedback matrix factorisation, e.g. ALS or LightFCN)
   and compare in `evaluate.py`.
4. Use ratings < 7 as true dislikes, and watch status (dropped / completed) as signals.
5. Re-rank for diversity (MMR) and add a calibration step so lists match a user's genre mix.
6. Accounts and saved lists; online feedback buttons (thumbs up/down) to collect real satisfaction data.
7. Better franchise detection from relations data instead of title patterns.

## 13. Product comparison (bonus): UI inspired by Netflix "Because you watched" shelves, Crunchyroll and MyAnimeList

| | Netflix / Crunchyroll | MyAnimeList "Recommendations" | This project |
|---|---|---|---|
| **Similarities** | Poster shelves ("Because you liked X"), hero + detail panel, "More like this" | Per-anime "if you liked this" lists, reasons by users | Browse view with shelves and posters; Why-text for each pick; More like this |
| **Differences** | Personalised by your whole watch history, A/B tested, huge team; one list per row | Recommendations written by human users | Works from a single title or a small taste list; also a **graph** view to explore relationships; adjustable story/fans/hidden-gems controls; chat with an AI |
| **Current limitations** | - | - | 2020 data, no accounts or history, no streaming availability, offline-only evaluation, small shelves (5 items) |
| **Areas for improvement** | - | - | Fresh catalog, real user feedback loop, "where to watch", infinite shelves, mobile layout polish |
| **What to build next** | - | - | Thumbs-up/down feedback stored per user, then use it to tune alpha and the dislike weight; add "continue the story" (watch order) |

(The comparison is about interface and idea, not a claim about how those companies' internal systems work.)

## 14. Repository layout

```
app.py  engine.py  recs.py  common.py  build_data.py  evaluate.py  metrics.py
run_test_cases.py  make_sample.py  check_deploy.py
graph_component/index.html
tests/                      unit tests (pytest)
catalog.csv  embeddings_v2.npy  cf_data.npz      derived data used by the app
sample_data/catalog_sample.csv                   small readable sample (python make_sample.py)
requirements.txt  requirements-dev.txt  .streamlit/
TEST_CASES.md  evaluation_results.md             generated reports
```
