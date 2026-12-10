"""
Anime recommender: graph + chat agent + "story and fans" hybrid recommendations.

Run:  streamlit run app.py
Needs (made by build_data.py): catalog.csv, embeddings_v2.npy, cf_data.npz
"""
import json
import os
import re
import time

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

from common import CATALOG_FILE, CF_FILE, EMB_FILE
from engine import MIN_POP_FOR_SEARCH, Engine, Settings, load_encoder

st.set_page_config(layout="wide", page_title="Anime graph")

# The graph is a tiny custom component (graph_component/index.html) that can send clicks back to Python.
GRAPH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graph_component")
if not os.path.exists(os.path.join(GRAPH_DIR, "index.html")):
    st.error("The folder `graph_component` (with `index.html` inside) must be next to app.py.")
    st.stop()
_graph = components.declare_component("anime_graph", path=GRAPH_DIR)

IMAGE_CACHE_FILE = "image_cache_v2.json"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
ANILIST_QUERY = ("query($ids:[Int]){Page(perPage:50){media(idMal_in:$ids,type:ANIME)"
                 "{idMal coverImage{large}}}}")

# ---------------------------------------------------------------- data + engine
if not all(os.path.exists(f) for f in [CATALOG_FILE, EMB_FILE, CF_FILE]):
    st.error("Data files are missing. Run `python build_data.py` first.")
    st.stop()


@st.cache_resource
def load_engine():
    return Engine.from_files(CATALOG_FILE, EMB_FILE, CF_FILE)


engine = load_engine()
# short names for things the page uses a lot
df, emb, cf_idx, cf_sim, popularity = engine.df, engine.emb, engine.cf_idx, engine.cf_sim, engine.popularity
NAMES, ENGLISH, LABELS, N = engine.names, engine.english, engine.labels, engine.n
FRANCHISE, GENRE_SETS, POP_NORM, ROW_OF = engine.franchise, engine.genre_sets, engine.pop_norm, engine.row_of
NAME_KEYS, PICKER_NAMES = engine.name_keys, engine.picker_names
resolve_title, resolve_title_strict = engine.resolve_title, engine.resolve_title_strict
resolve_title_tool, did_you_mean, filter_mask = engine.resolve_title_tool, engine.did_you_mean, engine.filter_mask


def display_name(i):
    return LABELS[i]


def current_settings():
    return Settings(alpha=ALPHA, gems=GEMS, hide_sequels=HIDE_SEQUELS)


def neighbours(idx, k, alpha, exclude=(), mask=None):
    """Anime most like anime number idx, with the current sidebar settings (see engine.Engine.similar)."""
    return engine.similar(idx, k, Settings(alpha, GEMS, HIDE_SEQUELS), exclude, mask)


NOT_IN_CATALOG = ("is not in the catalog. The catalog was collected in 2020, so newer anime are missing. "
                  "Tell the user this. Then describe the show's themes and tone in your own words and call "
                  "search_anime with that description and the user's limits, so they still get a useful answer.")




@st.cache_resource
def get_encoder():
    """Turns a sentence into the same kind of numbers as the catalog (see engine.load_encoder)."""
    return load_encoder()


def encode_query(text):
    v = get_encoder()([text])[0]
    return v / (np.linalg.norm(v) + 1e-9)


# ---------------------------------------------------------------- posters (AniList)
def load_image_cache():
    if os.path.exists(IMAGE_CACHE_FILE):
        with open(IMAGE_CACHE_FILE) as f:
            return json.load(f)
    return {}


def fetch_images(mal_ids):
    """Get poster links for many anime in as few requests as possible. Returns {mal_id: url or ''}."""
    cache = load_image_cache()
    missing = [int(i) for i in mal_ids if str(int(i)) not in cache]
    changed = False
    for s in range(0, len(missing), 50):
        batch = missing[s:s + 50]
        try:
            r = requests.post("https://graphql.anilist.co",
                              json={"query": ANILIST_QUERY, "variables": {"ids": batch}}, timeout=10)
            if r.status_code != 200:
                continue                                  # don't save failures, try again next time
            media = r.json()["data"]["Page"]["media"]
        except Exception:
            continue
        found = {m["idMal"]: m["coverImage"]["large"] for m in media}
        for i in batch:
            cache[str(i)] = found.get(i, "")
        changed = True
        time.sleep(0.7)
    if changed:
        with open(IMAGE_CACHE_FILE, "w") as f:
            json.dump(cache, f)
    return {int(i): cache.get(str(int(i)), "") for i in mal_ids}


# ---------------------------------------------------------------- sidebar settings
st.sidebar.header("Settings")
ALPHA = st.sidebar.slider("Story  <->  Fans", 0.0, 1.0, 0.7, 0.05,
                          help="0 = match by story and genre only. 1 = match by what the same fans liked.")
GEMS = st.sidebar.slider("Mainstream  <->  Hidden gems", 0.0, 1.0, 0.2, 0.05,
                         help="Higher = push very popular anime down, so less-known ones show up.")
K_DEFAULT = st.sidebar.slider("How many similar anime", 3, 15, 8)
HIDE_SEQUELS = st.sidebar.checkbox("One anime per show", value=True,
                                   help="Hides other seasons, movies and OVAs of the same show, "
                                        "so you see different shows instead.")
DEBUG = st.sidebar.checkbox("Show debug info", value=False, help="For troubleshooting: shows what the app is drawing.")
SHOW_RING = st.sidebar.checkbox("Show a second ring", value=True,
                                help="Adds a few anime similar to the first ring's anime.")
st.sidebar.divider()
taste_box = st.sidebar.container()        # filled in further down (it needs the chat to run first)
st.sidebar.divider()
st.sidebar.subheader("Chat AI (free)")
MODEL_NAME = st.sidebar.text_input("Model name", value="openai/gpt-oss-20b",
                                   help="Any Groq model that supports tools. See console.groq.com/docs/models")
_typed_key = st.sidebar.text_input("Groq API key", type="password",
                                   help="Free key from console.groq.com. Or save it as GROQ_API_KEY in secrets.")


def get_api_key():
    if _typed_key:
        return _typed_key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY", "")


# ---------------------------------------------------------------- tools the chat AI can use
def describe(i):
    score, eps = df.at[i, "Score"], df.at[i, "Episodes"]
    return {"title": display_name(i),
            "score": None if pd.isna(score) else float(score),
            "episodes": None if pd.isna(eps) else int(eps),
            "genres": df.at[i, "Genres"]}


def tool_find_similar(title, count=None, genres=None, max_episodes=None, min_episodes=None,
                      min_score=None, anime_type=None):
    idx = resolve_title_tool(title)
    if idx is None:
        return json.dumps({"error": f"'{title}' {NOT_IN_CATALOG}", "did_you_mean": did_you_mean(title)})
    k = K_DEFAULT                            # the sidebar slider decides, not the chat AI
    filters = {name: v for name, v in dict(genres=genres, max_episodes=max_episodes, min_episodes=min_episodes,
                                           min_score=min_score, anime_type=anime_type).items() if v}
    st.session_state.view = {"mode": "similar", "center": idx, "filters": filters}
    near = neighbours(idx, k, ALPHA, mask=filter_mask(**filters) if filters else None)
    if not near:
        return json.dumps({"error": f"Nothing similar to {display_name(idx)} passed those filters. Try loosening them."})
    similar = []
    for i, _ in near:
        d = describe(i)
        d["why"] = why_text(i, [idx])[1]
        similar.append(d)
    out = {"matched_title": display_name(idx), "similar": similar}
    if engine.low_data(idx):
        out["note"] = ("This anime has almost no viewer ratings in the data (probably announced or very new), "
                       "so the matches come from its description only and may be weak. Tell the user.")
    return json.dumps(out)


def tool_search(description="", genres=None, max_episodes=None, min_episodes=None,
                min_score=None, anime_type=None, count=None):
    k = 15                                   # keep the 15 best, so the slider can show fewer or more later
    mask = filter_mask(genres, max_episodes, min_episodes, min_score, anime_type)
    if description and description.strip():
        qvec, label = encode_query(description), description.strip()
    else:
        qvec, label = None, "Top rated with your filters"     # no description: rank by rating
    picks = engine.search(qvec, k, current_settings(), mask)
    if not picks:
        return json.dumps({"error": "Nothing matched those filters. Try loosening them."})
    st.session_state.view = {"mode": "search", "query": label,
                             "idx": [i for i, _ in picks], "scores": [s for _, s in picks]}
    return json.dumps({"results": [describe(i) for i, _ in picks[:K_DEFAULT]]})


def why_text(j, likes):
    return engine.explain(j, likes, ALPHA)


def taste_rows(key):
    """Row numbers of the anime listed under 'likes_names' or 'dislikes_names' in the sidebar."""
    out = []
    for name in st.session_state.get(key, []):
        r = NAME_KEYS.get(name.lower())
        if r is not None and r not in out:
            out.append(r)
    return out


def taste_recs(k):
    """Recommendations from everything the user said they liked / disliked."""
    likes, dislikes = taste_rows("likes_names"), taste_rows("dislikes_names")
    if not likes:
        return [], likes, dislikes
    return engine.taste(likes, dislikes, k, current_settings()), likes, dislikes


def tool_taste(liked=None, disliked=None):
    """Chat tool: learn from 'I liked X and Y, didn't like Z', remember it in the sidebar, then recommend."""
    missing = []
    for key, titles in (("likes_names", liked or []), ("dislikes_names", disliked or [])):
        if isinstance(titles, str):
            titles = [titles]
        names = list(st.session_state.get(key, []))
        for t in titles:
            r = resolve_title_tool(str(t))
            if r is None:
                missing.append(f"{t} (did you mean: {', '.join(did_you_mean(str(t))) or 'no close match'}?)")
            elif display_name(r) not in names:
                names.append(display_name(r))
        st.session_state[key] = names
    recs, likes, dislikes = taste_recs(K_DEFAULT)
    if not likes:
        return json.dumps({"error": "I could not recognise any of those anime.", "not_found": missing})
    st.session_state.view = {"mode": "taste"}
    results = []
    for j, _ in recs:
        d = describe(j)
        d["why"] = why_text(j, likes)[1]
        results.append(d)
    return json.dumps({"liked": [LABELS[i] for i in likes], "disliked": [LABELS[i] for i in dislikes],
                       "not_found": missing, "recommendations": results})


def run_tool(name, args):
    try:
        if name == "find_similar":
            return tool_find_similar(**args)
        if name == "search_anime":
            return tool_search(**args)
        if name == "recommend_for_taste":
            return tool_taste(**args)
        return json.dumps({"error": f"Unknown tool {name}"})
    except Exception as e:
        return json.dumps({"error": f"Tool failed: {e}"})


TOOLS = [
    {"type": "function", "function": {
        "name": "find_similar",
        "description": ("Find anime similar to a specific anime title, optionally with filters "
                        "(for example 'like Steins;Gate but under 10 episodes'). "
                        "The app shows the result as a graph."),
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string", "description": "The anime title the user mentioned"},
            "max_episodes": {"type": "integer",
                             "description": "'under 10 episodes' means 9. 'at most 12' means 12."},
            "min_episodes": {"type": "integer"},
            "min_score": {"type": "number", "description": "Minimum MyAnimeList score, 0 to 10"},
            "anime_type": {"type": "string", "enum": ["TV", "Movie", "OVA", "ONA", "Special", "Music"]},
            "genres": {"type": "array", "items": {"type": "string"},
                       "description": "Genres that must all match, e.g. Comedy, Romance"},
            "count": {"type": "integer", "description": "Ignored. The sidebar slider decides."}},
            "required": ["title"]}}},
    {"type": "function", "function": {
        "name": "search_anime",
        "description": ("Find anime from a description, mood or theme, optionally with filters. "
                        "The app shows the result as a graph."),
        "parameters": {"type": "object", "properties": {
            "description": {"type": "string", "description": "What the user wants, e.g. 'dark psychological thriller'"},
            "genres": {"type": "array", "items": {"type": "string"},
                       "description": "Genres that must all match, e.g. Comedy, Romance, Psychological"},
            "max_episodes": {"type": "integer"},
            "min_episodes": {"type": "integer"},
            "min_score": {"type": "number", "description": "Minimum MyAnimeList score, 0 to 10"},
            "anime_type": {"type": "string", "enum": ["TV", "Movie", "OVA", "ONA", "Special", "Music"]},
            "count": {"type": "integer", "description": "How many to show (3 to 15)"}}}}},
    {"type": "function", "function": {
        "name": "recommend_for_taste",
        "description": ("Recommend anime for a person from several anime they liked, and optionally some they "
                        "disliked. The titles are remembered in the app's 'My taste' list. "
                        "Use it when the user names two or more anime they like, or says what they disliked."),
        "parameters": {"type": "object", "properties": {
            "liked": {"type": "array", "items": {"type": "string"}, "description": "Anime the user liked"},
            "disliked": {"type": "array", "items": {"type": "string"}, "description": "Anime the user disliked"}},
            "required": ["liked"]}}},
]

SYSTEM_PROMPT = (
    "You are the assistant inside an anime recommendation app. The app draws results as a graph by itself.\n"
    "- To find anime like a specific title, call find_similar. Pass any limits the user gave "
    "(episodes, score, type, genres) as its filter arguments, in the same call.\n"
    "- To find anime from a description, mood, genre or filters (episodes, score, type), call search_anime.\n"
    "- If the user names two or more anime they like (and maybe some they disliked), call recommend_for_taste.\n"
    "- The catalog was collected in 2020, so newer anime (for example Spy x Family) are not in it.\n"
    "- If find_similar says a title is not in the catalog, tell the user in one short sentence, then call "
    "search_anime with a description of that show's themes plus the user's limits. Never pretend a different "
    "anime is the one they asked for.\n"
    "- Never invent anime titles. Only mention titles that a tool returned.\n"
    "- Results may include a 'why' text. Use it to explain a pick in your own words; do not invent other reasons.\n"
    "- If some titles were not_found, say so briefly and ask the user to check the spelling.\n"
    "- After the tool result, reply in 1 to 3 short friendly sentences, naming 2 to 4 results and why they fit.\n"
    "- If the user is just chatting, answer briefly and suggest what they can ask."
)


def call_llm(messages, api_key):
    r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {api_key}"},
                      json={"model": MODEL_NAME, "messages": messages, "tools": TOOLS,
                            "tool_choice": "auto", "temperature": 0.2, "max_tokens": 1500},
                      timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]


def trim_history(history, keep_user_turns=4):
    users = [i for i, m in enumerate(history) if m["role"] == "user"]
    return history[users[-keep_user_turns]:] if len(users) > keep_user_turns else history


def run_agent(user_text, api_key):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + st.session_state.llm_history \
           + [{"role": "user", "content": user_text}]
    new = [{"role": "user", "content": user_text}]
    reply = ""
    for _ in range(4):                       # the AI may call a tool, read the result, and answer
        msg = call_llm(msgs, api_key)
        clean = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            clean["tool_calls"] = msg["tool_calls"]
        msgs.append(clean)
        new.append(clean)
        reply = msg.get("content") or reply
        if not msg.get("tool_calls"):
            break
        for call in msg["tool_calls"]:
            args = json.loads(call["function"].get("arguments") or "{}")
            result = run_tool(call["function"]["name"], args)
            tool_msg = {"role": "tool", "tool_call_id": call["id"], "content": result}
            msgs.append(tool_msg)
            new.append(tool_msg)
    st.session_state.llm_history = trim_history(st.session_state.llm_history + new)
    return reply or "Done. Have a look at the graph."


def answer(user_text):
    key = get_api_key()
    note = ""
    if key:
        try:
            return run_agent(user_text, key)
        except Exception as e:
            note = f"(The chat AI could not be reached: {str(e)[:120]}) "
    else:
        note = "(No Groq key set, so I used simple keyword matching. Add a key in the sidebar for smarter answers.) "
    # Simple fallback without the AI: pick out "under 10 episodes"-style limits and a known title.
    filters, rest = parse_filters(user_text)
    idx = guess_title(rest)
    if idx is not None:
        result = json.loads(tool_find_similar(LABELS[idx], **filters))
        if "error" in result:
            return note + result["error"]
        titles = ", ".join(r["title"] for r in result["similar"][:4])
        return note + f"Anime like {result['matched_title']}: {titles}. See the graph."
    result = json.loads(tool_search(description=rest, **filters))
    if "error" in result:
        return note + result["error"]
    titles = ", ".join(r["title"] for r in result["results"][:4])
    return note + f"Closest matches: {titles}. See the graph."


EPISODE_LIMIT = re.compile(r"\b(under|less than|fewer than|below|up to|at most|maximum|max|over|more than|above|"
                           r"at least|minimum|min)\s*(\d+)\s*(?:episodes?|eps?)\b", re.I)


def parse_filters(text):
    """'steins gate but under 10 episodes' -> ({'max_episodes': 9}, 'steins gate but')."""
    filters = {}
    for m in EPISODE_LIMIT.finditer(text):
        word, n = m.group(1).lower(), int(m.group(2))
        if word in ("under", "less than", "fewer than", "below"):
            filters["max_episodes"] = n - 1
        elif word in ("up to", "at most", "maximum", "max"):
            filters["max_episodes"] = n
        elif word in ("over", "more than", "above"):
            filters["min_episodes"] = n + 1
        else:
            filters["min_episodes"] = n
    rest = EPISODE_LIMIT.sub(" ", text)
    if re.search(r"\bmovies?\b", rest, re.I):
        filters["anime_type"] = "Movie"
    return filters, rest.strip()


def guess_title(text):
    """Find a known anime title in a sentence like 'something like Death Note but shorter'. None if unsure."""
    text = text.strip(" .,!?")
    raw = []
    m = re.search(r"\b(?:like|similar to|reminds? me of)\s+(.+)", text, re.I)
    if m:
        raw.append(m.group(1))
    raw.append(text)
    for r in raw:
        r = re.split(r"\b(?:but|though|however|with|that|which)\b", r, maxsplit=1, flags=re.I)[0]
        r = re.sub(r"^(?:i want|i'd like|give me|show me|find me|recommend|something|anime)\s+", "", r.strip(" .,!?"),
                   flags=re.I).strip(" .,!?")
        found = resolve_title_strict(r)
        if found is not None:
            return found
    return None


# ---------------------------------------------------------------- state
if "view" not in st.session_state:
    first = resolve_title("Death Note")
    st.session_state.view = {"mode": "similar", "center": first if first is not None else 0}
if "chat_log" not in st.session_state:
    st.session_state.chat_log = []
if "llm_history" not in st.session_state:
    st.session_state.llm_history = []


def recentre(i):
    st.session_state.view = {"mode": "similar", "center": int(i)}


def jump():
    name = st.session_state.get("jump")
    if name:
        i = resolve_title(name)
        if i is not None:
            recentre(i)


def go_taste():
    st.session_state.view = {"mode": "taste"}


# ---------------------------------------------------------------- handle chat input (before drawing)
user_text = st.chat_input("Ask: 'like Steins;Gate' or 'dark thriller under 26 episodes'")
if user_text:
    st.session_state.chat_log.append(("user", user_text))
    with st.spinner("Thinking..."):
        reply = answer(user_text)
    st.session_state.chat_log.append(("assistant", reply))

# ---------------------------------------------------------------- "My taste" box in the sidebar
# (made here, after the chat ran, because the chat can add anime to these two lists)
with taste_box:
    st.subheader("My taste")
    _tq = st.text_input("Search titles to add", key="taste_q", placeholder="Type part of a title")
    _opts = engine.search_titles(_tq)
    for _key, _label, _hint in (("likes_names", "Anime I liked", "Pick from the matches..."),
                                ("dislikes_names", "Anime I didn't like", "Optional")):
        _chosen = list(st.session_state.get(_key, []))
        st.multiselect(_label, _chosen + [o for o in _opts if o not in _chosen], key=_key, placeholder=_hint)
    st.button("Recommend for me", on_click=go_taste, use_container_width=True,
              disabled=not st.session_state.get("likes_names"))
    st.caption("Or tell the chat: 'I loved Death Note and Steins;Gate, but hated Sword Art Online'.")

# ---------------------------------------------------------------- Graph / Browse switch
if user_text:
    st.session_state.page = "Graph"           # a chat answer is always drawn as a graph
page = st.radio("View", ["Graph", "Browse"], horizontal=True, key="page", label_visibility="collapsed")


def open_in_graph(i):
    recentre(i)
    st.session_state.page = "Graph"


def browse_rows():
    """The shelves of the Browse page: [(title, [(row, why_text), ...]), ...]. Only computed when shown."""
    centre = st.session_state.view.get("center")
    if centre is None:
        centre = resolve_title("Death Note") or 0
    cfg = current_settings()
    shelves = []
    likes = taste_rows("likes_names")
    if likes:
        recs, _, _ = taste_recs(5)
        shelves.append(("Picked for you (from your taste list)",
                        [(j, why_text(j, likes)[1]) for j, _ in recs]))
    name = display_name(centre)
    shelves.append((f"Because you liked {name}",
                    [(j, why_text(j, [centre])[1]) for j, _ in engine.similar(centre, 5, cfg)]))
    short = engine.similar(centre, 5, cfg, mask=filter_mask(max_episodes=13))
    shelves.append((f"Short and sweet: like {name}, 13 episodes or fewer",
                    [(j, why_text(j, [centre])[1]) for j, _ in short]))
    gems = engine.similar(centre, 5, Settings(cfg.alpha, 1.0, cfg.hide_sequels))
    shelves.append((f"Hidden gems like {name}",
                    [(j, why_text(j, [centre])[1]) for j, _ in gems]))
    return shelves


if page == "Browse":
    st.title("Browse")
    st.caption("Shelves built around the anime you last explored (or your taste list). "
               "Press 'More like this' to open one in the graph.")
    shelves = browse_rows()
    with st.spinner("Fetching posters..."):
        pics = fetch_images([int(df.at[j, "MAL_ID"]) for _, items in shelves for j, _w in items])
    for title, items in shelves:
        st.subheader(title)
        if not items:
            st.caption("Nothing found for this shelf.")
            continue
        cols = st.columns(5)
        for col, (j, why) in zip(cols, items):
            with col:
                url = pics.get(int(df.at[j, "MAL_ID"]), "")
                if url:
                    st.image(url, use_container_width=True)
                st.markdown(f"**{display_name(j)}**")
                eps = df.at[j, "Episodes"]
                st.caption(f"{df.at[j, 'Score']} | {df.at[j, 'Type']} | {'?' if pd.isna(eps) else int(eps)} eps")
                st.caption(df.at[j, "Genres"])
                st.caption(why)
                st.button("More like this", key=f"more_{title}_{j}", on_click=open_in_graph, args=(j,),
                          use_container_width=True)
    st.stop()

# ---------------------------------------------------------------- work out what to draw
view = st.session_state.view
likes_for_why = []
if view["mode"] == "taste":
    center = None
    near, likes_for_why, _disliked = taste_recs(K_DEFAULT)
    if not near:                              # nothing liked any more: go back to a normal view
        view = st.session_state.view = {"mode": "similar", "center": resolve_title("Death Note") or 0}
FILTER_MASK = None                            # set when the chat asked for e.g. "under 10 episodes"
if view["mode"] == "similar":
    center = view["center"]
    if view.get("filters"):
        FILTER_MASK = filter_mask(**view["filters"])
    near = neighbours(center, K_DEFAULT, ALPHA, mask=FILTER_MASK)
    likes_for_why = [center]
elif view["mode"] == "search":
    center = None
    near = list(zip(view["idx"], view["scores"]))[:K_DEFAULT]

WHY, SOURCE = {}, {}                          # per recommendation: a reason, and which liked anime it comes from
for _j, _ in near:
    if likes_for_why:
        SOURCE[_j], WHY[_j] = why_text(_j, likes_for_why)
seed_rows = sorted(set(SOURCE.values())) if view["mode"] == "taste" else []

ring = []                                    # (parent, child, score)
if SHOW_RING:
    shown = {i for i, _ in near} | set(likes_for_why)          # never repeat these in the outer ring
    for parent, _ in near[:6]:
        for child, s in neighbours(parent, 3, ALPHA, exclude=shown, mask=FILTER_MASK):
            shown.add(child)
            ring.append((parent, child, s))

all_rows = ([center] if center is not None else []) + seed_rows + [i for i, _ in near] + [c for _, c, _ in ring]
with st.spinner("Fetching posters..."):
    images = fetch_images([int(df.at[i, "MAL_ID"]) for i in all_rows])


def poster(i):
    return images.get(int(df.at[i, "MAL_ID"]), "")


def hover_text(i):
    eps = df.at[i, "Episodes"]
    eps = "?" if pd.isna(eps) else int(eps)
    return f"{display_name(i)}\nScore: {df.at[i, 'Score']}  |  Episodes: {eps}\n{df.at[i, 'Genres']}"


def graph_data():
    """The circles (nodes) and lines (edges) as plain data for the graph component."""
    nodes = {}
    edges = []

    def add(i, size, color):
        if int(df.at[i, "MAL_ID"]) in nodes:          # first one wins, so a circle is never painted over
            return
        node = {"id": int(df.at[i, "MAL_ID"]), "label": display_name(i), "size": float(size),
                "borderWidth": 3, "color": color, "title": hover_text(i)}
        url = poster(i)
        if url:
            node["shape"], node["image"] = "circularImage", url
        else:
            node["shape"] = "dot"
        nodes[node["id"]] = node

    centre_id = None
    if view["mode"] == "taste":
        for sdx in seed_rows:              # green circles = anime you said you liked
            add(sdx, 42, "#3ddc84")
    elif center is not None:
        add(center, 55, "#ff4d4d")
        centre_id = int(df.at[center, "MAL_ID"])
    else:
        centre_id = -1                     # the gold star that stands for what you typed
        nodes[-1] = {"id": -1, "label": view["query"][:40], "shape": "star", "size": 40,
                     "color": "#ffd24d", "title": view["query"]}

    for i, s in near:
        add(i, 30 + 25 * max(s, 0), "#4da6ff")
        # in the taste view each recommendation hangs off the liked anime it comes from
        start = int(df.at[SOURCE[i], "MAL_ID"]) if view["mode"] == "taste" else centre_id
        # line thickness = how strong the match is (fixed scale, not stretched)
        edges.append({"from": start, "to": int(df.at[i, "MAL_ID"]), "width": 1 + 12 * max(s, 0),
                      "title": f"match {s:.2f}" + (f"  |  {WHY[i]}" if i in WHY else "")})
    for parent, child, s in ring:
        add(child, 20, "#888888")
        edges.append({"from": int(df.at[parent, "MAL_ID"]), "to": int(df.at[child, "MAL_ID"]),
                      "color": "#555555", "dashes": True, "width": 1, "title": f"match {s:.2f}"})
    return {"nodes": list(nodes.values()), "edges": edges}


# ---------------------------------------------------------------- page
st.title("Anime similarity graph")
_q = st.text_input("Search for an anime", key="jump_q", placeholder="Type part of a title, e.g. death note")
st.selectbox("Pick from the matches", engine.search_titles(_q), index=None, placeholder="Matches appear here",
             key="jump", on_change=jump)

col_graph, col_side = st.columns([2.2, 1])

with col_graph:
    if view.get("filters"):
        _names = {"max_episodes": "at most {} episodes", "min_episodes": "at least {} episodes",
                  "min_score": "score {} or higher", "anime_type": "type {}", "genres": "genres {}"}
        st.caption("Filters on: " + ", ".join(_names[k].format(v) for k, v in view["filters"].items())
                   + ". Click a circle to clear them.")
    if DEBUG:
        st.code(f"view = {view}\nclick = {st.session_state.get('last_click_t')}\n"
                f"episodes shown = {[None if pd.isna(df.at[i, 'Episodes']) else int(df.at[i, 'Episodes']) for i, _ in near]}")
    if center is not None and engine.low_data(center):
        st.warning("This anime has almost no ratings in the data (maybe announced or very new), "
                   "so these matches use its description only and may be weak.")
    _data = graph_data()
    click = _graph(nodes=_data["nodes"], edges=_data["edges"], height=620, key="anime_graph", default=None)
    if click and click.get("t") != st.session_state.get("last_click_t"):
        st.session_state.last_click_t = click.get("t")      # remember it, so one click is handled once
        row = ROW_OF.get(int(click.get("id", -1)))
        if row is not None:                                  # (the gold star has id -1 and is ignored)
            recentre(row)
            st.rerun()
    st.caption("Click any circle to make it the new centre. The buttons below do the same:")
    cols = st.columns(4)
    for n, (i, _) in enumerate(near):
        cols[n % 4].button(display_name(i), key=f"go_{i}", on_click=recentre, args=(i,), use_container_width=True)

    table = pd.DataFrame([{
        "Title": display_name(i), "Match": round(s, 2), "Why": WHY.get(i, ""),
        "Score": df.at[i, "Score"], "Episodes": df.at[i, "Episodes"],
        "Type": df.at[i, "Type"], "Genres": df.at[i, "Genres"]} for i, s in near])
    if not WHY:
        table = table.drop(columns="Why")
    st.dataframe(table, hide_index=True, use_container_width=True)

with col_side:
    st.subheader("Ask the recommender")
    box = st.container(height=300)
    with box:
        if not st.session_state.chat_log:
            st.caption("Try: 'like Steins;Gate but under 10 episodes', 'cozy romance under 13 episodes', "
                       "'best action movies'. The catalog is from 2020, so newer anime are missing.")
        for role, text in st.session_state.chat_log:
            with st.chat_message(role):
                st.write(text)

    st.subheader("Details")
    if center is not None:
        if poster(center):
            st.image(poster(center), width=170)
        st.markdown(f"**{display_name(center)}**")
        if ENGLISH[center] and NAMES[center] != ENGLISH[center]:
            st.caption(NAMES[center])
        eps = df.at[center, "Episodes"]
        st.write(f"Score: {df.at[center, 'Score']}  |  {df.at[center, 'Type']}  |  "
                 f"{'?' if pd.isna(eps) else int(eps)} episodes")
        st.write(f"Genres: {df.at[center, 'Genres']}")
        if df.at[center, "Studios"]:
            st.write(f"Studio: {df.at[center, 'Studios']}")
        st.caption(df.at[center, "synopsis"][:450])
    elif view["mode"] == "taste":
        st.write("Recommendations from your taste")
        st.caption("Green circles are anime you liked. Each blue circle hangs off the liked anime it is "
                   "closest to. Hover over a line to see why.")
        st.write("Liked: " + ", ".join(LABELS[i] for i in taste_rows("likes_names")))
        if taste_rows("dislikes_names"):
            st.write("Didn't like: " + ", ".join(LABELS[i] for i in taste_rows("dislikes_names")))
    else:
        st.write(f"Search results for: **{view['query']}**")
        st.caption("Click a name under the graph to explore from it.")