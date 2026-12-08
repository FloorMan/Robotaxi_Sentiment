"""Stage 0 pipeline: inventory -> per-subreddit filtering (cached) -> 00_units.parquet.

Run from the notebook, or from the Research folder with `python -m src.stage0`.
Raw JSONL files are only read, never modified.
"""
import json
import re

import pandas as pd

from .config import (CHUNKSIZE, CONTEXT_MAX_CHARS, DATA, EVENTS_CSV, FLORIDA_CITIES, PROCESSED,
                     STAGE0_CACHE)
from .events import add_phase_columns, load_events, primary_city, write_events_template
from .filtering import COMMENT_RAW_COLS, POST_RAW_COLS, REGISTRY, SUB_TIER, filter_subreddit
from .privacy import hash_authors
from .textnorm import n_tokens, normalize_text
from .threads import build_threads

# Bump when filtering/context logic changes, so cached subreddits are rebuilt.
STAGE0_VERSION = "0.1"

UNIT_COLS = [
    "unit_id", "unit_type", "subreddit", "tier", "created", "month", "author_hash",
    "text", "text_clean", "n_tokens", "short_after_clean",
    "post_id", "parent_id", "post_title", "post_text", "parent_text",
    "score", "controversiality", "is_submitter", "is_link_post",
    "companies", "text_companies", "sub_company", "mentions_tesla",
    "cities", "text_cities", "sub_city", "primary_city",
    "general_term", "matched", "via_thread",
    "waymo_phase", "tesla_phase", "months_since_waymo_public", "months_since_tesla_public",
    "permalink",
]


# --- 0.4 Inventory ---

def find_files(data=DATA):
    """Map lowercase subreddit -> {'posts': Path, 'comments': Path} for files in DATA."""
    found = {}
    for path in data.glob("r_*_*.jsonl"):
        m = re.fullmatch(r"r_(.+)_(posts|comments)\.jsonl", path.name)
        if m:
            found.setdefault(m.group(1).lower(), {})[m.group(2)] = path
    return found


def inventory(data=DATA):
    files = find_files(data)
    rows = []
    for sub in REGISTRY:
        f = files.get(sub, {})
        rows.append({
            "subreddit": sub, "tier": SUB_TIER[sub],
            "posts_file": f["posts"].name if "posts" in f else None,
            "posts_mb": round(f["posts"].stat().st_size / 1e6, 1) if "posts" in f else None,
            "comments_file": f["comments"].name if "comments" in f else None,
            "comments_mb": round(f["comments"].stat().st_size / 1e6, 1) if "comments" in f else None,
        })
    inv = pd.DataFrame(rows)
    has_p, has_c = inv["posts_file"].notna(), inv["comments_file"].notna()
    inv["status"] = "missing"
    inv.loc[has_p & has_c, "status"] = "posts + comments"
    inv.loc[has_p & ~has_c, "status"] = "posts only"
    inv.loc[~has_p & has_c, "status"] = "comments only"
    return inv


# --- Loading ---

def iter_jsonl(path, columns, chunksize=CHUNKSIZE):
    """Yield chunks with only `columns`; usernames are hashed and dropped immediately."""
    for chunk in pd.read_json(path, lines=True, chunksize=chunksize):
        chunk = chunk[[col for col in columns if col in chunk.columns]].copy()
        if "author" in chunk.columns:
            chunk["author_hash"] = hash_authors(chunk["author"])
            chunk = chunk.drop(columns="author")
        yield chunk


def _lookup(path, ids, cols):
    """Rows of a raw dump whose id is in `ids` (no cleaning), first occurrence per id."""
    parts = [ch.loc[ch["id"].isin(ids), [c for c in cols if c in ch.columns]]
             for ch in pd.read_json(path, lines=True, chunksize=CHUNKSIZE)]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=cols).set_index("id")
    return pd.concat(parts).drop_duplicates("id").set_index("id")


def _clip(s):
    return s.fillna("").str.slice(0, CONTEXT_MAX_CHARS)


# --- 0.7 Context columns ---

def add_context(c, posts_path, comments_path):
    """post_title / post_text / parent_text for comments, from the RAW dumps (no filtering)."""
    posts = _lookup(posts_path, set(c["post_id"]), ["id", "title", "selftext"])
    post_title = posts["title"].map(normalize_text)
    post_text = _clip(posts["selftext"].map(normalize_text))
    c["post_title"] = c["post_id"].map(post_title)
    c["post_text"] = c["post_id"].map(post_text)
    # Fall back to the comment's own link_title when the post isn't in the posts dump.
    if "link_title" in c.columns:
        missing = c["post_title"].isna() & c["link_title"].notna()
        c.loc[missing, "post_title"] = c.loc[missing, "link_title"].map(normalize_text)

    parent_ids = c["parent_id"].where(c["parent_id"].str.startswith("t1_")).dropna().str[3:]
    parents = _lookup(comments_path, set(parent_ids), ["id", "body"])
    parent_text = _clip(parents["body"].map(normalize_text))

    top_level = c["parent_id"].str.startswith("t3_")
    thread = (c["post_title"].fillna("") + "\n\n" + c["post_text"].fillna("")).str.strip()
    c["parent_text"] = None
    c.loc[top_level, "parent_text"] = thread[top_level].replace("", None)
    c.loc[~top_level, "parent_text"] = c.loc[~top_level, "parent_id"].str[3:].map(parent_text)
    return c


# --- Per-subreddit processing (cached) ---

def _cache_paths(sub):
    base = STAGE0_CACHE / sub
    return {k: base.with_name(f"{sub}_{k}{ext}") for k, ext in
            [("posts", ".parquet"), ("comments", ".parquet"), ("monthly", ".parquet"), ("funnel", ".json")]}

def _cache_is_fresh(paths, files):
    """Reuse the cache unless the version changed or a raw dump is newer than it.
    A dump deleted since the cache was built (waymo, selfdrivingcars) never forces a rebuild."""
    if not paths["funnel"].exists():
        return False
    funnel = json.loads(paths["funnel"].read_text())
    built = paths["funnel"].stat().st_mtime
    return (funnel.get("stage0_version") == STAGE0_VERSION
            and all(p.stat().st_mtime <= built for p in files.values()))


def process_subreddit(sub, force=False, verbose=True):
    """Filter one subreddit from its raw dumps and cache the result. Returns (posts, comments, funnel)."""
    files = find_files().get(sub, {})
    paths = _cache_paths(sub)
    if not force and _cache_is_fresh(paths, files):
        funnel = json.loads(paths["funnel"].read_text())
        if funnel.get("stage0_version") == STAGE0_VERSION:
            c = pd.read_parquet(paths["comments"]) if paths["comments"].exists() else None
            return pd.read_parquet(paths["posts"]), c, funnel

    
    if "posts" not in files:
        raise FileNotFoundError(f"No posts dump for r/{sub} in {DATA}")
    if verbose:
        print(f"r/{sub}: filtering {files['posts'].name}"
              + (f" + {files['comments'].name}" if "comments" in files else " (no comments file)"))

    comments_iter = iter_jsonl(files["comments"], COMMENT_RAW_COLS) if "comments" in files else None
    p, c, funnel, monthly = filter_subreddit(iter_jsonl(files["posts"], POST_RAW_COLS),
                                             comments_iter, return_monthly=True)
    if c is not None:
        c = add_context(c, files["posts"], files["comments"])
        funnel["comments_with_post_title"] = int(c["post_title"].notna().sum())
        funnel["comments_with_parent_text"] = int(c["parent_text"].notna().sum())
    funnel["has_comments_file"] = "comments" in files
    funnel["stage0_version"] = STAGE0_VERSION

    STAGE0_CACHE.mkdir(parents=True, exist_ok=True)
    p.to_parquet(paths["posts"], index=False)
    if c is not None:
        c.to_parquet(paths["comments"], index=False)
    elif paths["comments"].exists():
        paths["comments"].unlink()
    monthly.to_parquet(paths["monthly"], index=False)
    paths["funnel"].write_text(json.dumps(funnel, indent=2))
    return p, c, funnel


# --- 0.10 Unified units table ---

def _post_units(p):
    p = p[~p["is_link_post"]].copy()          # link-only posts are thread context, not units
    p["unit_id"] = "t3_" + p["id"]
    p["unit_type"] = "post"
    p["post_id"] = p["id"]
    p["parent_id"] = None
    p["post_title"] = p["title"].map(normalize_text)
    p["post_text"] = _clip(p["selftext"].map(normalize_text))
    p["parent_text"] = None
    p["controversiality"] = pd.NA
    p["is_submitter"] = pd.NA
    p["via_thread"] = False
    return p


def _comment_units(c):
    c = c.copy()
    c["unit_id"] = "t1_" + c["id"]
    c["unit_type"] = "comment"
    c["is_link_post"] = pd.NA
    return c


def _fix_dtypes(units):
    """Chunks mix True/False with 0.0/1.0 and NaN; give those columns explicit nullable types."""
    units = units.copy()
    for col in ["is_submitter", "is_link_post", "via_thread", "general_term", "matched",
                "mentions_tesla", "short_after_clean"]:
        units[col] = units[col].map(lambda v: pd.NA if pd.isna(v) else bool(v)).astype("boolean")
    for col in ["score", "controversiality"]:
        units[col] = pd.to_numeric(units[col], errors="coerce").astype("Int64")
    return units


def _finish_units(frames, events_path=EVENTS_CSV):
    """Post and comment unit frames -> one table with UNIT_COLS, cleaned text and phases."""
    units = pd.concat(frames, ignore_index=True)
    units["subreddit"] = units["subreddit"].str.lower()
    units["month"] = units["created"].dt.to_period("M").dt.to_timestamp()
    units["text_clean"] = units["text"].map(normalize_text)
    units["n_tokens"] = n_tokens(units["text_clean"])
    units["short_after_clean"] = (units["n_tokens"] < 5) & (n_tokens(units["text"]) >= 5)
    units["primary_city"] = primary_city(units)

    write_events_template(events_path)
    units = add_phase_columns(units, load_events(events_path))
    return _fix_dtypes(units[UNIT_COLS])


def build_units(subs, events_path=EVENTS_CSV):
    """Combine cached subreddits into one row per unit, with phases from events.csv."""
    frames, funnels, monthly = [], [], []
    for sub in subs:
        p, c, funnel = process_subreddit(sub)
        funnels.append(funnel)
        monthly.append(pd.read_parquet(_cache_paths(sub)["monthly"]))
        frames.append(_post_units(p))
        if c is not None:
            frames.append(_comment_units(c))

    units = _finish_units(frames, events_path)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    units.to_parquet(PROCESSED / "00_units.parquet", index=False)
    funnel_df = pd.DataFrame(funnels).set_index("subreddit")
    funnel_df.to_csv(PROCESSED / "00_funnel.csv")
    monthly_df = pd.concat(monthly, ignore_index=True)
    # Subreddits without a comments dump have no comment counts: <NA>, not 0.
    count_cols = [c for c in monthly_df.columns if c.startswith("n_")]
    monthly_df[count_cols] = monthly_df[count_cols].astype("Int64")
    monthly_df = monthly_df[["subreddit", "month", *count_cols]]
    monthly_df.to_parquet(PROCESSED / "00_monthly_totals.parquet", index=False)
    return units, funnel_df, monthly_df


def rebuild_units(unit_ids, subs, start, end, events_path=EVENTS_CSV, verbose=True):
    """Rebuild the units in `unit_ids` from the raw dumps of `subs`, filtered, tagged and given
    context exactly as for 00_units, but with the window [start, end) instead of the config window.

    For labels made under an earlier, wider window, whose units 00_units no longer has. Only reads
    the raw dumps: 00_units and the Stage 0 cache are left alone. Ids that aren't in the dumps
    (e.g. comments missing from a re-downloaded dump) or that the filter now drops are left out.
    Returns (units, posts): posts are the cleaned posts of those units' threads, link posts
    included, for build_threads(units, posts).
    """
    ids = set(unit_ids)
    files = find_files()
    frames, posts = [], []
    for sub in subs:
        if "posts" not in files.get(sub, {}):
            raise FileNotFoundError(f"No posts dump for r/{sub} in {DATA}")
        f = files[sub]
        if verbose:
            print(f"r/{sub}: filtering {f['posts'].name}"
                  + (f" + {f['comments'].name}" if "comments" in f else "") + f" for {start} to {end}")
        comments_iter = iter_jsonl(f["comments"], COMMENT_RAW_COLS) if "comments" in f else None
        p, c, _ = filter_subreddit(iter_jsonl(f["posts"], POST_RAW_COLS), comments_iter,
                                   start=start, end=end)
        if c is not None:
            c = c[("t1_" + c["id"]).isin(ids)].copy()
            if len(c):
                frames.append(_comment_units(add_context(c, f["posts"], f["comments"])))
        pu = _post_units(p)
        frames.append(pu[pu["unit_id"].isin(ids)])
        thread_ids = set(frames[-1]["post_id"]) | (set(c["post_id"]) if c is not None else set())
        posts.append(p[p["id"].isin(thread_ids)])

    units = _finish_units([fr for fr in frames if len(fr)], events_path)
    if verbose:
        print(f"Rebuilt {len(units):,} of {len(ids):,} units")
    return units, pd.concat(posts, ignore_index=True)


def city_month_counts(units, cities=(*FLORIDA_CITIES, "san_francisco")):
    """Checkpoint 0 table: unit counts by primary city x month."""
    u = units[units["primary_city"].isin(cities)]
    return (u.pivot_table(index="month", columns="primary_city", values="unit_id",
                          aggfunc="count", fill_value=0)
            .reindex(columns=[c for c in cities if c in set(u["primary_city"])]))


def run(force=False):
    inv = inventory()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    inv.to_csv(PROCESSED / "00_inventory.csv", index=False)
    available = inv.loc[inv["posts_file"].notna(), "subreddit"].tolist()
    for sub in available:
        process_subreddit(sub, force=force)
    units, funnel, monthly = build_units(available)
    build_threads(units)                      # 00_threads.parquet, kept in step with 00_units
    return inv, units, funnel, monthly


if __name__ == "__main__":
    import sys
    inv, units, funnel, monthly = run(force="--force" in sys.argv)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(inv[inv["status"] != "posts + comments"].to_string(index=False))
    print(funnel.T.to_string())
    print(units.groupby(["subreddit", "unit_type"]).size())
    print(city_month_counts(units).to_string())
