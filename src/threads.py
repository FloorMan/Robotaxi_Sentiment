"""Thread table: one row per post that has at least one unit -> 00_threads.parquet.

A thread is one post plus every comment under it, keyed by post_id. Post-level fields come from
the Stage 0 post cache, which includes link posts: they are thread context, not units. Comments
whose post was filtered out of the cache (removed, stickied, outside the window) still get a
thread row, built from the post_title / post_text that Stage 0 looked up for those comments.

Run from the Research folder with `python -m src.threads` (after `python -m src.stage0`).
"""
import pandas as pd

from .config import PROCESSED, STAGE0_CACHE
from .events import primary_city
from .filtering import _apply_tags
from .textnorm import normalize_text

THREAD_COLS = [
    "post_id", "subreddit", "tier", "post_created", "post_title", "post_text",
    "url", "permalink", "domain", "link_flair_text",
    "post_score", "upvote_ratio", "num_comments",
    "post_is_unit", "is_link_post", "post_in_cache",
    "post_companies", "post_cities", "post_primary_city", "post_general_term", "post_mentions_tesla",
    "thread_companies", "thread_cities",
    "n_comments_kept", "n_top_level", "n_replies", "n_orphan_replies",
    "first_comment", "last_comment",
]
POST_TAG_COLS = ["companies", "cities", "text_cities", "sub_city", "general_term", "mentions_tesla"]


def load_cached_posts(cache=STAGE0_CACHE):
    """All cleaned posts from the Stage 0 cache, link posts included."""
    return pd.concat([pd.read_parquet(f) for f in sorted(cache.glob("*_posts.parquet"))],
                     ignore_index=True)


def _comment_counts(comments):
    """Per post_id: comments kept, top-level comments, replies whose parent comment was filtered out."""
    is_top = comments["parent_id"].str.startswith("t3_")
    orphan = ~is_top & ~comments["parent_id"].isin(set(comments["unit_id"]))
    return (comments.assign(top=is_top, orphan=orphan)
            .groupby("post_id")
            .agg(n_comments_kept=("unit_id", "size"), n_top_level=("top", "sum"),
                 n_orphan_replies=("orphan", "sum"),
                 first_comment=("created", "min"), last_comment=("created", "max")))


def _post_tags(t, cached, in_cache):
    """Stage 0 tags for each thread's post. Cached posts keep the tags Stage 0 gave them; posts
    Stage 0 filtered out are tagged the same way from their looked-up title and text."""
    parts = [cached.loc[in_cache, POST_TAG_COLS]]
    for sub, g in t.loc[~in_cache].groupby("subreddit"):
        g = g.assign(text=(g["post_title"].fillna("") + "\n\n" + g["post_text"].fillna("")).str.strip())
        parts.append(_apply_tags(g, sub)[POST_TAG_COLS])
    tags = pd.concat(parts).reindex(t.index)
    tags["primary_city"] = primary_city(tags)
    return tags


def _thread_tags(comments, col, post_tags):
    """Tags named anywhere in the thread (the post + its kept comments), most frequent first."""
    s = (pd.concat([post_tags, comments.set_index("post_id")[col]])
         .explode().dropna().rename("tag").rename_axis("post_id"))
    tags = s.groupby(level=0).value_counts().reset_index().groupby("post_id")["tag"].agg(list)
    return tags.reindex(post_tags.index).map(lambda v: v if isinstance(v, list) else [])


def build_threads(units=None, posts=None, out=PROCESSED / "00_threads.parquet"):
    """One row per post_id in `units`, with post info and comment counts. Writes `out` unless None."""
    if units is None:
        units = pd.read_parquet(PROCESSED / "00_units.parquet")
    if posts is None:
        posts = load_cached_posts()
    comments = units[units["unit_type"] == "comment"]

    # The post row first (if the post is a unit), else the thread's first comment
    t = (units.sort_values("unit_type", ascending=False, kind="stable")
         .drop_duplicates("post_id")
         .set_index("post_id")[["subreddit", "tier", "post_title", "post_text"]])

    cached = posts.set_index("id").reindex(t.index)
    in_cache = t.index.isin(posts["id"])
    # Full post text from the cache; units only carry it clipped to CONTEXT_MAX_CHARS
    t.loc[in_cache, "post_title"] = cached.loc[in_cache, "title"].map(normalize_text)
    t.loc[in_cache, "post_text"] = cached.loc[in_cache, "selftext"].map(normalize_text)
    t["post_created"] = cached["created"]
    for col in ["url", "permalink", "domain", "link_flair_text", "upvote_ratio", "num_comments"]:
        t[col] = cached[col]
    t["post_score"] = cached["score"]
    t["post_is_unit"] = t.index.isin(units.loc[units["unit_type"] == "post", "post_id"])
    t["is_link_post"] = cached["is_link_post"]
    t["post_in_cache"] = in_cache

    tags = _post_tags(t, cached, in_cache)
    t["post_companies"], t["post_cities"] = tags["companies"], tags["cities"]
    t["post_primary_city"] = tags["primary_city"]
    t["post_general_term"] = tags["general_term"].astype("boolean")
    t["post_mentions_tesla"] = tags["mentions_tesla"].astype("boolean")
    t["thread_companies"] = _thread_tags(comments, "companies", t["post_companies"])
    t["thread_cities"] = _thread_tags(comments, "cities", t["post_cities"])

    t = t.join(_comment_counts(comments))
    count_cols = ["n_comments_kept", "n_top_level", "n_orphan_replies"]
    t[count_cols] = t[count_cols].fillna(0).astype(int)
    t["n_replies"] = t["n_comments_kept"] - t["n_top_level"]

    t = t.reset_index()[THREAD_COLS]
    t["is_link_post"] = t["is_link_post"].astype("boolean")
    for col in ["post_score", "num_comments"]:
        t[col] = t[col].astype("Int64")
    t = t.sort_values(["subreddit", "post_created", "post_id"]).reset_index(drop=True)

    check_threads(t, units)
    if out is not None:
        t.to_parquet(out, index=False)
    return t


def check_threads(threads, units):
    """Raise AssertionError if the thread table doesn't line up with the units table."""
    comments = units[units["unit_type"] == "comment"]
    assert threads["post_id"].is_unique, "duplicate post_id"
    assert set(threads["post_id"]) == set(units["post_id"]), "threads and units disagree on post_ids"
    assert threads["n_comments_kept"].sum() == len(comments), "comment counts don't add up"
    assert threads["post_is_unit"].sum() == (units["unit_type"] == "post").sum(), "post units missing"
    assert units.groupby("post_id")["subreddit"].nunique().max() == 1, "a post_id spans subreddits"
    assert not (threads["post_is_unit"] & ~threads["post_in_cache"]).any(), "post unit not in cache"
    assert not (threads["post_is_unit"] & threads["is_link_post"].fillna(False)).any(), "link post is a unit"
    assert not (threads["first_comment"] < threads["post_created"]).any(), "comment older than its post"
    assert (threads["post_is_unit"] | threads["n_comments_kept"].gt(0)).all(), "thread with no units"
    assert threads["post_primary_city"].notna().all(), "post without primary_city"
    for post_col, thread_col in [("post_companies", "thread_companies"), ("post_cities", "thread_cities")]:
        assert all(set(p) <= set(th) for p, th in zip(threads[post_col], threads[thread_col])), \
            f"{thread_col} is missing a {post_col} tag"


if __name__ == "__main__":
    threads = build_threads()
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"{len(threads):,} threads saved to 00_threads.parquet")
    print(threads.groupby("subreddit").agg(
        threads=("post_id", "size"), post_units=("post_is_unit", "sum"),
        not_in_cache=("post_in_cache", lambda s: (~s).sum()),
        comments=("n_comments_kept", "sum"), orphans=("n_orphan_replies", "sum")).to_string())
