"""Cleaning, keyword tagging and relevance filtering for Reddit dumps.

Moved from subreddits.ipynb cell 5486f26a. Behavior changes from that cell, all from
ACSA_PIPELINE.md Stage 0:
  - 0.2: `frisco` removed from san_francisco (and not added to dallas: the data uses it mostly
         for SF); `navi_beep` replaces `beep`; jacksonville added; non-gating `mentions_tesla`.
  - 0.3: funnel records counts after every step (old keys are kept).
  - 0.4: posts/comments may be an iterable of chunks instead of one DataFrame.
  - 0.5: optional monthly totals before the relevance filter.
  - 0.8: works on `author_hash` when the loader has already dropped `author`.
"""
import re

import pandas as pd

from .config import MIN_COMMENT_TOKENS, WINDOW_END, WINDOW_START

# --- Subreddit tiers (lowercase, since Reddit names are case-insensitive) ---
TIERS = {
    "A": ["waymo", "zoox_inc", "avride", "selfdrivingcars", "autonomousvehicles"],
    "B": ["teslamotors", "teslafsd", "electricvehicles", "cars", "futurology", "transit", "fuckcars"],
    "C": ["atlanta", "dallas", "sanantonio", "miami", "orlando", "nashville", "lasvegas",
          "houston", "sanfrancisco", "sandiego", "tampa", "phoenix", "losangeles",
          "charlotte", "denver", "austin", "edenprairie", "grandrapids",
          "bayarea", "asksf", "sfv", "vegas", "vegaslocals", "jacksonville", "tampabay",
          "florida"],   # r/florida is statewide: no SUB_CITY, so its city comes from the text
}
SUB_TIER = {sub: tier for tier, subs in TIERS.items() for sub in subs}
REGISTRY = sorted(SUB_TIER)      # the subreddit set: lowercase, de-duped

# Company-specific subreddits: everything posted there is tagged with that company,
# even if the text never names it ("my ride got stuck today").
SUB_COMPANY = {"waymo": "waymo", "zoox_inc": "zoox", "avride": "avride"}

# City subreddits: everything posted there is tagged with that city.
SUB_CITY = {
    "atlanta": "atlanta", "dallas": "dallas", "sanantonio": "san_antonio", "miami": "miami",
    "orlando": "orlando", "nashville": "nashville", "houston": "houston", "sandiego": "san_diego",
    "tampa": "tampa", "tampabay": "tampa", "phoenix": "phoenix", "charlotte": "charlotte", "denver": "denver",
    "austin": "austin", "edenprairie": "eden_prairie", "grandrapids": "grand_rapids",
    "jacksonville": "jacksonville",
    "sanfrancisco": "san_francisco", "asksf": "san_francisco", "bayarea": "bay_area",
    "losangeles": "los_angeles", "sfv": "los_angeles",   # SFV = San Fernando Valley
    "lasvegas": "las_vegas", "vegas": "las_vegas", "vegaslocals": "las_vegas",
}

# --- Keyword patterns ---
# Each company: (pattern, context). If context is not None, the text must ALSO
# match the context pattern somewhere, which filters out "cruise ship", Tesla stock talk, etc.
COMPANIES = {
    "waymo":          (r"\bwaymos?\b", None),
    "zoox":           (r"\bzoox\b", None),
    "motional":       (r"\bmotional\b", None),
    "avride":         (r"\bavride\b", None),
    "may_mobility":   (r"\bmay mobility\b", None),
    "nuro":           (r"\bnuro\b", None),
    # Jacksonville's NAVI (JTA's Ultimate Urban Circulator, U2C) and Beep shuttles.
    # "Beep" is case-sensitive and excludes "beep boop": lowercase "beep" is almost always the
    # verb ("Waymos that beep while backing up"), and "Beep boop" is bot signatures and robot jokes.
    "navi_beep":      (r"\b(navi|jta|u2c|ultimate urban circulator)\b|(?-i:\bBeep\b)(?!\W{0,3}boop)",
                       r"\b(shuttles?|autonomous|driverless|self[- ]driving|jta|jacksonville)\b"),
    "cruise":         (r"\bcruise\b", r"\b(gm|general motors|robo-?\s?taxis?|driverless|self[- ]driving|autonomous|origin|kyle vogt)\b"),
    "tesla_robotaxi": (r"\b(tesla|cybercabs?)\b", r"\b(robo-?\s?taxis?|cybercabs?|unsupervised|driverless|no (one|driver|safety (driver|monitor)))\b"),
}
COMPANIES = {k: (re.compile(p, re.I), re.compile(c, re.I) if c else None)
             for k, (p, c) in COMPANIES.items()}

# Any Tesla mention, robotaxi or not. Does NOT affect `matched`; lets later stages find
# Tesla discussion that the tesla_robotaxi context gate misses.
TESLA_RE = re.compile(r"\bteslas?\b", re.I)

# Cities named in the text. Abbreviations inside (?-i:...) are case-sensitive,
# so "SF"/"LA" match but "la"/"sf" don't. Suburbs inside a robotaxi service area map to its city.
CITIES = {
    "san_francisco":     r"\bsan francisco\b|\bsan fran\b|(?-i:\bSF\b)",
    "bay_area":          r"\bbay area\b|\bsilicon valley\b|\bsan jose\b|\bpalo alto\b|\bmountain view\b|\boakland\b|\bsunnyvale\b",
    "los_angeles":       r"\blos angeles\b|(?-i:\bLA\b)|\bsanta monica\b|\bwest hollywood\b|\bweho\b|\bsan fernando valley\b",
    "phoenix":           r"\bphoenix\b|(?-i:\bPHX\b)|\bscottsdale\b|\btempe\b|\bchandler\b|\bmesa\b",
    "austin":            r"\baustin\b|(?-i:\bATX\b)",
    "atlanta":           r"\batlanta\b|(?-i:\bATL\b)",
    "las_vegas":         r"\blas vegas\b|\bvegas\b",
    "miami":             r"\bmiami\b",
    # "frisco" is in neither city: in this data it mostly means San Francisco slang, sometimes Frisco, TX.
    "dallas":            r"\bdallas\b|(?-i:\bDFW\b)",
    "houston":           r"\bhouston\b",
    "san_antonio":       r"\bsan antonio\b",
    "san_diego":         r"\bsan diego\b",
    "orlando":           r"\borlando\b",
    "tampa":             r"\btampa\b",
    "jacksonville":      r"\bjacksonville\b|(?-i:\bJAX\b)",
    "nashville":         r"\bnashville\b",
    "charlotte":         r"\bcharlotte\b",
    "denver":            r"\bdenver\b",
    "eden_prairie":      r"\beden prairie\b",
    "grand_rapids":      r"\bgrand rapids\b",
}
CITIES = {k: re.compile(p, re.I) for k, p in CITIES.items()}

# Generic AV terms. Any match sets `general_term`; the names are used as keyword tags.
GENERAL_TERMS = {
    "robotaxi":     r"\brobo-?\s?taxis?\b",
    "driverless":   r"\bdriverless\b",
    "self_driving": r"\bself[- ]driving\b",
    "autonomous":   r"\bautonomous (cars?|vehicles?|taxis?|shuttles?|rides?)\b",
    "no_driver":    r"\bno one (in|behind|at) the wheel\b|\bempty driver'?s? seat\b",
}
GENERAL_RE = re.compile("|".join(GENERAL_TERMS.values()), re.I)
GENERAL_TERMS = {k: re.compile(p, re.I) for k, p in GENERAL_TERMS.items()}
AV_RE = re.compile(r"\bAVs?\b")  # case-sensitive on purpose: avoids "av", "Av."

BOTS = {"AutoModerator", "WaymoBot", "[deleted]"}
DELETED_AUTHOR = "[deleted]"
DEAD_TEXT = {"[removed]", "[deleted]", ""}
# Text overwritten by the Redact tool ("This post was mass deleted and anonymized with Redact",
# "mass edited with https://redact.dev/"). Doesn't match ordinary "redacted".
REDACT_RE = re.compile(r"redact\.dev|(?:mass (?:deleted|edited)|anonymized)(?: and anonymized)? with \[?redact\b", re.I)
# Referral spam ("Tesla invite code", "Waymo One invite codes"). Dropped from posts in every tier.
INVITE_CODE_RE = re.compile(r"\binvite[- ]?codes?\b", re.I)

# Raw columns kept when reading dumps in chunks (everything else is dropped to save memory).
POST_RAW_COLS = ["id", "subreddit", "author", "created_utc", "title", "selftext", "is_self",
                 "removed_by_category", "stickied", "distinguished", "crosspost_parent",
                 "score", "upvote_ratio", "num_comments", "permalink", "domain", "post_hint",
                 "link_flair_text", "locked", "url"]
COMMENT_RAW_COLS = ["id", "subreddit", "author", "created_utc", "body", "link_id", "parent_id",
                    "link_title", "score", "controversiality", "is_submitter", "distinguished",
                    "stickied", "permalink"]


def tag(text):
    """Return (companies_mentioned, has_general_term) for one piece of text."""
    if not isinstance(text, str):
        return [], False
    companies = [name for name, (pat, ctx) in COMPANIES.items()
                 if pat.search(text) and (ctx is None or ctx.search(text))]
    general = bool(GENERAL_RE.search(text) or AV_RE.search(text))
    return companies, general


def keywords(text):
    """Names of the keywords in one piece of text: companies (as in `tag`), then generic terms.

    Non-empty exactly when `tag` finds a company or a general term.
    """
    if not isinstance(text, str):
        return []
    found = tag(text)[0]
    found += [name for name, pat in GENERAL_TERMS.items() if pat.search(text)]
    if AV_RE.search(text):
        found.append("av")
    return found


def tag_cities(text):
    """Return the list of cities named in one piece of text."""
    if not isinstance(text, str):
        return []
    return [name for name, pat in CITIES.items() if pat.search(text)]


def _col(df, name, default):
    """Get a column, or a Series of `default` if the dump doesn't have it."""
    return df[name] if name in df.columns else pd.Series(default, index=df.index)


def _with_sub(found, sub_value):
    """Add the subreddit's tag to a list of tags found in the text, without duplicates."""
    return found.map(lambda tags: tags if sub_value is None or sub_value in tags else [sub_value, *tags])


def _apply_tags(df, sub):
    tags = df["text"].map(tag)
    df["text_companies"] = tags.str[0]           # companies named in the text itself
    df["sub_company"] = SUB_COMPANY.get(sub)     # company from the subreddit, or None
    df["companies"] = _with_sub(df["text_companies"], SUB_COMPANY.get(sub))
    df["text_cities"] = df["text"].map(tag_cities)
    df["sub_city"] = SUB_CITY.get(sub)
    df["cities"] = _with_sub(df["text_cities"], SUB_CITY.get(sub))
    df["general_term"] = tags.str[1]
    df["mentions_tesla"] = df["text"].str.contains(TESLA_RE)
    # Cities don't count toward relevance: a city name alone doesn't make text about robotaxis.
    df["matched"] = df["companies"].str.len().gt(0) | df["general_term"]
    return df


# --- Author handling: raw names, or hashes when the loader already dropped `author` ---

def _authors(df):
    """Return (author series, bot set, deleted-author value) for raw or hashed authors."""
    if "author" in df.columns:
        return df["author"], BOTS, DELETED_AUTHOR
    from .privacy import hash_one
    return df["author_hash"], {hash_one(b) for b in BOTS}, hash_one(DELETED_AUTHOR)


def _author_key(df):
    return "author" if "author" in df.columns else "author_hash"


# --- Funnel helpers ---

def _add(funnel, key, n):
    funnel[key] = funnel.get(key, 0) + int(n)


def _chunks(obj):
    """A DataFrame is one chunk; anything else is treated as an iterable of chunks."""
    return [obj] if isinstance(obj, pd.DataFrame) else obj


def _concat(frames, single):
    if single:
        return frames[0]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --- Row-wise cleaning (safe to run chunk by chunk) ---

def _clean_posts_rowwise(p, funnel):
    _add(funnel, "posts_raw", len(p))
    p = p[_col(p, "removed_by_category", None).isna()]
    p = p[~p["selftext"].fillna("").isin({"[removed]", "[deleted]"})]
    _add(funnel, "posts_after_dead", len(p))
    text = p["title"].fillna("") + " " + p["selftext"].fillna("")
    p = p[~text.str.contains(REDACT_RE)]
    _add(funnel, "posts_after_redact", len(p))
    p = p[~text.loc[p.index].str.contains(INVITE_CODE_RE)]
    _add(funnel, "posts_after_invite_code", len(p))
    authors, bots, deleted = _authors(p)
    _add(funnel, "posts_deleted_author", authors.eq(deleted).sum())
    p = p[~authors.isin(bots)]
    _add(funnel, "posts_after_bots", len(p))
    p = p[~_col(p, "stickied", False).fillna(False).astype(bool)]
    p = p[_col(p, "distinguished", None).isna()]
    _add(funnel, "posts_after_distinguished", len(p))
    p = p[_col(p, "crosspost_parent", None).isna()]
    _add(funnel, "posts_after_crosspost", len(p))
    return p


def _clean_comments_rowwise(c, funnel):
    _add(funnel, "comments_raw", len(c))
    c = c[~c["body"].fillna("").str.strip().isin(DEAD_TEXT)]
    _add(funnel, "comments_after_dead", len(c))
    c = c[~c["body"].fillna("").str.contains(REDACT_RE)]
    _add(funnel, "comments_after_redact", len(c))
    authors, bots, deleted = _authors(c)
    _add(funnel, "comments_deleted_author", authors.eq(deleted).sum())
    c = c[~authors.isin(bots)]
    _add(funnel, "comments_after_bots", len(c))
    c = c[_col(c, "distinguished", None).isna()]
    _add(funnel, "comments_after_distinguished", len(c))
    return c


def _monthly(df, kind, sub):
    return (df["created"].dt.to_period("M").dt.to_timestamp()
            .value_counts().rename(f"n_{kind}").rename_axis("month").reset_index()
            .assign(subreddit=sub))


def filter_subreddit(posts, comments=None, tier=None,
                     start=WINDOW_START, end=WINDOW_END, min_comment_tokens=MIN_COMMENT_TOKENS,
                     return_monthly=False):
    """Clean and relevance-filter one subreddit's posts (and optionally comments).

    `posts` / `comments` are DataFrames, or iterables of DataFrame chunks for large dumps.
    Tier A: keep everything that survives cleaning.
    Tier B/C: keep posts that mention a company (with context) or a general term;
              keep comments that match themselves OR sit under a matched post.
    Company and city subreddits (SUB_COMPANY, SUB_CITY) add their tag to every row.
    Returns (posts, comments, funnel), plus a monthly-totals DataFrame if return_monthly.
    The monthly totals are counted after cleaning and windowing, before the relevance filter.
    """
    funnel = {}

    # --- Clean posts: row-wise steps per chunk, then dedupe/window on the whole sub ---
    single = isinstance(posts, pd.DataFrame)
    p = _concat([_clean_posts_rowwise(ch.copy(), funnel) for ch in _chunks(posts)], single)
    if p.empty:
        raise ValueError("No posts survived cleaning; cannot infer subreddit")
    sub = str(p["subreddit"].iloc[0]).lower()
    tier = tier or SUB_TIER.get(sub)
    if tier is None:
        raise ValueError(f"r/{sub} has no tier; pass tier='A'/'B'/'C'")
    funnel = {"subreddit": sub, "tier": tier, **funnel}

    p = p.drop_duplicates(subset=["title", "selftext"])
    funnel["posts_after_dedupe"] = funnel["posts_clean"] = len(p)

    p["created"] = pd.to_datetime(p["created_utc"], unit="s")
    p = p[(p["created"] >= start) & (p["created"] < end)].copy()
    funnel["posts_in_window"] = len(p)
    monthly = [_monthly(p, "posts", sub)]

    p["text"] = (p["title"].fillna("") + "\n\n" + p["selftext"].fillna("")).str.strip()
    p["is_link_post"] = ~_col(p, "is_self", True).astype(bool) | p["selftext"].fillna("").eq("")
    p["tier"] = tier
    p = _apply_tags(p, sub)
    if tier != "A":
        p = p[p["matched"]]
    funnel["posts_kept"] = len(p)

    if comments is None:
        out = (p, None, funnel)
        return (*out, _merge_monthly(monthly)) if return_monthly else out

    # --- Clean comments ---
    single = isinstance(comments, pd.DataFrame)
    c = _concat([_clean_comments_rowwise(ch.copy(), funnel) for ch in _chunks(comments)], single)
    c = c.drop_duplicates(subset=[_author_key(c), "body"])
    funnel["comments_after_dedupe"] = len(c)
    c["created"] = pd.to_datetime(c["created_utc"], unit="s")
    c = c[(c["created"] >= start) & (c["created"] < end)].copy()
    funnel["comments_after_window"] = len(c)
    monthly.append(_monthly(c, "comments_any_length", sub))
    c = c[c["body"].str.split().str.len() >= min_comment_tokens].copy()
    funnel["comments_after_min_tokens"] = funnel["comments_clean"] = len(c)
    monthly.append(_monthly(c, "comments", sub))

    c["text"] = c["body"]
    c["tier"] = tier
    c = _apply_tags(c, sub)
    c["post_id"] = c["link_id"].str.removeprefix("t3_")
    c["via_thread"] = c["post_id"].isin(set(p["id"]))
    if tier != "A":
        c = c[c["matched"] | c["via_thread"]]
    funnel["comments_kept"] = len(c)

    out = (p, c, funnel)
    return (*out, _merge_monthly(monthly)) if return_monthly else out


def _merge_monthly(parts):
    out = parts[0]
    for part in parts[1:]:
        out = out.merge(part, on=["subreddit", "month"], how="outer")
    count_cols = [col for col in out.columns if col.startswith("n_")]
    out[count_cols] = out[count_cols].fillna(0).astype(int)
    return out.sort_values("month").reset_index(drop=True)
