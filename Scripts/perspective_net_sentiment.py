"""Poster figures: net sentiment by perspective (rider, driver, pedestrian, ...).

Figure P1  perspective_net_sentiment_poster.png
    City subreddits pooled: each perspective's share of negative and positive mentions (diverging bars) and its net
    sentiment (positive minus negative, in points).
Figure P2  perspective_launch_net_sentiment_poster.png
    Net sentiment of each perspective before (hollow) and after (filled) robotaxis launched in Florida (Miami, Orlando,
    Tampa pooled), with Austin and San Francisco (no local launch, split at the same dates) in gray below.

Loads and splits the data the same way as ABSA_Clustering.ipynb (cells 3-5, 40-41), with the same colors, so it runs
without the clustering step. Run from anywhere: python Scripts/perspective_net_sentiment.py
"""
import sys
from pathlib import Path

# Outside Jupyter, run with the conda env activated (`conda activate research`): without its Library\bin on PATH,
# numpy's MKL DLLs fail to load and Python exits silently with code 127 (Windows error 0xc06d007f).
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA, PROCESSED, WINDOW_START  # noqa: E402
from src.events import events_from_log  # noqa: E402
from src.filtering import SUB_CITY  # noqa: E402

FIG_DIR = ROOT / "Scripts" / "figures"

# --- Style (same as the notebook's sentiment figures) ---
SENT_ORDER = ["negative", "mixed", "neutral", "positive"]
SENT_COLORS = {"negative": "#e34948", "mixed": "#9d9c97", "neutral": "#d4d3cf", "positive": "#2a78d6"}
TEXT, MUTED, RULE = "#0b0b0b", "#52514e", "#e4e3df"
FONT = {"title": 17, "label": 15, "value": 15, "note": 11.5}
PERSPECTIVE_NAMES = {"rider": "Rider", "driver": "Driver", "pedestrian": "Pedestrian", "other": "Other",
                     "none": "None stated"}
PERSPECTIVE_ORDER = ["rider", "none", "other", "pedestrian", "driver"]   # P1 is re-sorted by net sentiment
PREPOST_PERSPECTIVES = ["rider", "driver", "pedestrian"]
ALL = "all"
THIN = 50                   # groups with fewer mentions than this on either side get an asterisk

# --- Launch split (notebook cell 40) ---
LAUNCH_PHASES = ["early_access", "public"]
LAUNCH_CITIES = ["miami", "orlando", "tampa"]
COMPARISON_CITIES = ["austin", "san_francisco"]


def load_aspects():
    """One row per (unit, aspect) with the unit's subreddit and date, as in notebook cells 3-5."""
    models = ["gpt-4.1-mini-2025-04-14", "qwen3.5-9b"]
    labeled = pd.concat([pd.read_parquet(DATA / f"all_units_{m}.parquet") for m in models], ignore_index=True)
    labeled = labeled.drop_duplicates(subset=["unit_id"], keep="first")
    labeled = labeled[labeled["relevance"] != "off_topic"]
    fields = ["aspect", "reason", "target", "perspective", "sentiment"]
    a = labeled.explode("aspects").dropna(subset=["aspects"]).reset_index(drop=True)
    a = pd.concat([a.drop(columns="aspects"), pd.DataFrame(a["aspects"].tolist(), columns=fields)], axis=1)
    cols = ["unit_id", "subreddit", "created"]
    units = pd.concat([pd.read_parquet(PROCESSED / "00_units.parquet", columns=cols),
                       pd.read_parquet(PROCESSED / "00_units_prewindow.parquet", columns=cols)], ignore_index=True)
    a = a.merge(units, on="unit_id", how="left", validate="many_to_one")
    a["sub_city"] = a["subreddit"].map(SUB_CITY)
    a["polarity"] = a["sentiment"].map({"positive": 1.0, "negative": -1.0}).fillna(0.0)
    return a


def net(df):
    return df["polarity"].mean() * 100 if len(df) else np.nan


def _signed(v):
    return f"{v:+.0f}".replace("-", "−")


def _clean_axes(ax):
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=FONT["note"], colors=MUTED, length=0)
    ax.grid(axis="x", color=RULE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)


# --- Figure P1: net sentiment by perspective, city subreddits ---
def plot_perspective(aspects):
    city = aspects[aspects["sub_city"].notna()]
    counts = pd.crosstab(city["perspective"], city["sentiment"]).reindex(
        index=PERSPECTIVE_ORDER, columns=SENT_ORDER, fill_value=0)
    n = counts.sum(axis=1)
    shares = counts.div(n, axis=0)
    nets = city.groupby("perspective")["polarity"].mean().reindex(PERSPECTIVE_ORDER) * 100
    order = nets.sort_values(ascending=False).index.tolist()
    shares, n, nets = shares.loc[order], n.loc[order], nets.loc[order]

    fig, ax = plt.subplots(figsize=(11, 0.75 * len(order) + 1.9), layout="constrained")
    y = -np.arange(len(order), dtype=float)
    start = -(shares["negative"] + (shares["mixed"] + shares["neutral"]) / 2)
    for s in SENT_ORDER:
        ax.barh(y, shares[s], left=start, height=0.68, color=SENT_COLORS[s], edgecolor="white", linewidth=1.5)
        start = start + shares[s]
    neg_end = -(shares["negative"] + (shares["mixed"] + shares["neutral"]) / 2)
    pos_end = shares["positive"] + (shares["mixed"] + shares["neutral"]) / 2
    lo, hi = -1.0, 1.0
    for yi, p, ne, pe in zip(y, order, neg_end, pos_end):
        sh = shares.loc[p]
        ax.text(ne - 0.02, yi, f"{sh['negative']:.0%}", ha="right", va="center", fontsize=FONT["note"], color=TEXT)
        ax.text(pe + 0.02, yi, f"{sh['positive']:.0%}", ha="left", va="center", fontsize=FONT["note"], color=TEXT)
        ax.text(lo - 0.03, yi, PERSPECTIVE_NAMES[p], ha="right", va="center", fontsize=FONT["label"], color=TEXT,
                fontweight="bold" if p == "rider" else "normal")
        ax.text(lo - 0.03, yi - 0.36, f"n = {n[p]:,}", ha="right", va="center", fontsize=FONT["note"] - 1.5,
                color=MUTED)
        ax.text(hi + 0.04, yi, _signed(nets[p]), ha="left", va="center", fontsize=FONT["value"], fontweight="bold",
                color=SENT_COLORS["positive" if nets[p] >= 0 else "negative"])
    ax.text(hi + 0.04, y[0] + 0.75, "Net", ha="left", va="center", fontsize=FONT["note"], color=MUTED)
    ax.axvline(0, color=MUTED, linewidth=1, zorder=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(y[-1] - 0.6, 0.6)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1], ["100%", "50%", "0", "50%", "100%"])
    _clean_axes(ax)

    handles = [Patch(color=SENT_COLORS[s], label=s.capitalize()) for s in SENT_ORDER]
    fig.legend(handles=handles, loc="outside upper left", ncol=4, frameon=False, fontsize=FONT["note"],
               handlelength=1.2, columnspacing=1.5, alignment="left", title_fontsize=FONT["title"],
               title="Net sentiment by commenter perspective, city subreddits")
    fig.supxlabel(f"Share of aspect mentions in {city['subreddit'].nunique()} city subreddits ({len(city):,} mentions). "
                  "Net: positive minus negative, in points.", fontsize=FONT["note"] - 1.5, color=MUTED, x=0.01,
                  ha="left")
    return fig, pd.DataFrame({"n": n, "negative": shares["negative"] * 100, "positive": shares["positive"] * 100,
                              "net": nets})


# --- Figure P2: net sentiment by perspective before vs. after launch ---
def launch_dates(events):
    first = (events[events["phase"].isin(LAUNCH_PHASES)].dropna(subset=["date"])
             .groupby("city")["date"].min())
    return first.reindex(LAUNCH_CITIES)


def split(aspects, city, date):
    d = aspects[(aspects["sub_city"] == city) & aspects["created"].notna()]
    return d[d["created"] < date], d[d["created"] >= date]


def pooled(splits):
    return pd.concat([s[0] for s in splits]), pd.concat([s[1] for s in splits])


def plot_prepost(aspects, dates):
    groups = {"launch": pooled([split(aspects, c, d) for c, d in dates.items()]),
              "comparison": pooled([split(aspects, c, d) for c in COMPARISON_CITIES for d in dates])}
    keys = [ALL] + PREPOST_PERSPECTIVES
    rows = []
    for g, (pre, post) in groups.items():
        for k in keys:
            a, b = (pre, post) if k == ALL else (pre[pre["perspective"] == k], post[post["perspective"] == k])
            rows.append({"group": g, "perspective": k, "n_pre": len(a), "n_post": len(b),
                         "before": net(a), "after": net(b), "change": net(b) - net(a)})
    t = pd.DataFrame(rows)

    gap = 1.0
    t["y"] = -(np.arange(len(t)) + np.where(t["group"] == "comparison", gap, 0))
    lo = np.floor((t[["before", "after"]].min().min() - 3) / 10) * 10
    hi = np.ceil((t[["before", "after"]].max().max() + 3) / 10) * 10
    pad = (hi - lo) * 0.02

    fig, ax = plt.subplots(figsize=(11, 0.62 * (len(t) + gap) + 2.3), layout="constrained")
    thin = False
    for r in t.itertuples():
        comparison = r.group == "comparison"
        color = MUTED if comparison else SENT_COLORS["negative" if r.change < 0 else "positive"]
        ax.hlines(r.y, r.before, r.after, color=color, linewidth=3.5, alpha=0.5, zorder=1)
        ax.scatter(r.before, r.y, s=150, facecolor="white", edgecolor=color, linewidth=2.5, zorder=3)
        ax.scatter(r.after, r.y, s=150, color=color, zorder=3)
        name = "All perspectives" if r.perspective == ALL else PERSPECTIVE_NAMES[r.perspective]
        if min(r.n_pre, r.n_post) < THIN:
            name += "*"
            thin = True
        ax.text(lo - pad, r.y, name, ha="right", va="center", fontsize=FONT["label"],
                color=MUTED if comparison else TEXT,
                fontweight="bold" if r.perspective in (ALL, "rider") and not comparison else "normal")
        ax.text(lo - pad, r.y - 0.36, f"n = {r.n_pre:,} / {r.n_post:,}", ha="right", va="center",
                fontsize=FONT["note"] - 2, color=MUTED)
        ax.text(hi + pad, r.y, _signed(r.change), ha="left", va="center", fontsize=FONT["value"], color=color,
                fontweight="bold")

    first_cmp = t.loc[t["group"] == "comparison", "y"].max()
    last_launch = t.loc[t["group"] == "launch", "y"].min()
    ax.axhline((first_cmp + last_launch) / 2, color=RULE, linewidth=1.2, zorder=0)
    head = dict(ha="left", va="center", fontsize=FONT["note"], color=MUTED, style="italic")
    ax.text(lo + pad, t["y"].max() + 0.75, "Florida launch cities (Miami, Orlando, Tampa), pooled", **head)
    ax.text(lo + pad, first_cmp + 0.75, "No local launch (Austin, San Francisco), split at the same dates", **head)
    ax.text(hi + pad, t["y"].max() + 0.75, "Change", ha="left", va="center", fontsize=FONT["note"], color=MUTED)

    ax.axvline(0, color=MUTED, linewidth=1, zorder=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(t["y"].min() - 0.7, t["y"].max() + 1.2)
    ax.xaxis.set_major_locator(plt.MultipleLocator(10))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _signed(v) if v else "0"))
    _clean_axes(ax)

    handles = [Line2D([], [], marker="o", linestyle="", markersize=11, markerfacecolor="white",
                      markeredgecolor=TEXT, markeredgewidth=2, label="Before launch"),
               Line2D([], [], marker="o", linestyle="", markersize=11, color=TEXT, label="After launch")]
    fig.legend(handles=handles, loc="outside upper left", ncol=2, frameon=False, fontsize=FONT["note"],
               alignment="left", title="Net sentiment by perspective, before and after robotaxis launched",
               title_fontsize=FONT["title"])
    note = ("Net sentiment: positive minus negative mentions, in points. Launch: first public robotaxi rides in the "
            "city, any brand (" + ", ".join(f"{c.title()} {d:%b %d %Y}" for c, d in dates.items()) + "). "
            "n = mentions before / after.")
    if thin:
        note += f"\n*Fewer than {THIN} mentions on one side."
    fig.supxlabel(note, fontsize=FONT["note"] - 1.5, color=MUTED, x=0.01, ha="left", wrap=True)
    return fig, t.drop(columns="y")


if __name__ == "__main__":
    aspects = load_aspects()
    events = events_from_log(ROOT / "Resources" / "events.csv")
    dates = launch_dates(events)
    print("Launch dates:", {c: f"{d:%Y-%m-%d}" for c, d in dates.items()})

    fig, table = plot_perspective(aspects)
    print(table.round(1))
    fig.savefig(FIG_DIR / "perspective_net_sentiment_poster.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG_DIR / "perspective_net_sentiment_poster.pdf", bbox_inches="tight", pad_inches=0.05)

    fig, table = plot_prepost(aspects, dates)
    print(table.round(1))
    fig.savefig(FIG_DIR / "perspective_launch_net_sentiment_poster.png", dpi=300, bbox_inches="tight",
                pad_inches=0.05)
    fig.savefig(FIG_DIR / "perspective_launch_net_sentiment_poster.pdf", bbox_inches="tight", pad_inches=0.05)
