#!/usr/bin/env python3
"""
Robotaxi timeline plots from events.csv and services.csv.

Produces three kinds of figures:
  1. overview_services   one row per city, a bar per operator showing how long
                         it has been testing / supervised / driverless there,
                         with that city's events marked on the bars
  2. overview_events     every event on one chart, one lane per operator,
                         marker shape = event type
  3. cities/<city>       one figure per city: brand lanes on top, a dated list
                         of that city's milestones underneath

Usage
  python robotaxi_timeline.py                          # everything -> ./figures
  python robotaxi_timeline.py --cities austin miami    # just those city figures
  python robotaxi_timeline.py --format png pdf         # several file formats
  python robotaxi_timeline.py --start 2020-01-01       # overview x-axis start
  python robotaxi_timeline.py --show                   # also open windows

Expected columns
  events.csv    date, operator, cities, type, title, confidence, source_url
                (cities is ';'-separated slugs, may be blank for national news;
                 date may be YYYY-MM-DD or YYYY-MM; a blank operator is plotted
                 as "Regulators / industry")
  services.csv  city, region, country, operator, status, since, ... , confidence

Requires pandas and matplotlib.
"""
from __future__ import annotations

import argparse
import re
import sys
import textwrap
from pathlib import Path
# import matplotlib.pyplot as plt
import matplotlib

import pandas as pd

# --------------------------------------------------------------------------
# Name cleanup: the two files spell operators and cities differently
# --------------------------------------------------------------------------

NO_OPERATOR = "Regulators / industry"   # events with a blank operator column

OPERATOR_ALIASES = {
    "tesla robotaxi": "Tesla",
    "tesla": "Tesla",
    "baidu apollo go": "Baidu Apollo Go",
    "apollo go (baidu)": "Baidu Apollo Go",
    "apollo go": "Baidu Apollo Go",
    "moia (volkswagen)": "MOIA",
    "vw moia": "MOIA",
    "moia": "MOIA",
    "nuro / lucid": "Nuro / Lucid",
    "nuro and lucid": "Nuro / Lucid",
    "wayve + nissan": "Wayve",
}

# services.csv city name -> events.csv slug, where slugifying isn't enough
CITY_SLUG_OVERRIDES = {
    "san-francisco-bay-area": "san-francisco",
    "arlington": "arlington-texas",
}

BRAND_COLORS = {
    "Waymo": "#0B6E78",
    "Tesla": "#C0392B",
    "Zoox": "#5B3FC4",
    "Avride": "#8A5A00",
    "Motional": "#1B2A6B",
    "Baidu Apollo Go": "#2563EB",
    "Pony.ai": "#D9822B",
    "WeRide": "#2F8F5B",
    "May Mobility": "#B03A7A",
    "Wayve": "#4B5563",
    "Nuro / Lucid": "#7C8B2E",
    "MOIA": "#9A6B4F",
    "Mobileye": "#64748B",
    "Autobrains": "#A16207",
    "Momenta": "#BE185D",
    NO_OPERATOR: "#6B7280",
}
_FALLBACK = ["#0F766E", "#7E22CE", "#B45309", "#1D4ED8", "#9F1239", "#3F6212"]

# How each service status is drawn as a bar
STATUS_STYLE = {
    "driverless": dict(alpha=0.90, hatch=None, label="Driverless, open"),
    "waitlist": dict(alpha=0.65, hatch=None, label="Driverless, waitlist"),
    "supervised": dict(alpha=0.40, hatch="////", label="Supervised / operator aboard"),
    "testing": dict(alpha=0.18, hatch="....", label="Testing"),
    "announced": dict(alpha=0.00, hatch=None, label="Announced"),
}
STATUS_RANK = {s: i for i, s in enumerate(STATUS_STYLE)}

# Marker per event type: (matplotlib marker, legend label)
EVENT_MARKERS = {
    "launch": ("o", "Launch"),
    "expansion": ("D", "Expansion"),
    "airport": ("*", "Airport"),
    "freeway": (">", "Freeway"),
    "announcement": ("s", "Announcement"),
    "regulation": ("P", "Regulation"),
    "recall": ("X", "Recall"),
    "pause": ("v", "Pause"),
    "resume": ("^", "Resume"),
    "ended": ("p", "Ended"),
}
HOLLOW_TYPES = {"announcement", "ended"}

INK = "#111827"
MUTED = "#4B5563"
GRID = "#E5E7EB"


def canon_operator(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return NO_OPERATOR
    return OPERATOR_ALIASES.get(name.lower(), name)


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return CITY_SLUG_OVERRIDES.get(slug, slug)


def color_for(operator: str, _cache: dict = {}) -> str:
    if operator in BRAND_COLORS:
        return BRAND_COLORS[operator]
    if operator not in _cache:
        _cache[operator] = _FALLBACK[len(_cache) % len(_FALLBACK)]
    return _cache[operator]


def dodge(dates, gap_days=12, offsets=(0.0, -0.22, 0.22, -0.11, 0.11)):
    """Vertical offsets so events close in time on one lane don't sit on top of each other."""
    out, prev, k = [], None, 0
    for d in dates:
        k = k + 1 if prev is not None and (d - prev).days < gap_days else 0
        out.append(offsets[k % len(offsets)])
        prev = d
    return out


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_events(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
    raw = df["date"].str.strip()
    df["date"] = pd.to_datetime(raw, format="ISO8601", errors="coerce")
    df["approx_date"] = raw.str.len() < 10          # e.g. "2026-06"
    bad = df["date"].isna()
    if bad.any():
        print(f"  skipping {bad.sum()} event(s) with unreadable dates: {raw[bad].tolist()}", file=sys.stderr)
        df = df[~bad].copy()
    df["operator"] = df["operator"].map(canon_operator)
    df["type"] = df["type"].str.strip().str.lower()
    df["reported"] = df["confidence"].str.strip().str.lower().eq("reported")
    df["city_list"] = df["cities"].apply(
        lambda v: [slugify(c) for c in v.split(";") if c.strip()]
    )
    return df.sort_values("date").reset_index(drop=True)


def load_services(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
    df["since"] = pd.to_datetime(df["since"].str.strip(), format="ISO8601", errors="coerce")
    df["operator"] = df["operator"].map(canon_operator)
    df["status"] = df["status"].str.strip().str.lower()
    df["slug"] = df["city"].map(slugify)
    return df


def explode_events_by_city(events: pd.DataFrame) -> pd.DataFrame:
    """One row per (event, city); events with no city are dropped here."""
    ev = events[events["city_list"].map(len) > 0].explode("city_list")
    return ev.rename(columns={"city_list": "slug"}).reset_index(drop=True)


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------

def setup_style(plt):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#9CA3AF",
        "axes.labelcolor": MUTED,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 14,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "ytick.major.size": 0,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "hatch.linewidth": 0.6,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.title_fontsize": 8.5,
    })


def fmt_date(ts: pd.Timestamp, approx: bool = False) -> str:
    return ts.strftime("%b %Y") if approx else f"{ts:%b} {ts.day}, {ts.year}"


def axes_in(fig, W, H, left, top, width, height):
    """Add axes positioned in inches (top measured down from the figure top)."""
    return fig.add_axes([left / W, 1 - (top + height) / H, width / W, height / H])


def draw_status_bar(ax, mdates, y, h, start, end, status, color, xmin=None):
    """Horizontal bar for one operator's presence in one city."""
    from matplotlib.colors import to_rgba
    style = STATUS_STYLE.get(status, STATUS_STYLE["testing"])
    clipped = xmin is not None and start < xmin
    left = mdates.date2num(max(start, xmin) if clipped else start)
    width = max(mdates.date2num(end) - left, 1.5)
    if status == "announced":
        ax.barh(y, width, left=left, height=h, facecolor="none",
                edgecolor=color, linestyle=(0, (3, 2)), linewidth=0.9, zorder=2)
    else:
        ax.barh(y, width, left=left, height=h, facecolor=to_rgba(color, style["alpha"]),
                edgecolor=to_rgba(color, 0.9 if style["hatch"] else 0), hatch=style["hatch"],
                linewidth=0.6 if style["hatch"] else 0, zorder=2)
    if clipped:
        ax.annotate(f"◂ {start.year}", (left, y), xytext=(3, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=7, fontweight="bold", zorder=5,
                    color="white" if style["alpha"] > 0.5 else color)


def draw_event(ax, x, y, etype, color, reported, size=46):
    marker = EVENT_MARKERS.get(etype, ("o", etype))[0]
    hollow = etype in HOLLOW_TYPES
    ax.scatter([x], [y], marker=marker, s=size * (1.7 if marker == "*" else 1),
               facecolor="white" if hollow else color,
               edgecolor=color if hollow else "white",
               linewidth=1.3 if hollow else 0.8,
               alpha=0.5 if reported else 1.0, zorder=4)


def status_legend_handles(statuses):
    from matplotlib.patches import Patch
    out = []
    for s, st in STATUS_STYLE.items():
        if s not in statuses:
            continue
        if s == "announced":
            out.append(Patch(facecolor="none", edgecolor=MUTED, linestyle=(0, (3, 2)), label=st["label"]))
        else:
            out.append(Patch(facecolor=MUTED, alpha=max(st["alpha"], 0.25), hatch=st["hatch"],
                             edgecolor=MUTED, linewidth=0, label=st["label"]))
    return out


def event_legend_handles(types, include_reported=True):
    from matplotlib.lines import Line2D
    out = []
    for t, (m, label) in EVENT_MARKERS.items():
        if t not in types:
            continue
        hollow = t in HOLLOW_TYPES
        out.append(Line2D([], [], linestyle="none", marker=m, markersize=8 if m == "*" else 6,
                          markerfacecolor="white" if hollow else MUTED,
                          markeredgecolor=MUTED if hollow else "white", label=label))
    if include_reported:
        out.append(Line2D([], [], linestyle="none", marker="o", markersize=6, alpha=0.45,
                          markerfacecolor=MUTED, markeredgecolor="white", label="Reported (faded)"))
    return out


def date_axis(ax, mdates):
    loc = mdates.AutoDateLocator(minticks=5, maxticks=12)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def save(fig, base: Path, formats):
    base.parent.mkdir(parents=True, exist_ok=True)
    for f in formats:
        fig.savefig(base.with_suffix("." + f), dpi=200, bbox_inches="tight", pad_inches=0.25)


def operators_in_order(names):
    known = [o for o in BRAND_COLORS if o in names]
    return known + sorted(set(names) - set(known))


# --------------------------------------------------------------------------
# Figure 1: services overview
# --------------------------------------------------------------------------

def plot_services_overview(plt, mdates, services, city_events, asof, start, names):
    from matplotlib.patches import Patch
    dated = services[services["since"].notna()]
    order = dated.groupby("slug")["since"].min().sort_values().index.tolist()
    rows = order + sorted(s for s in services["slug"].unique() if s not in order)

    W, row_h, left = 13.0, 0.42, 2.0
    plot_w = 7.6                          # leaves room on the right for undated notes
    main_h = row_h * len(rows) + 0.3
    H = 0.75 + main_h + 0.55 + 2.0
    fig = plt.figure(figsize=(W, H))
    ax = axes_in(fig, W, H, left, 0.75, plot_w, main_h)
    lax = axes_in(fig, W, H, 0.3, 0.75 + main_h + 0.55, W - 0.6, 1.8)
    lax.axis("off")

    labels = []
    for i, slug in enumerate(rows):
        svc = services[services["slug"] == slug].copy()
        svc["rank"] = svc["status"].map(STATUS_RANK).fillna(9)
        svc = svc.sort_values(["since", "rank"], na_position="last")
        dated_svc = svc[svc["since"].notna()]
        k = len(dated_svc)
        sub_h = min(0.78 / max(k, 1), 0.26)          # same bar thickness on every row
        top = i - sub_h * k / 2
        for j, (_, r) in enumerate(dated_svc.iterrows()):
            y = top + sub_h * (j + 0.5)
            col = color_for(r["operator"])
            draw_status_bar(ax, mdates, y, sub_h * 0.82, r["since"], asof, r["status"], col, xmin=start)
            ev = city_events[(city_events["slug"] == slug) & (city_events["operator"] == r["operator"])]
            for _, e in ev[ev["date"] >= start].iterrows():
                draw_event(ax, mdates.date2num(e["date"]), y, e["type"], col, e["reported"], size=24)
        undated = svc[svc["since"].isna()]
        if len(undated):
            txt = "  ·  ".join(f"{r.operator} ({r.status})" for r in undated.itertuples())
            ax.annotate(txt, (1.0, i), xycoords=("axes fraction", "data"), xytext=(10, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=7.5,
                        color=MUTED, annotation_clip=False)
        country = svc["country"].iloc[0]
        labels.append(names.get(slug, slug) + ("" if country == "US" else f"  ({country})"))

    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(mdates.date2num(start), mdates.date2num(asof))
    ax.axvline(mdates.date2num(asof), color=INK, linewidth=0.8, zorder=3)
    date_axis(ax, mdates)
    ax.set_title(f"Robotaxi service by city and operator, as of {fmt_date(asof)}", pad=28)
    ax.text(0, 1.005, "Bar = status since its start date in services.csv  ·  markers = that operator's events "
            "in that city", transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
    ax.annotate("Not yet dated", (1.0, -0.6), xycoords=("axes fraction", "data"), xytext=(10, 0),
                textcoords="offset points", fontsize=7.5, color=MUTED, fontweight="bold",
                va="center", annotation_clip=False)

    ops = operators_in_order(set(services["operator"]))
    leg = lax.legend(handles=[Patch(color=color_for(o), label=o) for o in ops], title="Operator",
                     loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=4, alignment="left")
    lax.add_artist(leg)
    leg = lax.legend(handles=status_legend_handles(set(services["status"])), title="Status",
                     loc="upper left", bbox_to_anchor=(0.52, 1.0), alignment="left")
    lax.add_artist(leg)
    lax.legend(handles=event_legend_handles(set(city_events["type"])), title="Events",
               loc="upper left", bbox_to_anchor=(0.72, 1.0), ncol=2, alignment="left")
    lax.text(0, 0.0, "◂ = service began before the axis start (change with --start).",
             transform=lax.transAxes, fontsize=7.5, color=MUTED)
    return fig


# --------------------------------------------------------------------------
# Figure 2: all events by operator
# --------------------------------------------------------------------------

def plot_events_overview(plt, mdates, events, asof, start):
    counts = events["operator"].value_counts()
    ops = [o for o in counts.index if o != NO_OPERATOR] + ([NO_OPERATOR] if NO_OPERATOR in counts else [])
    fig, ax = plt.subplots(figsize=(13, 1.8 + 0.5 * len(ops)))
    for i, op in enumerate(ops):
        col = color_for(op)
        ax.axhline(i, color=GRID, linewidth=0.8, zorder=1)
        ev = events[(events["operator"] == op) & (events["date"] >= start)].sort_values("date")
        for (_, e), dy in zip(ev.iterrows(), dodge(list(ev["date"]))):
            draw_event(ax, mdates.date2num(e["date"]), i + dy, e["type"], col, e["reported"], size=42)
    ax.set_yticks(range(len(ops)), [f"{o}  ({counts[o]})" for o in ops])
    for tick, op in zip(ax.get_yticklabels(), ops):
        tick.set_color(color_for(op))
    ax.set_ylim(len(ops) - 0.5, -0.5)
    ax.set_xlim(mdates.date2num(start), mdates.date2num(asof))
    date_axis(ax, mdates)
    ax.set_title("Robotaxi events by operator")
    ax.legend(handles=event_legend_handles(set(events["type"])), title="Event type",
              loc="upper left", bbox_to_anchor=(1.01, 1.0), alignment="left")
    earlier = (events["date"] < start).sum()
    note = "Events close together in time are nudged up or down so they don't overlap."
    if earlier:
        note += f"  {earlier} event(s) before {start:%b %Y} not shown; use --start to widen the axis."
    ax.text(0, -0.08, note, transform=ax.transAxes, fontsize=7.5, color=MUTED, va="top")
    return fig


# --------------------------------------------------------------------------
# Figure 3: one city
# --------------------------------------------------------------------------

def plot_city(plt, mdates, slug, name, services, city_events, asof, wrap=96):
    svc = services[services["slug"] == slug].copy()
    ev = city_events[city_events["slug"] == slug].sort_values("date")

    # lanes: operators in order of first appearance (service start or first event)
    first_seen = {}
    for _, r in svc.iterrows():
        if pd.notna(r["since"]):
            first_seen[r["operator"]] = min(first_seen.get(r["operator"], r["since"]), r["since"])
    for _, e in ev.iterrows():
        first_seen[e["operator"]] = min(first_seen.get(e["operator"], e["date"]), e["date"])
    for op in svc["operator"]:
        first_seen.setdefault(op, asof)
    lanes = sorted(first_seen, key=first_seen.get)

    dates = list(svc["since"].dropna()) + list(ev["date"])
    lo = min(dates) if dates else asof - pd.DateOffset(months=12)
    start = (lo - pd.DateOffset(months=2)).replace(day=1)
    if (asof - start).days < 150:
        start = asof - pd.DateOffset(months=5)

    items = [(e, textwrap.wrap(e["title"] + ("  (reported)" if e["reported"] else ""), wrap) or [""])
             for _, e in ev.iterrows()]
    n_lines = sum(len(w) for _, w in items) + max(len(items) - 1, 0) * 0.5

    # layout in inches
    W, left, right = 13.0, 2.7, 0.3
    lane_h = 0.62
    top_h = 0.3 + lane_h * len(lanes)
    list_h = 0.45 + 0.205 * max(n_lines, 1.5)
    H = 0.85 + top_h + 0.5 + 0.45 + list_h + 0.2
    fig = plt.figure(figsize=(W, H))
    ax = axes_in(fig, W, H, left, 0.85, W - left - right, top_h)
    gax = axes_in(fig, W, H, left, 0.85 + top_h + 0.5, W - left - right, 0.35)
    lx = axes_in(fig, W, H, 0.3, 0.85 + top_h + 0.5 + 0.45, W - 0.6, list_h)
    gax.axis("off")
    lx.axis("off")

    # brand lanes: status bar sits low in the lane, event markers ride just above it
    lab = ax.get_yaxis_transform()
    for i, op in enumerate(lanes):
        col = color_for(op)
        rows = svc[svc["operator"] == op]
        bits = []
        ax.axhline(i + 0.14, color=GRID, linewidth=0.8, zorder=1)
        for _, r in rows.iterrows():
            if pd.notna(r["since"]):
                draw_status_bar(ax, mdates, i + 0.14, 0.17, r["since"], asof, r["status"], col, xmin=start)
                bits.append(f"{r['status']} since {fmt_date(r['since'])}")
            else:
                bits.append(f"{r['status']}, start date unknown")
        if not len(rows):
            bits.append("events only")
        evo = ev[ev["operator"] == op]
        for (_, e), dy in zip(evo.iterrows(), dodge(list(evo["date"]), 10, (0.0, -0.17))):
            draw_event(ax, mdates.date2num(e["date"]), i - 0.12 + dy, e["type"], col, e["reported"], size=72)
        ax.text(-0.015, i - 0.1, op, transform=lab, ha="right", va="center", fontsize=10,
                fontweight="bold", color=col)
        ax.text(-0.015, i + 0.2, "; ".join(bits), transform=lab, ha="right", va="center",
                fontsize=7.5, color=MUTED)
    ax.set_yticks([])
    ax.set_ylim(len(lanes) - 0.45, -0.65)
    ax.set_xlim(mdates.date2num(start), mdates.date2num(asof))
    ax.axvline(mdates.date2num(asof), color=INK, linewidth=0.8, zorder=3)
    ax.text(mdates.date2num(asof), -0.65, f"  {fmt_date(asof)}", fontsize=7, color=MUTED, va="bottom")
    date_axis(ax, mdates)

    region = svc["region"].iloc[0] if len(svc) else ""
    country = svc["country"].iloc[0] if len(svc) else ""
    where = ", ".join(x for x in [region, country if country != "US" else ""] if x)
    fig.text(0.3 / W, 1 - 0.3 / H, name, fontsize=20, fontweight="bold", color=INK, va="center")
    if where:
        fig.text(0.3 / W, 1 - 0.62 / H, where.upper(), fontsize=8.5, color=MUTED, va="center")

    handles = status_legend_handles(set(svc["status"])) + \
        event_legend_handles(set(ev["type"]), bool(ev["reported"].any()))
    if handles:
        gax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1.1),
                   ncol=min(len(handles), 8), handletextpad=0.4, columnspacing=1.4)

    # milestone list
    tr = lx.get_yaxis_transform()        # x in axes fraction, y in data units (lines)
    lx.text(0, -1.2, "MILESTONES", transform=tr, fontsize=8, color=MUTED, fontweight="bold")
    lx.axhline(-0.5, color=GRID, linewidth=0.8)
    y = 0.0
    for e, lines in items:
        col = color_for(e["operator"])
        label = EVENT_MARKERS.get(e["type"], (None, e["type"].title()))[1]
        lx.text(0.0, y, fmt_date(e["date"], e["approx_date"]), transform=tr, va="top", fontsize=8.5,
                family="DejaVu Sans Mono", color=INK)
        lx.text(0.105, y, e["operator"], transform=tr, va="top", fontsize=8.5, color=col, fontweight="bold")
        lx.text(0.225, y, label.upper(), transform=tr, va="top", fontsize=7, color=MUTED)
        lx.text(0.31, y, "\n".join(lines), transform=tr, va="top", fontsize=8.5, color=INK,
                linespacing=1.35, alpha=0.7 if e["reported"] else 1)
        y += len(lines) + 0.5
    if not items:
        lx.text(0, 0.0, "No dated events for this city in events.csv.", transform=tr, va="top",
                fontsize=8.5, color=MUTED)
        y = 1
    lx.set_ylim(max(y, 1.5), -1.6)
    return fig


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv=None):
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Plot robotaxi service and event timelines.")
    p.add_argument("--events", type=Path, default=here / "../Resources/events.csv")
    p.add_argument("--services", type=Path, default=here / "../Resources/services.csv")
    p.add_argument("--outdir", type=Path, default=Path("figures"))
    p.add_argument("--format", nargs="+", default=["png"], help="png, pdf, svg ...")
    p.add_argument("--start", default="2024-01-01", help="x-axis start for the two overview charts")
    p.add_argument("--asof", default=None, help="'today' line; defaults to today or the latest date in the data")
    p.add_argument("--cities", nargs="*", default=None,
                   help="city slugs or names for per-city figures (default: every city)")
    p.add_argument("--no-overview", action="store_true", help="skip the two overview charts")
    p.add_argument("--no-cities", action="store_true", help="skip the per-city charts")
    p.add_argument("--show", action="store_true", help="open the figures in a window as well")
    args = p.parse_args(argv)

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    setup_style(plt)

    for f in (args.events, args.services):
        if not f.exists():
            p.error(f"can't find {f} (pass --events / --services)")

    events = load_events(args.events)
    services = load_services(args.services)
    city_events = explode_events_by_city(events)

    latest = max(events["date"].max(), services["since"].max())
    asof = pd.Timestamp(args.asof) if args.asof else max(latest, pd.Timestamp.today().normalize())
    start = pd.Timestamp(args.start)

    names = dict(zip(services["slug"], services["city"]))
    for slug in city_events["slug"].unique():
        names.setdefault(slug, slug.replace("-", " ").title())

    print(f"{len(events)} events, {len(services)} service rows, "
          f"{len(set(services['slug']) | set(city_events['slug']))} cities, as of {asof:%Y-%m-%d}")

    made = []
    if not args.no_overview:
        fig = plot_services_overview(plt, mdates, services, city_events, asof, start, names)
        save(fig, args.outdir / "overview_services", args.format)
        made.append("overview_services")
        fig = plot_events_overview(plt, mdates, events, asof, start)
        save(fig, args.outdir / "overview_events", args.format)
        made.append("overview_events")
        if not args.show:
            plt.close("all")

    if not args.no_cities:
        all_slugs = sorted(set(services["slug"]) | set(city_events["slug"]), key=lambda s: names[s])
        if args.cities:
            wanted = {slugify(c) for c in args.cities}
            missing = wanted - set(all_slugs)
            if missing:
                print(f"  no data for: {', '.join(sorted(missing))}", file=sys.stderr)
            all_slugs = [s for s in all_slugs if s in wanted]
        for slug in all_slugs:
            fig = plot_city(plt, mdates, slug, names[slug], services, city_events, asof)
            save(fig, args.outdir / "cities" / slug, args.format)
            made.append(f"cities/{slug}")
            if not args.show:
                plt.close(fig)

    print(f"wrote {len(made)} figure(s) to {args.outdir.resolve()}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
