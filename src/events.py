"""Launch-event table and phase tags (Stage 0.9)."""
import re

import numpy as np
import pandas as pd

from .filtering import SUB_CITY

PHASES = ["pre_announce", "announced", "early_access", "public"]
PHASE_RANK = {p: i for i, p in enumerate(PHASES)}
PHASE_BRANDS = ["waymo", "tesla"]
EVENT_COLS = ["city", "brand", "phase", "date", "source_url", "verified"]

# Seed rows from ACSA_PIPELINE.md 0.9. All unverified until Diego checks a source.
SEED_EVENTS = [
    ("orlando", "waymo", "early_access", "2026-02-23"),
    ("orlando", "waymo", "public", "2026-04-15"),
    ("miami", "waymo", "public", "2026-04-15"),
    ("miami", "waymo", "early_access", "TODO"),
    ("miami", "tesla", "public", "2026-07-03"),
    ("orlando", "tesla", "public", "2026-07-21"),
    ("tampa", "tesla", "public", "2026-07-21"),
    ("tampa", "waymo", "announced", "2026-07-08"),
    ("tampa", "waymo", "public", "2026-09-01"),
    ("jacksonville", "navi_beep", "public", "2025-06-30"),
    ("san_francisco", "waymo", "public", "TODO"),
]


def write_events_template(path):
    """Create events.csv if it doesn't exist. Never overwrites Diego's edits."""
    if path.exists():
        return False
    rows = [(*r, "", False) for r in SEED_EVENTS]
    seeded = {r[0] for r in SEED_EVENTS}
    for city in sorted(set(SUB_CITY.values()) - seeded):
        # Placeholders: fill the date, or delete the row if that brand never launched there.
        rows += [(city, brand, "public", "TODO", "", False) for brand in PHASE_BRANDS]
    pd.DataFrame(rows, columns=EVENT_COLS).to_csv(path, index=False)
    return True


# --- Phase table from the dated event log (Resources/events.csv) ---

LOG_BRANDS = {"Waymo": "waymo", "Tesla": "tesla"}
# A launch whose title says access is limited is early access; an expansion that opens the service
# to everyone is the public launch. Freeway, airport, pause, resume, recall and ended events don't
# change the phase.
LIMITED_RE = re.compile(r"invit|first public riders|select riders|welcoming riders|employees|gradual", re.I)
OPEN_TO_ALL_RE = re.compile(r"all riders|everyone|anyone|open to all|waitlist", re.I)
CITY_ALIASES = {"bay_area": "san_francisco"}    # r/bayarea follows San Francisco's events


def _log_phase(row):
    if row["type"] == "launch":
        return "early_access" if LIMITED_RE.search(row["title"]) else "public"
    if row["type"] == "expansion":
        return "public" if OPEN_TO_ALL_RE.search(row["title"]) else None
    if row["type"] in ("announcement", "regulation"):
        return "announced"
    return None


def events_from_log(path):
    """Phase table (EVENT_COLS) for PHASE_BRANDS, built from the dated event log.

    Rows without a city or for other operators are dropped; a row naming several cities
    becomes one row per city.
    """
    log = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    log["brand"] = log["operator"].map(LOG_BRANDS)
    log["phase"] = log.apply(_log_phase, axis=1)
    log = log[log["brand"].notna() & log["phase"].notna() & log["cities"].ne("")]
    ev = log.assign(city=log["cities"].str.split(";")).explode("city")
    ev["city"] = ev["city"].str.strip().str.replace("-", "_")
    ev["date"] = pd.to_datetime(ev["date"], format="%Y-%m-%d", errors="coerce")
    ev["verified"] = ev["confidence"].eq("verified")
    ev = ev[EVENT_COLS]
    aliases = [ev[ev["city"] == src].assign(city=alias) for alias, src in CITY_ALIASES.items()]
    return (pd.concat([ev, *aliases], ignore_index=True)
            .sort_values(["city", "brand", "date"]).reset_index(drop=True))


def load_events(path):
    ev = pd.read_csv(path, dtype=str).fillna("")
    bad = set(ev["phase"]) - set(PHASES)
    if bad:
        raise ValueError(f"Unknown phase(s) in {path.name}: {bad}")
    ev["date"] = pd.to_datetime(ev["date"], format="%Y-%m-%d", errors="coerce")   # TODO -> NaT
    return ev


def primary_city(units):
    """sub_city if set; else the single city named in the text; else 'multi' or 'none'."""
    n = units["text_cities"].str.len()
    text_city = units["text_cities"].map(lambda cs: cs[0] if len(cs) == 1 else None)
    out = np.where(n > 1, "multi", "none").astype(object)
    out = np.where(text_city.notna(), text_city, out)
    return pd.Series(np.where(units["sub_city"].notna(), units["sub_city"], out), index=units.index)


def _phase(created, rows):
    """Phase per unit for one (city, brand). None where a TODO date makes it ambiguous."""
    rank = np.zeros(len(created), dtype=int)
    for _, r in rows.dropna(subset=["date"]).iterrows():
        rank = np.where(created >= r["date"], np.maximum(rank, PHASE_RANK[r["phase"]]), rank)
    phase = pd.Series(np.array(PHASES, dtype=object)[rank], index=created.index)
    todo = rows[rows["date"].isna()]
    if len(todo):
        # An event with an unknown date may already have happened for any unit below its phase.
        phase[rank < todo["phase"].map(PHASE_RANK).max()] = None
    return phase


def _month_index(ts):
    return ts.dt.year * 12 + ts.dt.month


def add_phase_columns(units, events, city_col="primary_city"):
    """Add {brand}_phase and months_since_{brand}_public for waymo and tesla.

    Rules: a (city, brand) with no rows -> pre_announce; a TODO date -> phase unknown (None)
    wherever that event could already have happened; units whose `city_col` is missing,
    'multi' or 'none' -> None.
    """
    for brand in PHASE_BRANDS:
        units[f"{brand}_phase"] = None
        units[f"months_since_{brand}_public"] = np.nan
    cities = units[city_col]
    for city in cities[~cities.isin(["multi", "none"])].dropna().unique():
        idx = cities.index[cities == city]
        created = units.loc[idx, "created"]
        for brand in PHASE_BRANDS:
            rows = events[(events["city"] == city) & (events["brand"] == brand)]
            units.loc[idx, f"{brand}_phase"] = _phase(created, rows)
            public = rows.loc[rows["phase"] == "public", "date"].dropna()
            if len(public):
                units.loc[idx, f"months_since_{brand}_public"] = (
                    _month_index(created) - _month_index(pd.Series([public.min()])).iloc[0])
    return units
