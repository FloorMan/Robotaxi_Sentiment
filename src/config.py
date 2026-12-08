"""Single source of paths, window, seeds and model settings for the robotaxi pipeline.

Paths derive from this file's location, so nothing machine-specific is hard-coded.
Override the data folder with the ROBOTAXI_DATA env var if it ever moves.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # .../Research


def _load_dotenv(path):
    """Load KEY=VALUE lines from a local, git-ignored .env without overriding real env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

# --- Paths ---
DATA = Path(os.environ.get("ROBOTAXI_DATA", ROOT / "data"))
PROCESSED = DATA / "processed"
STAGE0_CACHE = PROCESSED / "stage0_subs"     # per-subreddit cache, skipped when present
EVENTS_CSV = DATA / "events.csv"

# --- Download window ---
WINDOW_START = "2025-06-01"
WINDOW_END = "2026-10-20"                    # exclusive

# --- Stage 0 settings ---
SEED = 42
MIN_COMMENT_TOKENS = 5
CHUNKSIZE = 100_000                          # rows per JSONL chunk
CONTEXT_MAX_CHARS = 500                      # post selftext / parent text truncation

# --- Privacy ---
AUTHOR_SALT_ENV = "ROBOTAXI_AUTHOR_SALT"     # salted SHA-256 for author_hash

# --- Florida focus (Checkpoint 0 tables, Stage A sampling floors) ---
FLORIDA_CITIES = ["orlando", "tampa", "miami", "jacksonville"]

# --- Later stages (filled in at their checkpoints) ---
EMBED_MODEL = "all-mpnet-base-v2"
LABEL_MODEL = None                           # Stage C: ask Diego before setting
