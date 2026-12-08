# Robotaxi Sentiment

Code and data for the robotaxi public-sentiment study: Reddit posts and comments about robotaxi
services (Waymo, Tesla, Zoox, ...) are filtered, labelled with aspect-based sentiment by LLMs,
and analysed around city launch events.

## Layout

| Path | What it is |
|---|---|
| `src/` | Stage 0 pipeline package: filtering, text normalization, threads, launch events, author hashing. Paths come from `src/config.py`. |
| `Scripts/` | Analysis notebooks and scripts (labelling, ABSA clustering, timelines, sentiment drivers). `Scripts/Overview.md` describes the older notebooks. |
| `data/Reddit_Data.zip` | Raw Reddit dumps (`r_<subreddit>_{posts,comments}.jsonl`). Unzip into `data/` to rebuild everything. |
| `data/all_units_*.parquet` | LLM aspect/sentiment labels (GPT-4.1 mini and Qwen 3.5 9B). |
| `data/processed/` | Stage 0 outputs (`00_units`, `00_threads`, per-subreddit cache), label samples, embeddings, launch DiD results and charts. |
| `data/events.csv`, `Resources/events.csv`, `Resources/services.csv` | Launch-event and service tables used by the pipeline and timeline plots. |

## Setup

1. Install [Git LFS](https://git-lfs.com) **before** cloning (the `.zip` and `.parquet` files are stored in LFS):
   ```bash
   git lfs install
   git clone https://github.com/FloorMan/Robotaxi_Sentiment.git
   ```
   If you cloned without LFS, run `git lfs pull` inside the repo.
2. Create a Python environment and install the requirements (see the notes at the top of
   `requirements.txt`: torch comes from the PyTorch CUDA index, and on Windows/conda set
   `MKL_THREADING_LAYER=TBB`).
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill it in. `ROBOTAXI_AUTHOR_SALT` must be the team value
   (ask Diego) so `author_hash` matches the processed data. Never commit `.env`.
4. Rebuild the raw data:
   ```bash
   unzip data/Reddit_Data.zip -d data/
   ```

## Running

From the repo root:

```bash
python -m src.stage0     # raw JSONL -> data/processed/00_units.parquet (per-subreddit cache in stage0_subs/)
python -m src.threads    # -> data/processed/00_threads.parquet
```

Stage 0 skips subreddits that already have a cache in `data/processed/stage0_subs/`; delete a
subreddit's cache files to rebuild it. The notebooks in `Scripts/` read from `data/processed/`.

API keys in the notebooks have been replaced with `<REDACTED_API_KEY>`; use your own key
(ideally loaded from `.env`).
