# CompetitorAnalyst

A local RAG-powered CLI that scrapes competitor changelogs and Reddit discussions, stores them in a vector database, and answers natural language competitive intelligence questions with cited, leadership-ready output.

## What it does

Point it at a competitor, run `ingest`, and ask questions like:

- *"What has Notion shipped in the last 90 days?"*
- *"What are the top complaints about Notion's desktop app?"*
- *"What features do users love most about Notion?"*

Answers come back as structured bullets with dual timestamps (event date + ingestion date) and source citations.

## Data sources

| Source | Status |
|--------|--------|
| Competitor changelog / releases page | ✅ Working |
| Reddit (subreddit + targeted searches) | ✅ Working |
| G2 reviews | ⚠ Blocked by Cloudflare |

## Tech stack

- **Scraping** — [crawl4ai](https://github.com/unclecode/crawl4ai) with CSS selector targeting
- **Embeddings** — OpenAI `text-embedding-3-small`
- **Vector store** — ChromaDB (local SQLite-backed)
- **Generation** — Anthropic Claude Haiku
- **CLI** — Click

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add API keys

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and add your keys:

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

### 3. Configure competitors

Edit `config.py` to add or modify competitors:

```python
COMPETITORS = {
    "notion": {
        "changelog_url": "https://www.notion.so/releases",
        "g2_url": "https://www.g2.com/products/notion/reviews",
        "reddit_urls": [
            "https://www.reddit.com/r/Notion",
            "https://www.reddit.com/r/Notion/search?q=notion+favorite+feature&sort=top&restrict_sr=on",
        ],
    },
}
```

## Usage

### Ingest a competitor

```bash
python3 cli.py ingest notion
```

Options:
- `--pages N` — number of G2 review pages to scrape (default: 5)
- `--reddit-posts N` — number of Reddit posts to scrape per URL (default: 10)
- `--dry-run` — print scraped text without storing

```bash
# Ingest with more Reddit coverage
python3 cli.py ingest notion --reddit-posts 25
```

### Ask a question

```bash
python3 cli.py query "What are the top complaints about Notion?" --competitor notion
```

Options:
- `--competitor` — filter to a specific competitor (omit to search all)
- `--days N` — only use data ingested within this many days (default: 90)

### See what's indexed

```bash
python3 cli.py list-sources --competitor notion
```

## Example output

```
SUMMARY
Notion users express persistent frustration with performance issues, lack of
offline mode, and misaligned product priorities.

KEY FINDINGS
• Performance and slowness: Multiple users report Notion has become increasingly
  slow, with page loads and database navigation taking several seconds
  (event: date unknown | ingested: 2026-06-01)
  → https://www.reddit.com/r/Notion

• Offline mode absence: Users have requested offline functionality for years;
  lack of offline access prevents use during travel and live events
  (event: date unknown | ingested: 2026-06-01)
  → https://www.reddit.com/r/Notion

SOURCES
• https://www.reddit.com/r/Notion (ingested: 2026-06-01)

────────────────────────────────────────────────────────────
Data   8 of 78 indexed excerpts retrieved
Types  changelog (1) · reddit (7)
Ingested  2026-06-01
```

## Running tests

```bash
python3 -m pytest tests/ -v
```

56 tests covering the full pipeline: chunker, embedder, scraper, retriever, vector store, answerer, and integration checkpoints.

## Project structure

```
cli.py                  # Entry point — ingest, query, list-sources commands
config.py               # Competitor URLs
ingestion/
  scraper.py            # crawl4ai-based web scraper
  reddit_scraper.py     # Reddit-specific scraper (old.reddit.com + CSS selector)
  chunker.py            # Changelog, G2, and Reddit chunking strategies
  embedder.py           # OpenAI embedding with batching
retrieval/
  retriever.py          # Vector search + staleness/confidence detection
generation/
  answerer.py           # Claude Haiku with strict citation prompt
storage/
  vector_store.py       # ChromaDB wrapper
tests/                  # Full test suite
data/                   # ChromaDB database (git-ignored)
```
