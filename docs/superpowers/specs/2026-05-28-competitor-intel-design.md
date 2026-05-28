# Competitive Intelligence CLI — Design Spec

**Date:** 2026-05-28  
**Status:** Approved for implementation  
**Author:** PM + Claude Code brainstorming session

---

## 1. Overview

A local CLI tool that ingests public competitor data (changelogs and G2 reviews), stores it in a vector database, and answers natural language questions with cited, leadership-ready output.

**Primary user:** Solo PM/founder — personal workflow tool, output quality must be shareable with leadership without reformatting.

**Scale:** 1–3 competitors tracked simultaneously.

**Refresh cadence:** On-demand. Run `ingest` manually before meetings or as needed.

---

## 2. Goals

- Answer natural language questions about competitor activity grounded only in ingested data
- Every answer must include source URL + event date + ingestion date — no exceptions
- Warn proactively when data is stale before answering
- Never hallucinate — if the data isn't there, say so explicitly
- Output format: exec summary (2 sentences) + bullet findings + sources list

---

## 3. Non-Goals

- Real-time or scheduled ingestion
- Multi-user access or auth
- Job postings ingestion (out of scope for v1)
- Ingesting private/paywalled content
- A web UI or dashboard

---

## 4. Tech Stack

| Layer | Choice | Reason |
|---|---|---|
| CLI framework | `click` (Python) | Simple, readable, well-documented |
| Scraping | `crawl4ai` | Handles JS-rendered pages, pagination, respects rate limits |
| Embeddings | OpenAI `text-embedding-3-small` | Low cost (~$0.0001/1K tokens), high quality |
| Vector store | ChromaDB (local) | SQLite-backed, zero config, file-based persistence |
| Generation | Anthropic `claude-haiku-4-5` | Fast, cheap, excellent structured output |
| Language | Python 3.11+ | |

---

## 5. Project Structure

```
CompetitorAnalyst/
├── cli.py                  # Entry point — click commands: ingest, query, list
├── ingestion/
│   ├── scraper.py          # crawl4ai-based fetcher for changelog + G2 pages
│   ├── chunker.py          # Splits raw text into semantic chunks
│   └── embedder.py         # Calls OpenAI embeddings API, returns vectors
├── storage/
│   └── vector_store.py     # ChromaDB wrapper — upsert, query, delete by source
├── retrieval/
│   └── retriever.py        # Similarity search + metadata filtering
├── generation/
│   └── answerer.py         # Builds prompt, calls Claude, formats output
├── config.py               # Competitor registry (name → URLs)
├── .env                    # OPENAI_API_KEY, ANTHROPIC_API_KEY (gitignored)
├── requirements.txt
└── data/                   # ChromaDB persists here (gitignored)
```

---

## 6. CLI Commands

### `ingest <competitor> [--dry-run] [--pages N]`

Scrapes and indexes competitor data.

- `--dry-run`: Prints scraped text to terminal, does not write to database. Use for Checkpoint 1 verification.
- `--pages N`: Number of G2 review pages to ingest (default: 5, ~50 reviews).

Behavior:
- Reads competitor URLs from `config.py`
- Scrapes changelog + G2 review pages
- Chunks, embeds, and upserts into ChromaDB
- On failure: warns and skips — never wipes existing data
- On re-run: upserts by unique chunk ID (no duplicates)

### `query "<question>" [--competitor NAME] [--days N]`

Answers a natural language question using ingested data.

- `--competitor`: Filter to a specific competitor (default: all)
- `--days N`: Only use chunks ingested within the last N days (default: 90)

Behavior:
- Embeds question via OpenAI
- Retrieves top-8 chunks from ChromaDB filtered by competitor + date
- If the most recently ingested chunk for that competitor is older than 30 days: prints staleness warning before answering (this is about freshness of the index, independent of the `--days` query window)
- If fewer than 3 chunks found: prints low-confidence warning
- If no chunks found: tells user to run `ingest` — does not call Claude
- Calls Claude with strict system prompt (sources-only, no training data)
- Outputs: summary + bullets with dual timestamps + sources

### `list-sources [--competitor NAME]`

Shows what's in the database.

Output: competitor name, source type, URL, chunk count, last ingested date.

---

## 7. Data Model

Each stored chunk carries:

| Field | Type | Example |
|---|---|---|
| `id` | string | `linear-changelog-0042` |
| `competitor` | string | `linear` |
| `source_type` | string | `changelog` or `g2_review` |
| `url` | string | `linear.app/changelog` |
| `date_scraped` | ISO date | `2026-05-28` |
| `event_date` | ISO date or `unknown` | `2026-03-15` |
| `chunk_index` | int | `42` |
| `text` | string | `"Launched Triage mode for..."` |

`id` is deterministic: `{competitor}-{source_type}-{url_hash}-{chunk_index}`. Enables safe upserts.

---

## 8. Chunking Strategy

**Changelogs:** One entry = one chunk. Each changelog entry is already a logical unit (date + feature description). Only split if an entry exceeds 500 tokens (rare).

**G2 reviews:** One review = one chunk. Never split a single review — preserves reviewer voice and star rating context.

**Fallback (long-form blog posts):** 500-token max with 50-token overlap.

Rule: chunk by meaning first, token count second.

---

## 9. Claude Prompt Design

### System prompt

```
You are a competitive intelligence analyst. Your job is to answer 
questions about competitors using ONLY the source excerpts provided below.

Rules:
- Do not use your training data. If the answer is not in the excerpts, 
  say: "I don't have enough ingested data to answer this — try running 
  ingest or widening your date range with --days."
- Every finding must include: source URL, event date (or "date unknown"), 
  and ingestion date. Never omit these.
- Format your response exactly as:

SUMMARY
[2-sentence executive summary]

KEY FINDINGS
• [Finding] (event: [date] | ingested: [date])
  → [source URL]

SOURCES
• [URL] (ingested: [date])
```

### User message structure

```
SOURCES
[1] {url} | ingested: {date_scraped} | event: {event_date}
    "{chunk text}"

[2] ...up to 8 excerpts

QUESTION
{user's natural language question}
```

---

## 10. Error Handling

| Scenario | Behavior |
|---|---|
| Scrape returns 403/429 | Warn, skip, leave existing data intact. Retry once with 5s backoff on 429. |
| Scrape returns JS-heavy page with no text | Warn: "Page may require authentication or is JS-rendered. Check URL." |
| No chunks match query | "No data found for [competitor]. Run: ingest [competitor]" |
| Most recent ingested chunk for competitor is > 30 days old | Staleness warning printed before answer (shows last ingestion date) |
| Fewer than 3 chunks retrieved | Low-confidence warning printed before answer |
| G2 review has no posted date | Store `event_date: "unknown"`, surface as "date unknown" in output |
| Re-ingesting same data | Upsert by deterministic ID — no duplicates created |
| Rate limiting on scrape | 2s delay between page requests by default. Back off and skip on repeated 429. |
| Claude called with 0 context chunks | Do not call Claude. Return "no data" message instead. |

---

## 11. config.py Structure

```python
COMPETITORS = {
    "linear": {
        "changelog_url": "https://linear.app/changelog",
        "g2_url": "https://www.g2.com/products/linear/reviews",
    },
    "notion": {
        "changelog_url": "https://www.notion.so/releases",
        "g2_url": "https://www.g2.com/products/notion/reviews",
    },
}
```

Adding a new competitor = one dict entry. No code changes elsewhere.

---

## 12. Demoable Build Phases

| Phase | What works | Demo you can give |
|---|---|---|
| 1 | `ingest --dry-run` | "It fetches and reads competitor pages" |
| 2 | `ingest` + `list-sources` | "It stores and indexes competitor data" |
| 3 | `query` returns full formatted answer | "Ask it anything — here's a leadership-ready answer" |
| 4 | Staleness warnings, low-confidence flags, edge cases | "It's honest about what it doesn't know" |

Each phase is independently demonstrable. Never be more than one phase from something working.

---

## 13. Test Plan

### Unit Tests

**scraper.py**
- [ ] Returns non-empty text for a known public URL
- [ ] Returns a structured warning (not exception) on 403
- [ ] Paginates correctly — fetches page 2 when page 1 succeeds
- [ ] Respects `--pages` limit

**chunker.py**
- [ ] Single short changelog entry → 1 chunk
- [ ] Long entry (>500 tokens) → splits into multiple chunks with overlap
- [ ] Single G2 review → always 1 chunk (never split)
- [ ] Empty input → returns empty list, no error

**embedder.py**
- [ ] Returns a vector of correct dimension (1536 for text-embedding-3-small)
- [ ] Handles batch of 10 chunks without error
- [ ] Fails gracefully on invalid API key with clear message

**vector_store.py**
- [ ] Upsert then retrieve returns same text
- [ ] Re-upsert same chunk ID → no duplicates (count stays the same)
- [ ] Filter by `competitor` returns only matching chunks
- [ ] Filter by `date_scraped` range returns correct subset
- [ ] Delete by competitor removes all associated chunks

**retriever.py**
- [ ] Returns top-K results ordered by similarity score
- [ ] Returns empty list (not error) when no chunks match
- [ ] Date filter correctly excludes chunks older than N days
- [ ] Low-chunk-count flag triggers when fewer than 3 results

**answerer.py**
- [ ] Does not call Claude when context chunks = 0
- [ ] System prompt is present in every Claude call
- [ ] Output contains SUMMARY, KEY FINDINGS, SOURCES sections
- [ ] Each finding includes event date and ingestion date

---

### Integration Tests (Checkpoint Tests)

**Checkpoint 1 — Scrape integrity**
- [ ] `ingest linear --dry-run` prints recognizable changelog text (not nav/footer noise)
- [ ] `ingest linear --dry-run` prints recognizable G2 review text

**Checkpoint 2 — Storage integrity**
- [ ] After `ingest linear`, `list-sources` shows competitor=linear, chunk count between 20–200, date_scraped = today
- [ ] Running `ingest linear` twice produces same chunk count (upsert, not duplicate)

**Checkpoint 3 — Answer quality**
- [ ] Ask a question whose answer you know from reading the changelog manually — verify the tool matches
- [ ] Ask a question about a competitor not yet ingested — verify it says "run ingest", does not hallucinate
- [ ] Ask a question with `--days 7` when all data is older — verify staleness warning appears

---

### Manual QA Checklist (Before Any Leadership Demo)

- [ ] Run `list-sources` — confirm data is less than 30 days old
- [ ] Ask one factual question you can verify against the actual changelog
- [ ] Confirm every bullet in the output has a source URL + two dates
- [ ] Ask a question the tool shouldn't know — confirm it says "I don't have enough ingested data"
- [ ] Re-run `ingest` if any data is stale

---

## 14. Out of Scope (v1)

- Job postings ingestion
- Scheduled / automated refresh
- Multi-user support
- Slack or email delivery of answers
- Web UI
- Sentiment scoring on G2 reviews
