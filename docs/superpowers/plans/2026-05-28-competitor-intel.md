# Competitive Intelligence CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local CLI tool that scrapes competitor changelogs and G2 reviews, stores them in a local vector database, and answers natural language questions with cited, leadership-ready output.

**Architecture:** Lean custom RAG pipeline — crawl4ai scrapes pages, OpenAI embeds chunks, ChromaDB stores them locally, Claude generates structured answers. No framework overhead; every layer is directly readable and debuggable.

**Tech Stack:** Python 3.11+, click, crawl4ai, openai (text-embedding-3-small), chromadb, anthropic (claude-haiku-4-5-20251001), python-dotenv, pytest

**Spec:** `docs/superpowers/specs/2026-05-28-competitor-intel-design.md`

---

## File Map

| File | Responsibility |
|---|---|
| `cli.py` | Entry point — click commands: ingest, query, list-sources |
| `config.py` | Competitor registry (name → URLs) |
| `ingestion/chunker.py` | Splits scraped text into semantic chunks with metadata |
| `ingestion/embedder.py` | Calls OpenAI embeddings API, returns vectors |
| `ingestion/scraper.py` | crawl4ai-based fetcher; handles pagination and rate limits |
| `storage/vector_store.py` | ChromaDB wrapper — upsert, query, get_sources, delete |
| `retrieval/retriever.py` | Embeds question, queries store, returns staleness/confidence flags |
| `generation/answerer.py` | Builds Claude prompt, calls API, returns formatted string |
| `tests/test_chunker.py` | Unit tests for chunker |
| `tests/test_vector_store.py` | Unit tests for vector store |
| `tests/test_retriever.py` | Unit tests for retriever |
| `tests/test_answerer.py` | Unit tests for answerer (mocked Claude) |
| `tests/test_scraper.py` | Unit tests for scraper (mocked crawl4ai) |

---

## Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `config.py`
- Create: `ingestion/__init__.py`
- Create: `storage/__init__.py`
- Create: `retrieval/__init__.py`
- Create: `generation/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create requirements.txt**

```
crawl4ai>=0.6.0
chromadb>=0.5.0
openai>=1.0.0
anthropic>=0.40.0
click>=8.0.0
python-dotenv>=1.0.0
pytest>=7.0.0
pytest-mock>=3.0.0
```

- [ ] **Step 2: Create .env.example**

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

- [ ] **Step 3: Create .gitignore**

```
.env
data/
__pycache__/
*.pyc
.pytest_cache/
```

- [ ] **Step 4: Create config.py**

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

- [ ] **Step 5: Create empty __init__.py files and copy .env**

```bash
touch ingestion/__init__.py storage/__init__.py retrieval/__init__.py generation/__init__.py tests/__init__.py
cp .env.example .env
# Fill in your actual API keys in .env before proceeding
```

- [ ] **Step 6: Install dependencies**

```bash
pip install -r requirements.txt
crawl4ai-setup
```

Expected: no errors. `crawl4ai-setup` installs Playwright browsers (~300MB, one-time).

- [ ] **Step 7: Commit**

```bash
git init
git add requirements.txt .env.example .gitignore config.py ingestion/__init__.py storage/__init__.py retrieval/__init__.py generation/__init__.py tests/__init__.py
git commit -m "chore: project scaffolding and dependencies"
```

---

## Task 2: Vector Store

**Files:**
- Create: `storage/vector_store.py`
- Create: `tests/test_vector_store.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_vector_store.py`:

```python
import pytest
import chromadb
from storage.vector_store import VectorStore

SAMPLE_CHUNKS = [
    {
        "id": "linear-changelog-abc123-0",
        "text": "Launched Triage mode for inbox-zero workflows.",
        "competitor": "linear",
        "source_type": "changelog",
        "url": "https://linear.app/changelog",
        "date_scraped": "2026-05-28",
        "event_date": "2026-03-15",
        "chunk_index": 0,
    },
    {
        "id": "linear-g2-def456-0",
        "text": "Onboarding took our team 3 weeks with no guided setup. ★★★",
        "competitor": "linear",
        "source_type": "g2_review",
        "url": "https://www.g2.com/products/linear/reviews",
        "date_scraped": "2026-05-28",
        "event_date": "2026-02-10",
        "chunk_index": 0,
    },
]

SAMPLE_EMBEDDING = [0.1] * 1536


@pytest.fixture
def store(tmp_path):
    return VectorStore(persist_dir=str(tmp_path / "chroma"))


def test_upsert_and_retrieve(store):
    store.upsert(SAMPLE_CHUNKS, [[0.1] * 1536, [0.2] * 1536])
    results = store.query(SAMPLE_EMBEDDING, competitor=None, cutoff_date=None, n_results=10)
    assert len(results) == 2
    texts = [r["text"] for r in results]
    assert any("Triage mode" in t for t in texts)


def test_upsert_no_duplicates(store):
    store.upsert(SAMPLE_CHUNKS, [[0.1] * 1536, [0.2] * 1536])
    store.upsert(SAMPLE_CHUNKS, [[0.1] * 1536, [0.2] * 1536])
    results = store.query(SAMPLE_EMBEDDING, competitor=None, cutoff_date=None, n_results=10)
    assert len(results) == 2


def test_query_filter_by_competitor(store):
    notion_chunk = {
        "id": "notion-changelog-xyz-0",
        "text": "Notion released database automations.",
        "competitor": "notion",
        "source_type": "changelog",
        "url": "https://notion.so/releases",
        "date_scraped": "2026-05-28",
        "event_date": "2026-04-01",
        "chunk_index": 0,
    }
    store.upsert(SAMPLE_CHUNKS + [notion_chunk], [[0.1] * 1536, [0.2] * 1536, [0.3] * 1536])
    results = store.query(SAMPLE_EMBEDDING, competitor="linear", cutoff_date=None, n_results=10)
    assert all(r["metadata"]["competitor"] == "linear" for r in results)


def test_query_filter_by_cutoff_date(store):
    old_chunk = {
        "id": "linear-changelog-old-0",
        "text": "Old feature from 2025.",
        "competitor": "linear",
        "source_type": "changelog",
        "url": "https://linear.app/changelog",
        "date_scraped": "2025-01-01",
        "event_date": "2025-01-01",
        "chunk_index": 0,
    }
    store.upsert(SAMPLE_CHUNKS + [old_chunk], [[0.1] * 1536, [0.2] * 1536, [0.3] * 1536])
    results = store.query(SAMPLE_EMBEDDING, competitor=None, cutoff_date="2026-01-01", n_results=10)
    assert all(r["metadata"]["date_scraped"] >= "2026-01-01" for r in results)
    assert len(results) == 2


def test_get_most_recent_date(store):
    store.upsert(SAMPLE_CHUNKS, [[0.1] * 1536, [0.2] * 1536])
    date = store.get_most_recent_date("linear")
    assert date == "2026-05-28"


def test_get_most_recent_date_no_data(store):
    date = store.get_most_recent_date("unknown")
    assert date is None


def test_get_sources(store):
    store.upsert(SAMPLE_CHUNKS, [[0.1] * 1536, [0.2] * 1536])
    sources = store.get_sources(competitor="linear")
    assert len(sources) == 2
    urls = [s["url"] for s in sources]
    assert "https://linear.app/changelog" in urls


def test_delete_by_competitor(store):
    store.upsert(SAMPLE_CHUNKS, [[0.1] * 1536, [0.2] * 1536])
    store.delete_by_competitor("linear")
    results = store.query(SAMPLE_EMBEDDING, competitor="linear", cutoff_date=None, n_results=10)
    assert len(results) == 0
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_vector_store.py -v
```

Expected: `ModuleNotFoundError: No module named 'storage.vector_store'`

- [ ] **Step 3: Implement storage/vector_store.py**

```python
import chromadb
from chromadb.config import Settings


class VectorStore:
    def __init__(self, persist_dir: str = "data/chroma"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name="competitor_intel",
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        self._collection.upsert(
            ids=[c["id"] for c in chunks],
            embeddings=embeddings,
            documents=[c["text"] for c in chunks],
            metadatas=[
                {
                    "competitor": c["competitor"],
                    "source_type": c["source_type"],
                    "url": c["url"],
                    "date_scraped": c["date_scraped"],
                    "event_date": c["event_date"],
                    "chunk_index": c["chunk_index"],
                }
                for c in chunks
            ],
        )

    def query(
        self,
        embedding: list[float],
        competitor: str | None,
        cutoff_date: str | None,
        n_results: int = 8,
    ) -> list[dict]:
        where: dict = {}
        conditions = []
        if competitor:
            conditions.append({"competitor": {"$eq": competitor}})
        if cutoff_date:
            conditions.append({"date_scraped": {"$gte": cutoff_date}})

        if len(conditions) == 2:
            where = {"$and": conditions}
        elif len(conditions) == 1:
            where = conditions[0]

        count = self._collection.count()
        if count == 0:
            return []

        actual_n = min(n_results, count)
        kwargs = {"query_embeddings": [embedding], "n_results": actual_n}
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)
        if not results["documents"] or not results["documents"][0]:
            return []

        return [
            {"text": doc, "metadata": meta}
            for doc, meta in zip(results["documents"][0], results["metadatas"][0])
        ]

    def get_most_recent_date(self, competitor: str) -> str | None:
        results = self._collection.get(
            where={"competitor": {"$eq": competitor}},
            include=["metadatas"],
        )
        if not results["metadatas"]:
            return None
        dates = [m["date_scraped"] for m in results["metadatas"]]
        return max(dates)

    def get_sources(self, competitor: str | None = None) -> list[dict]:
        where = {"competitor": {"$eq": competitor}} if competitor else {}
        kwargs = {"include": ["metadatas"]}
        if where:
            kwargs["where"] = where
        results = self._collection.get(**kwargs)

        seen: dict[str, dict] = {}
        for meta in results["metadatas"]:
            key = f"{meta['competitor']}-{meta['source_type']}-{meta['url']}"
            if key not in seen:
                seen[key] = {
                    "competitor": meta["competitor"],
                    "source_type": meta["source_type"],
                    "url": meta["url"],
                    "chunk_count": 0,
                    "last_ingested": meta["date_scraped"],
                }
            seen[key]["chunk_count"] += 1
            if meta["date_scraped"] > seen[key]["last_ingested"]:
                seen[key]["last_ingested"] = meta["date_scraped"]
        return list(seen.values())

    def delete_by_competitor(self, competitor: str) -> None:
        self._collection.delete(where={"competitor": {"$eq": competitor}})
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_vector_store.py -v
```

Expected: all 8 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add storage/vector_store.py tests/test_vector_store.py
git commit -m "feat: add ChromaDB vector store with upsert, query, and source listing"
```

---

## Task 3: Chunker

**Files:**
- Create: `ingestion/chunker.py`
- Create: `tests/test_chunker.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_chunker.py`:

```python
import pytest
from ingestion.chunker import chunk_changelog, chunk_reviews, chunk_by_tokens

DATE_SCRAPED = "2026-05-28"
URL = "https://linear.app/changelog"
COMPETITOR = "linear"


def test_chunk_changelog_single_entry():
    text = "## March 15, 2026\nLaunched Triage mode for inbox-zero workflows."
    chunks = chunk_changelog(text, COMPETITOR, URL, DATE_SCRAPED)
    assert len(chunks) == 1
    assert "Triage mode" in chunks[0]["text"]
    assert chunks[0]["event_date"] == "2026-03-15"
    assert chunks[0]["competitor"] == "linear"
    assert chunks[0]["source_type"] == "changelog"


def test_chunk_changelog_multiple_entries():
    text = (
        "## March 15, 2026\nLaunched Triage mode.\n\n"
        "## February 10, 2026\nAdded burndown charts."
    )
    chunks = chunk_changelog(text, COMPETITOR, URL, DATE_SCRAPED)
    assert len(chunks) == 2
    dates = {c["event_date"] for c in chunks}
    assert "2026-03-15" in dates
    assert "2026-02-10" in dates


def test_chunk_changelog_no_date_header():
    text = "Some changelog text with no date."
    chunks = chunk_changelog(text, COMPETITOR, URL, DATE_SCRAPED)
    assert len(chunks) == 1
    assert chunks[0]["event_date"] == "unknown"


def test_chunk_reviews_single_review():
    text = "★★★★★ Great tool\nOnboarding took our team 3 weeks with no guided setup."
    chunks = chunk_reviews(text, COMPETITOR, "https://g2.com/linear/reviews", DATE_SCRAPED)
    assert len(chunks) == 1
    assert chunks[0]["source_type"] == "g2_review"
    assert chunks[0]["text"] != ""


def test_chunk_reviews_multiple_reviews():
    text = (
        "★★★★★ First review\nGreat product.\n\n---\n\n"
        "★★★ Second review\nNot great onboarding."
    )
    chunks = chunk_reviews(text, COMPETITOR, "https://g2.com/linear/reviews", DATE_SCRAPED)
    assert len(chunks) == 2


def test_chunk_ids_are_deterministic():
    text = "## March 15, 2026\nLaunched Triage mode."
    chunks1 = chunk_changelog(text, COMPETITOR, URL, DATE_SCRAPED)
    chunks2 = chunk_changelog(text, COMPETITOR, URL, DATE_SCRAPED)
    assert chunks1[0]["id"] == chunks2[0]["id"]


def test_chunk_by_tokens_splits_long_text():
    long_text = "word " * 600
    chunks = chunk_by_tokens(long_text, max_tokens=500, overlap=50)
    assert len(chunks) > 1


def test_chunk_by_tokens_short_text():
    short_text = "Just a short sentence."
    chunks = chunk_by_tokens(short_text, max_tokens=500, overlap=50)
    assert len(chunks) == 1
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_chunker.py -v
```

Expected: `ModuleNotFoundError: No module named 'ingestion.chunker'`

- [ ] **Step 3: Implement ingestion/chunker.py**

```python
import hashlib
import re
from datetime import datetime


_MONTH_MAP = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}

_DATE_PATTERNS = [
    # ISO: 2026-03-15
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), lambda m: f"{m.group(1)}-{m.group(2)}-{m.group(3)}"),
    # Month DD, YYYY: March 15, 2026
    (re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(\d{4})\b", re.I),
     lambda m: f"{m.group(3)}-{_MONTH_MAP[m.group(1).lower()]}-{m.group(2).zfill(2)}"),
    # Month YYYY: March 2026
    (re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\b", re.I),
     lambda m: f"{m.group(2)}-{_MONTH_MAP[m.group(1).lower()]}-01"),
]


def _extract_date(text: str) -> str:
    for pattern, formatter in _DATE_PATTERNS:
        match = pattern.search(text)
        if match:
            return formatter(match)
    return "unknown"


def _url_hash(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:8]


def _make_chunk(
    text: str,
    competitor: str,
    source_type: str,
    url: str,
    date_scraped: str,
    event_date: str,
    index: int,
) -> dict:
    uid = f"{competitor}-{source_type}-{_url_hash(url)}-{index}"
    return {
        "id": uid,
        "text": text.strip(),
        "competitor": competitor,
        "source_type": source_type,
        "url": url,
        "date_scraped": date_scraped,
        "event_date": event_date,
        "chunk_index": index,
    }


def chunk_changelog(text: str, competitor: str, url: str, date_scraped: str) -> list[dict]:
    header_pattern = re.compile(r"^#{1,3}\s+.+", re.MULTILINE)
    matches = list(header_pattern.finditer(text))

    if not matches:
        return [_make_chunk(text, competitor, "changelog", url, date_scraped, _extract_date(text), 0)]

    chunks = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        entry_text = text[start:end].strip()
        if not entry_text:
            continue
        event_date = _extract_date(match.group())
        if len(entry_text.split()) > 500:
            sub_chunks = chunk_by_tokens(entry_text, max_tokens=500, overlap=50)
            for j, sub in enumerate(sub_chunks):
                chunks.append(_make_chunk(sub, competitor, "changelog", url, date_scraped, event_date, len(chunks)))
        else:
            chunks.append(_make_chunk(entry_text, competitor, "changelog", url, date_scraped, event_date, len(chunks)))
    return chunks


def chunk_reviews(text: str, competitor: str, url: str, date_scraped: str) -> list[dict]:
    parts = re.split(r"\n\s*---\s*\n", text)
    if len(parts) == 1:
        parts = re.split(r"\n{2,}", text)

    chunks = []
    for i, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue
        event_date = _extract_date(part)
        chunks.append(_make_chunk(part, competitor, "g2_review", url, date_scraped, event_date, i))
    return chunks


def chunk_by_tokens(text: str, max_tokens: int = 500, overlap: int = 50) -> list[str]:
    words = text.split()
    if len(words) <= max_tokens:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunks.append(" ".join(words[start:end]))
        start += max_tokens - overlap
    return chunks
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_chunker.py -v
```

Expected: all 8 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add ingestion/chunker.py tests/test_chunker.py
git commit -m "feat: add semantic chunker for changelogs and G2 reviews"
```

---

## Task 4: Embedder

**Files:**
- Create: `ingestion/embedder.py`
- Create: `tests/test_embedder.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_embedder.py`:

```python
import pytest
from unittest.mock import MagicMock, patch
from ingestion.embedder import embed_texts, embed_query

FAKE_VECTOR = [0.1] * 1536


def _mock_response(n: int):
    response = MagicMock()
    response.data = [MagicMock(embedding=FAKE_VECTOR) for _ in range(n)]
    return response


def test_embed_texts_returns_correct_count(mocker):
    mock_client = mocker.patch("ingestion.embedder._client")
    mock_client.embeddings.create.return_value = _mock_response(3)
    result = embed_texts(["a", "b", "c"])
    assert len(result) == 3
    assert len(result[0]) == 1536


def test_embed_texts_batches_large_input(mocker):
    mock_client = mocker.patch("ingestion.embedder._client")
    mock_client.embeddings.create.return_value = _mock_response(100)
    texts = ["text"] * 150
    result = embed_texts(texts)
    assert mock_client.embeddings.create.call_count == 2
    assert len(result) == 150


def test_embed_query_returns_single_vector(mocker):
    mock_client = mocker.patch("ingestion.embedder._client")
    mock_client.embeddings.create.return_value = _mock_response(1)
    result = embed_query("What has Linear shipped?")
    assert len(result) == 1536


def test_embed_texts_invalid_api_key(mocker):
    mock_client = mocker.patch("ingestion.embedder._client")
    mock_client.embeddings.create.side_effect = Exception("Invalid API key")
    with pytest.raises(RuntimeError, match="Embedding failed"):
        embed_texts(["hello"])
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_embedder.py -v
```

Expected: `ModuleNotFoundError: No module named 'ingestion.embedder'`

- [ ] **Step 3: Implement ingestion/embedder.py**

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

_MODEL = "text-embedding-3-small"
_BATCH_SIZE = 100


def embed_texts(texts: list[str]) -> list[list[float]]:
    try:
        results = []
        for i in range(0, len(texts), _BATCH_SIZE):
            batch = texts[i : i + _BATCH_SIZE]
            response = _client.embeddings.create(input=batch, model=_MODEL)
            results.extend([item.embedding for item in response.data])
        return results
    except Exception as e:
        raise RuntimeError(f"Embedding failed: {e}") from e


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_embedder.py -v
```

Expected: all 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add ingestion/embedder.py tests/test_embedder.py
git commit -m "feat: add OpenAI embedder with batching and error handling"
```

---

## Task 5: Scraper

**Files:**
- Create: `ingestion/scraper.py`
- Create: `tests/test_scraper.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_scraper.py`:

```python
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from ingestion.scraper import scrape_url, scrape_paginated


def _mock_crawler_success(text: str):
    result = MagicMock()
    result.success = True
    result.markdown = text
    crawler = MagicMock()
    crawler.__aenter__ = AsyncMock(return_value=crawler)
    crawler.__aexit__ = AsyncMock(return_value=None)
    crawler.arun = AsyncMock(return_value=result)
    return crawler


def _mock_crawler_failure():
    result = MagicMock()
    result.success = False
    result.markdown = ""
    crawler = MagicMock()
    crawler.__aenter__ = AsyncMock(return_value=crawler)
    crawler.__aexit__ = AsyncMock(return_value=None)
    crawler.arun = AsyncMock(return_value=result)
    return crawler


def test_scrape_url_success(mocker):
    mocker.patch("ingestion.scraper.AsyncWebCrawler", return_value=_mock_crawler_success("# Changelog\nLaunched Triage mode."))
    mocker.patch("ingestion.scraper.time.sleep")
    result = scrape_url("https://linear.app/changelog")
    assert result is not None
    assert "Triage mode" in result


def test_scrape_url_failure_returns_none(mocker, capsys):
    mocker.patch("ingestion.scraper.AsyncWebCrawler", return_value=_mock_crawler_failure())
    mocker.patch("ingestion.scraper.time.sleep")
    result = scrape_url("https://linear.app/changelog")
    assert result is None


def test_scrape_url_exception_returns_none(mocker, capsys):
    mocker.patch("ingestion.scraper.AsyncWebCrawler", side_effect=Exception("network error"))
    mocker.patch("ingestion.scraper.time.sleep")
    result = scrape_url("https://linear.app/changelog")
    assert result is None


def test_scrape_paginated_returns_multiple_pages(mocker):
    mocker.patch("ingestion.scraper.AsyncWebCrawler", side_effect=[
        _mock_crawler_success("Page 1 reviews"),
        _mock_crawler_success("Page 2 reviews"),
        _mock_crawler_success("Page 3 reviews"),
    ])
    mocker.patch("ingestion.scraper.time.sleep")
    results = scrape_paginated("https://g2.com/linear/reviews", pages=3)
    assert len(results) == 3
    assert results[0] == "Page 1 reviews"


def test_scrape_paginated_respects_pages_limit(mocker):
    mocker.patch("ingestion.scraper.AsyncWebCrawler", return_value=_mock_crawler_success("Page content"))
    mocker.patch("ingestion.scraper.time.sleep")
    results = scrape_paginated("https://g2.com/linear/reviews", pages=2)
    assert len(results) == 2


def test_scrape_paginated_skips_failed_pages(mocker):
    mocker.patch("ingestion.scraper.AsyncWebCrawler", side_effect=[
        _mock_crawler_success("Page 1"),
        _mock_crawler_failure(),
        _mock_crawler_success("Page 3"),
    ])
    mocker.patch("ingestion.scraper.time.sleep")
    results = scrape_paginated("https://g2.com/linear/reviews", pages=3)
    assert len(results) == 2
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_scraper.py -v
```

Expected: `ModuleNotFoundError: No module named 'ingestion.scraper'`

- [ ] **Step 3: Implement ingestion/scraper.py**

```python
import asyncio
import sys
import time

from crawl4ai import AsyncWebCrawler


def scrape_url(url: str, delay: float = 2.0) -> str | None:
    async def _fetch():
        async with AsyncWebCrawler() as crawler:
            result = await crawler.arun(url=url)
            if result.success and result.markdown:
                return result.markdown
            return None

    time.sleep(delay)
    try:
        return asyncio.run(_fetch())
    except Exception as e:
        print(f"⚠ Could not fetch {url}: {e}", file=sys.stderr)
        return None


def scrape_paginated(base_url: str, pages: int = 5, delay: float = 2.0) -> list[str]:
    results = []
    for page_num in range(1, pages + 1):
        url = f"{base_url}?page={page_num}" if page_num > 1 else base_url
        text = scrape_url(url, delay=delay)
        if text:
            results.append(text)
        else:
            print(f"⚠ Skipping page {page_num} for {base_url}", file=sys.stderr)
    return results
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_scraper.py -v
```

Expected: all 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add ingestion/scraper.py tests/test_scraper.py
git commit -m "feat: add crawl4ai scraper with pagination and graceful failure"
```

---

## Task 6: Retriever

**Files:**
- Create: `retrieval/retriever.py`
- Create: `tests/test_retriever.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_retriever.py`:

```python
import pytest
from datetime import date, timedelta
from unittest.mock import MagicMock
from retrieval.retriever import retrieve

FAKE_VECTOR = [0.1] * 1536
TODAY = date.today().isoformat()
OLD_DATE = (date.today() - timedelta(days=45)).isoformat()
VERY_OLD_DATE = (date.today() - timedelta(days=91)).isoformat()


def _make_chunk(date_scraped: str, competitor: str = "linear") -> dict:
    return {
        "text": "Some content",
        "metadata": {
            "competitor": competitor,
            "source_type": "changelog",
            "url": "https://linear.app/changelog",
            "date_scraped": date_scraped,
            "event_date": "2026-03-15",
        },
    }


@pytest.fixture
def mock_store():
    return MagicMock()


@pytest.fixture
def mock_embed(mocker):
    return mocker.patch("retrieval.retriever.embed_query", return_value=FAKE_VECTOR)


def test_returns_chunks(mock_store, mock_embed):
    mock_store.get_most_recent_date.return_value = TODAY
    mock_store.query.return_value = [_make_chunk(TODAY)]
    chunks, is_stale, is_low_confidence = retrieve("What shipped?", mock_store)
    assert len(chunks) == 1
    assert not is_stale
    assert is_low_confidence  # fewer than 3 chunks


def test_stale_flag_when_data_old(mock_store, mock_embed):
    mock_store.get_most_recent_date.return_value = OLD_DATE
    mock_store.query.return_value = [_make_chunk(OLD_DATE)] * 5
    _, is_stale, _ = retrieve("What shipped?", mock_store, competitor="linear")
    assert is_stale


def test_not_stale_when_data_fresh(mock_store, mock_embed):
    mock_store.get_most_recent_date.return_value = TODAY
    mock_store.query.return_value = [_make_chunk(TODAY)] * 5
    _, is_stale, _ = retrieve("What shipped?", mock_store)
    assert not is_stale


def test_low_confidence_when_fewer_than_3(mock_store, mock_embed):
    mock_store.get_most_recent_date.return_value = TODAY
    mock_store.query.return_value = [_make_chunk(TODAY), _make_chunk(TODAY)]
    _, _, is_low_confidence = retrieve("What shipped?", mock_store)
    assert is_low_confidence


def test_not_low_confidence_when_3_or_more(mock_store, mock_embed):
    mock_store.get_most_recent_date.return_value = TODAY
    mock_store.query.return_value = [_make_chunk(TODAY)] * 3
    _, _, is_low_confidence = retrieve("What shipped?", mock_store)
    assert not is_low_confidence


def test_no_data_returns_empty(mock_store, mock_embed):
    mock_store.get_most_recent_date.return_value = None
    mock_store.query.return_value = []
    chunks, is_stale, is_low_confidence = retrieve("What shipped?", mock_store)
    assert chunks == []
    assert not is_stale
    assert is_low_confidence


def test_cutoff_date_passed_correctly(mock_store, mock_embed):
    mock_store.get_most_recent_date.return_value = TODAY
    mock_store.query.return_value = []
    retrieve("What shipped?", mock_store, days=30)
    kwargs = mock_store.query.call_args.kwargs
    expected_cutoff = (date.today() - timedelta(days=30)).isoformat()
    assert kwargs["cutoff_date"] == expected_cutoff
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_retriever.py -v
```

Expected: `ModuleNotFoundError: No module named 'retrieval.retriever'`

- [ ] **Step 3: Implement retrieval/retriever.py**

```python
from datetime import date, timedelta
from ingestion.embedder import embed_query
from storage.vector_store import VectorStore

_STALENESS_DAYS = 30
_LOW_CONFIDENCE_THRESHOLD = 3


def retrieve(
    question: str,
    store: VectorStore,
    competitor: str | None = None,
    days: int = 90,
    n_results: int = 8,
) -> tuple[list[dict], bool, bool]:
    most_recent = store.get_most_recent_date(competitor or "")
    is_stale = False
    if most_recent:
        cutoff_stale = (date.today() - timedelta(days=_STALENESS_DAYS)).isoformat()
        is_stale = most_recent < cutoff_stale

    cutoff_date = (date.today() - timedelta(days=days)).isoformat()
    embedding = embed_query(question)
    chunks = store.query(
        embedding=embedding,
        competitor=competitor,
        cutoff_date=cutoff_date,
        n_results=n_results,
    )
    is_low_confidence = len(chunks) < _LOW_CONFIDENCE_THRESHOLD
    return chunks, is_stale, is_low_confidence
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_retriever.py -v
```

Expected: all 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add retrieval/retriever.py tests/test_retriever.py
git commit -m "feat: add retriever with staleness and low-confidence detection"
```

---

## Task 7: Answerer

**Files:**
- Create: `generation/answerer.py`
- Create: `tests/test_answerer.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_answerer.py`:

```python
import pytest
from unittest.mock import MagicMock
from generation.answerer import answer, build_prompt, NO_DATA_MESSAGE

SAMPLE_CHUNKS = [
    {
        "text": "Launched Triage mode for inbox-zero workflows.",
        "metadata": {
            "url": "https://linear.app/changelog",
            "date_scraped": "2026-05-28",
            "event_date": "2026-03-15",
        },
    },
    {
        "text": "Added burndown charts to project views.",
        "metadata": {
            "url": "https://linear.app/changelog",
            "date_scraped": "2026-05-28",
            "event_date": "2026-04-01",
        },
    },
    {
        "text": "GitHub PR status syncs bidirectionally.",
        "metadata": {
            "url": "https://linear.app/changelog",
            "date_scraped": "2026-05-28",
            "event_date": "2026-03-20",
        },
    },
]


def test_answer_returns_no_data_message_when_no_chunks(mocker):
    mock_client = mocker.patch("generation.answerer._client")
    result = answer("What shipped?", [])
    assert result == NO_DATA_MESSAGE
    mock_client.messages.create.assert_not_called()


def test_answer_calls_claude_with_chunks(mocker):
    mock_client = mocker.patch("generation.answerer._client")
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="SUMMARY\nLinear shipped X.\n\nKEY FINDINGS\n• Feature A (event: 2026-03-15 | ingested: 2026-05-28)\n  → https://linear.app/changelog\n\nSOURCES\n• https://linear.app/changelog (ingested: 2026-05-28)")]
    mock_client.messages.create.return_value = mock_response
    result = answer("What shipped?", SAMPLE_CHUNKS)
    assert mock_client.messages.create.called
    assert result == mock_response.content[0].text


def test_build_prompt_includes_all_chunks():
    system, user = build_prompt("What shipped?", SAMPLE_CHUNKS)
    for chunk in SAMPLE_CHUNKS:
        assert chunk["text"] in user


def test_build_prompt_includes_dates_in_user_message():
    system, user = build_prompt("What shipped?", SAMPLE_CHUNKS)
    assert "2026-05-28" in user
    assert "2026-03-15" in user


def test_build_prompt_system_contains_format_instructions():
    system, user = build_prompt("What shipped?", SAMPLE_CHUNKS)
    assert "SUMMARY" in system
    assert "KEY FINDINGS" in system
    assert "SOURCES" in system
    assert "training data" in system.lower() or "only" in system.lower()


def test_build_prompt_includes_question():
    system, user = build_prompt("What has Linear shipped recently?", SAMPLE_CHUNKS)
    assert "What has Linear shipped recently?" in user
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_answerer.py -v
```

Expected: `ModuleNotFoundError: No module named 'generation.answerer'`

- [ ] **Step 3: Implement generation/answerer.py**

```python
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()
_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

_MODEL = "claude-haiku-4-5-20251001"
_MAX_TOKENS = 1024

NO_DATA_MESSAGE = (
    "No ingested data found for this query. "
    "Run `ingest <competitor>` to add data, or widen your date range with `--days`."
)

_SYSTEM_PROMPT = """You are a competitive intelligence analyst. Answer questions about competitors using ONLY the source excerpts provided. Do not use your training data.

If the answer is not in the excerpts, respond exactly with:
"I don't have enough ingested data to answer this — try running ingest or widening your date range with --days."

Format your response exactly as follows:

SUMMARY
[2-sentence executive summary of the key findings]

KEY FINDINGS
• [Finding] (event: [event_date] | ingested: [date_scraped])
  → [source URL]

SOURCES
• [URL] (ingested: [date_scraped])

Rules:
- Every finding must include event date (or "date unknown") and ingestion date. Never omit these.
- List only URLs that were actually used in your findings under SOURCES.
- Be specific and factual. Avoid vague generalizations."""


def build_prompt(question: str, chunks: list[dict]) -> tuple[str, str]:
    source_lines = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        source_lines.append(
            f'[{i}] {meta["url"]} | ingested: {meta["date_scraped"]} | event: {meta["event_date"]}\n'
            f'    "{chunk["text"]}"'
        )

    user_message = "SOURCES\n" + "\n\n".join(source_lines) + f"\n\nQUESTION\n{question}"
    return _SYSTEM_PROMPT, user_message


def answer(question: str, chunks: list[dict]) -> str:
    if not chunks:
        return NO_DATA_MESSAGE

    system, user = build_prompt(question, chunks)
    response = _client.messages.create(
        model=_MODEL,
        max_tokens=_MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
pytest tests/test_answerer.py -v
```

Expected: all 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add generation/answerer.py tests/test_answerer.py
git commit -m "feat: add Claude-powered answerer with strict citation prompt"
```

---

## Task 8: CLI

**Files:**
- Create: `cli.py`

- [ ] **Step 1: Create cli.py**

```python
import sys
from datetime import date
import click
from config import COMPETITORS
from ingestion.scraper import scrape_url, scrape_paginated
from ingestion.chunker import chunk_changelog, chunk_reviews
from ingestion.embedder import embed_texts
from storage.vector_store import VectorStore
from retrieval.retriever import retrieve
from generation.answerer import answer, NO_DATA_MESSAGE

_store = VectorStore()


@click.group()
def cli():
    pass


@cli.command()
@click.argument("competitor")
@click.option("--dry-run", is_flag=True, help="Print scraped text without storing.")
@click.option("--pages", default=5, show_default=True, help="Number of G2 review pages to ingest.")
def ingest(competitor: str, dry_run: bool, pages: int):
    """Scrape and index competitor changelog and G2 reviews."""
    if competitor not in COMPETITORS:
        click.echo(f"Unknown competitor '{competitor}'. Add it to config.py.", err=True)
        click.echo(f"Known competitors: {', '.join(COMPETITORS)}")
        sys.exit(1)

    cfg = COMPETITORS[competitor]
    today = date.today().isoformat()
    all_chunks = []

    click.echo(f"→ Fetching changelog: {cfg['changelog_url']}")
    changelog_text = scrape_url(cfg["changelog_url"])
    if changelog_text:
        if dry_run:
            click.echo("--- CHANGELOG (dry run) ---")
            click.echo(changelog_text[:2000])
        else:
            chunks = chunk_changelog(changelog_text, competitor, cfg["changelog_url"], today)
            all_chunks.extend(chunks)
            click.echo(f"  ✓ {len(chunks)} changelog chunks ready")
    else:
        click.echo(f"  ⚠ Could not fetch changelog — skipping.", err=True)

    click.echo(f"→ Fetching G2 reviews ({pages} pages): {cfg['g2_url']}")
    review_pages = scrape_paginated(cfg["g2_url"], pages=pages)
    review_chunks = []
    for page_text in review_pages:
        if dry_run:
            click.echo("--- G2 REVIEWS (dry run) ---")
            click.echo(page_text[:2000])
        else:
            review_chunks.extend(chunk_reviews(page_text, competitor, cfg["g2_url"], today))
    if not dry_run:
        all_chunks.extend(review_chunks)
        click.echo(f"  ✓ {len(review_chunks)} review chunks ready")

    if dry_run or not all_chunks:
        if not dry_run:
            click.echo("⚠ No data ingested.")
        return

    click.echo(f"→ Embedding {len(all_chunks)} chunks...")
    texts = [c["text"] for c in all_chunks]
    embeddings = embed_texts(texts)

    click.echo("→ Storing in ChromaDB...")
    _store.upsert(all_chunks, embeddings)
    click.echo(f"✓ Ingested {len(all_chunks)} chunks for '{competitor}'.")


@cli.command()
@click.argument("question")
@click.option("--competitor", default=None, help="Filter to a specific competitor.")
@click.option("--days", default=90, show_default=True, help="Only use data ingested within this many days.")
def query(question: str, competitor: str | None, days: int):
    """Answer a natural language question using ingested data."""
    chunks, is_stale, is_low_confidence = retrieve(question, _store, competitor=competitor, days=days)

    if not chunks:
        click.echo(NO_DATA_MESSAGE)
        return

    if is_stale:
        most_recent = _store.get_most_recent_date(competitor or "")
        click.echo(f"⚠ Warning: data for '{competitor or 'all competitors'}' was last ingested {most_recent}.")
        click.echo("  Answers may be outdated. Run `ingest <competitor>` to refresh.\n")

    if is_low_confidence:
        click.echo(f"⚠ Only {len(chunks)} relevant excerpt(s) found. Answer confidence: LOW.\n")

    result = answer(question, chunks)
    click.echo(result)


@cli.command("list-sources")
@click.option("--competitor", default=None, help="Filter to a specific competitor.")
def list_sources(competitor: str | None):
    """Show what's indexed in the database."""
    sources = _store.get_sources(competitor=competitor)
    if not sources:
        msg = f"No data found for '{competitor}'." if competitor else "Database is empty."
        click.echo(msg)
        click.echo("Run: ingest <competitor>")
        return

    click.echo(f"{'COMPETITOR':<12} {'TYPE':<12} {'CHUNKS':<8} {'LAST INGESTED':<14} URL")
    click.echo("-" * 80)
    for s in sorted(sources, key=lambda x: (x["competitor"], x["source_type"])):
        click.echo(
            f"{s['competitor']:<12} {s['source_type']:<12} {s['chunk_count']:<8} "
            f"{s['last_ingested']:<14} {s['url']}"
        )


if __name__ == "__main__":
    cli()
```

- [ ] **Step 2: Verify the CLI entry points load without errors**

```bash
python cli.py --help
```

Expected output:
```
Usage: cli.py [OPTIONS] COMMAND [ARGS]...

Options:
  --help  Show this message and exit.

Commands:
  ingest        Scrape and index competitor changelog and G2 reviews.
  list-sources  Show what's indexed in the database.
  query         Answer a natural language question using ingested data.
```

- [ ] **Step 3: Verify ingest --help**

```bash
python cli.py ingest --help
```

Expected: shows `--dry-run` and `--pages` options.

- [ ] **Step 4: Verify query --help**

```bash
python cli.py query --help
```

Expected: shows `--competitor` and `--days` options.

- [ ] **Step 5: Commit**

```bash
git add cli.py
git commit -m "feat: add CLI with ingest, query, and list-sources commands"
```

---

## Task 9: Integration Checkpoint Tests

**Files:**
- Create: `tests/test_integration.py`

These tests wire all components together using a temp ChromaDB directory. They do not call real external APIs — they use mocked scrapers and embedders to verify the full pipeline logic.

- [ ] **Step 1: Write integration tests**

Create `tests/test_integration.py`:

```python
import pytest
from datetime import date, timedelta
from unittest.mock import patch
from storage.vector_store import VectorStore
from ingestion.chunker import chunk_changelog, chunk_reviews
from retrieval.retriever import retrieve
from generation.answerer import answer, NO_DATA_MESSAGE

TODAY = date.today().isoformat()
OLD_DATE = (date.today() - timedelta(days=45)).isoformat()

CHANGELOG_TEXT = """## March 15, 2026
Launched Triage mode for inbox-zero workflows.

## February 10, 2026
Added burndown charts to project views.

## January 5, 2026
GitHub PR status now syncs bidirectionally."""

REVIEW_TEXT = """★★★★★ Great for engineering teams
Linear is fast and the keyboard shortcuts are excellent. Reviewed February 2026.

---

★★★ Onboarding is rough
Onboarding took our team 3 weeks with no guided setup. January 2026."""


@pytest.fixture
def store(tmp_path):
    return VectorStore(persist_dir=str(tmp_path / "chroma"))


@pytest.fixture
def ingested_store(store):
    chunks = chunk_changelog(CHANGELOG_TEXT, "linear", "https://linear.app/changelog", TODAY)
    chunks += chunk_reviews(REVIEW_TEXT, "linear", "https://g2.com/linear/reviews", TODAY)
    fake_embeddings = [[(i + 1) * 0.001] * 1536 for i in range(len(chunks))]
    store.upsert(chunks, fake_embeddings)
    return store


def test_checkpoint_1_chunker_produces_changelog_entries():
    chunks = chunk_changelog(CHANGELOG_TEXT, "linear", "https://linear.app/changelog", TODAY)
    assert len(chunks) == 3
    assert all(c["source_type"] == "changelog" for c in chunks)
    assert all(c["event_date"] != "unknown" for c in chunks)


def test_checkpoint_1_chunker_produces_review_entries():
    chunks = chunk_reviews(REVIEW_TEXT, "linear", "https://g2.com/linear/reviews", TODAY)
    assert len(chunks) == 2
    assert all(c["source_type"] == "g2_review" for c in chunks)


def test_checkpoint_2_storage_no_duplicates_on_reingest(ingested_store):
    chunks = chunk_changelog(CHANGELOG_TEXT, "linear", "https://linear.app/changelog", TODAY)
    chunks += chunk_reviews(REVIEW_TEXT, "linear", "https://g2.com/linear/reviews", TODAY)
    fake_embeddings = [[(i + 1) * 0.001] * 1536 for i in range(len(chunks))]
    ingested_store.upsert(chunks, fake_embeddings)
    sources = ingested_store.get_sources(competitor="linear")
    total_chunks = sum(s["chunk_count"] for s in sources)
    assert total_chunks == 5


def test_checkpoint_2_list_sources_shows_correct_metadata(ingested_store):
    sources = ingested_store.get_sources(competitor="linear")
    assert len(sources) == 2
    source_types = {s["source_type"] for s in sources}
    assert "changelog" in source_types
    assert "g2_review" in source_types
    assert all(s["last_ingested"] == TODAY for s in sources)


def test_checkpoint_3_query_unknown_competitor_returns_no_data(store):
    fake_embed = [0.1] * 1536
    with patch("retrieval.retriever.embed_query", return_value=fake_embed):
        chunks, _, _ = retrieve("What shipped?", store, competitor="figma")
    assert chunks == []


def test_checkpoint_3_stale_data_flagged(store):
    chunks = chunk_changelog(CHANGELOG_TEXT, "linear", "https://linear.app/changelog", OLD_DATE)
    fake_embeddings = [[0.1] * 1536 for _ in chunks]
    store.upsert(chunks, fake_embeddings)
    fake_embed = [0.1] * 1536
    with patch("retrieval.retriever.embed_query", return_value=fake_embed):
        _, is_stale, _ = retrieve("What shipped?", store, competitor="linear")
    assert is_stale


def test_checkpoint_3_answerer_does_not_call_claude_with_empty_chunks():
    result = answer("What shipped?", [])
    assert result == NO_DATA_MESSAGE
```

- [ ] **Step 2: Run all tests**

```bash
pytest tests/ -v
```

Expected: all tests PASS (unit + integration). Zero failures.

- [ ] **Step 3: Run the manual QA checklist**

Open a terminal and run each step. Use your real `.env` API keys.

```bash
# Verify ingest --dry-run fetches real text (Checkpoint 1)
python cli.py ingest linear --dry-run

# Verify text shown is recognizable changelog content (not nav/footer noise)
# If output looks like menus or ads, the URL may need updating in config.py

# Full ingest (Checkpoint 2)
python cli.py ingest linear

# Verify storage
python cli.py list-sources
# Expected: shows linear, 2 source types, chunk count 20-200, today's date

# Ask a question you can verify (Checkpoint 3)
python cli.py query "What has Linear shipped in the last 90 days?" --competitor linear

# Verify: every bullet has (event: X | ingested: Y) and a source URL
# Verify: SUMMARY, KEY FINDINGS, SOURCES sections present

# Test no-data guard
python cli.py query "What has Figma shipped?" --competitor figma
# Expected: "No ingested data found..." — no hallucination
```

- [ ] **Step 4: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add integration checkpoint tests for full pipeline"
```

- [ ] **Step 5: Final commit — mark v1 complete**

```bash
git tag v1.0.0
git commit --allow-empty -m "chore: v1.0.0 — competitive intel CLI complete"
```

---

## Spec Coverage Check

| Spec Section | Covered by Task(s) |
|---|---|
| 3 CLI commands (ingest, query, list-sources) | Task 8 |
| Dry-run flag | Task 8 |
| Chunking strategy (changelog + G2 + fallback) | Task 3 |
| Embeddings via OpenAI | Task 4 |
| ChromaDB vector store with upsert/dedup | Task 2 |
| Staleness detection (30-day threshold) | Task 6 |
| Low-confidence detection (<3 chunks) | Task 6 |
| No-data guard (do not call Claude) | Task 7 |
| Claude system prompt with citation rules | Task 7 |
| Dual timestamps in output (event + ingested) | Task 7 |
| Error handling: scrape failure | Task 5 |
| Error handling: unknown competitor | Task 8 |
| Error handling: no chunks → no Claude call | Task 7 |
| Config-driven competitor registry | Task 1 |
| Deterministic chunk IDs (safe upsert) | Task 3 |
| Unit tests per module | Tasks 2–7 |
| Integration checkpoint tests | Task 9 |
