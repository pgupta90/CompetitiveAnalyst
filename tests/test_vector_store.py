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
