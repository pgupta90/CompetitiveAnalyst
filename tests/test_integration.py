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
