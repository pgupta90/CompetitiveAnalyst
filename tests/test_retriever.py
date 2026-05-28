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
