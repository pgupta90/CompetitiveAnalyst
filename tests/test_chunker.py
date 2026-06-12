import pytest
from ingestion.chunker import chunk_changelog, chunk_reviews, chunk_by_tokens, chunk_reddit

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


REDDIT_URL = "https://www.reddit.com/r/Notion"
REDDIT_TEXT = (
    "Notion AI summarization has been incredible for my workflow this month and I genuinely think everyone on my team should start using it right away.\n\n"
    "The new Notion calendar view is really great for project planning and keeping the whole team in sync with upcoming deadlines and milestones.\n\n"
    "ok"
)


def test_chunk_reddit_basic():
    chunks = chunk_reddit(REDDIT_TEXT, "notion", REDDIT_URL, DATE_SCRAPED)
    assert len(chunks) >= 1
    assert chunks[0]["source_type"] == "reddit"
    assert chunks[0]["competitor"] == "notion"


def test_chunk_reddit_skips_short_fragments():
    chunks = chunk_reddit(REDDIT_TEXT, "notion", REDDIT_URL, DATE_SCRAPED)
    assert all(len(c["text"].split()) >= 10 for c in chunks)


def test_chunk_reddit_empty_text():
    assert chunk_reddit("", "notion", REDDIT_URL, DATE_SCRAPED) == []
