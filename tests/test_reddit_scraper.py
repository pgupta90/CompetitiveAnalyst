from ingestion.reddit_scraper import fetch_subreddit_text, _extract_post_urls

REDDIT_URL = "https://www.reddit.com/r/Notion"

LISTING_WITH_LINKS = """
## Search results

[Notion AI is great](https://old.reddit.com/r/Notion/comments/abc123/notion_ai_is_great/)

[Struggling with large databases](https://old.reddit.com/r/Notion/comments/def456/struggling_with_large_databases/)
"""

POST_TEXT = "Notion AI summarization is really useful for meeting notes and long documents in my workflow."


def test_extract_post_urls_finds_reddit_links():
    urls = _extract_post_urls(LISTING_WITH_LINKS)
    assert len(urls) == 2
    assert all("old.reddit.com" in u for u in urls)
    assert all("/comments/" in u for u in urls)


def test_extract_post_urls_deduplicates():
    text = LISTING_WITH_LINKS + LISTING_WITH_LINKS
    urls = _extract_post_urls(text)
    assert len(urls) == 2


def test_fetch_subreddit_text_scrapes_each_post(mocker):
    mock_scrape = mocker.patch("ingestion.reddit_scraper.scrape_url")
    mock_scrape.side_effect = [LISTING_WITH_LINKS, POST_TEXT, POST_TEXT]
    result = fetch_subreddit_text(REDDIT_URL)
    assert mock_scrape.call_count == 3  # 1 listing + 2 posts
    assert "---" in result  # posts joined with separator


def test_fetch_subreddit_text_uses_search_endpoint(mocker):
    mock_scrape = mocker.patch("ingestion.reddit_scraper.scrape_url", side_effect=[LISTING_WITH_LINKS, POST_TEXT, POST_TEXT])
    fetch_subreddit_text(REDDIT_URL)
    first_call_url = mock_scrape.call_args_list[0][0][0]
    assert "old.reddit.com" in first_call_url
    assert "/search" in first_call_url
    assert "restrict_sr=on" in first_call_url


def test_fetch_subreddit_text_respects_max_posts(mocker):
    mock_scrape = mocker.patch("ingestion.reddit_scraper.scrape_url")
    mock_scrape.side_effect = [LISTING_WITH_LINKS, POST_TEXT]
    fetch_subreddit_text(REDDIT_URL, max_posts=1)
    assert mock_scrape.call_count == 2  # 1 listing + 1 post (not 2)


def test_fetch_subreddit_text_returns_none_on_listing_failure(mocker):
    mocker.patch("ingestion.reddit_scraper.scrape_url", return_value=None)
    result = fetch_subreddit_text(REDDIT_URL)
    assert result is None


def test_fetch_subreddit_text_falls_back_to_listing_if_no_urls(mocker):
    mocker.patch("ingestion.reddit_scraper.scrape_url", return_value="No links here at all.")
    result = fetch_subreddit_text(REDDIT_URL)
    assert result == "No links here at all."
