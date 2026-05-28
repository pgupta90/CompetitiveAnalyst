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
