import asyncio
import sys
import time

from crawl4ai import AsyncWebCrawler, CrawlerRunConfig


def scrape_url(url: str, delay: float = 2.0, css_selector: str | None = None) -> str | None:
    async def _fetch():
        config = CrawlerRunConfig(css_selector=css_selector) if css_selector else None
        async with AsyncWebCrawler() as crawler:
            result = await crawler.arun(url=url, config=config)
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
