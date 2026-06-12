import re
import sys
from ingestion.scraper import scrape_url

_POST_URL_RE = re.compile(
    r'https?://(?:old\.|www\.)?reddit\.com/r/\w+/comments/\w+(?:/[^\s\)\"\]]*)?'
)


def _extract_post_urls(listing_text: str) -> list[str]:
    urls = _POST_URL_RE.findall(listing_text)
    seen: set[str] = set()
    result = []
    for url in urls:
        url = url.replace("www.reddit.com", "old.reddit.com").rstrip("/")
        if url not in seen:
            seen.add(url)
            result.append(url)
    return result


def fetch_subreddit_text(reddit_url: str, max_posts: int = 10, delay: float = 2.0) -> str | None:
    old_url = reddit_url.replace("www.reddit.com", "old.reddit.com")
    if "/search" in old_url:
        search_url = old_url
    else:
        subreddit = old_url.rstrip("/").split("/r/")[-1]
        search_url = old_url.rstrip("/") + f"/search?q={subreddit}&sort=new&restrict_sr=on"
    listing_text = scrape_url(search_url, delay=delay)
    if not listing_text:
        print(f"⚠ Could not fetch {search_url}", file=sys.stderr)
        return None

    post_urls = _extract_post_urls(listing_text)[:max_posts]
    if not post_urls:
        return listing_text

    post_texts = []
    for url in post_urls:
        text = scrape_url(url, delay=1.0, css_selector=".usertext-body")
        if text:
            post_texts.append(text)

    return "\n\n---\n\n".join(post_texts) if post_texts else listing_text
