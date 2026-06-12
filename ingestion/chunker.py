import hashlib
import re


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
            for sub in sub_chunks:
                chunks.append(_make_chunk(sub, competitor, "changelog", url, date_scraped, event_date, len(chunks)))
        else:
            chunks.append(_make_chunk(entry_text, competitor, "changelog", url, date_scraped, event_date, len(chunks)))
    return chunks


def chunk_reviews(text: str, competitor: str, url: str, date_scraped: str) -> list[dict]:
    parts = re.split(r"\n\s*---\s*\n", text)
    if len(parts) == 1:
        parts = re.split(r"\n{2,}", text)

    chunks = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        event_date = _extract_date(part)
        chunks.append(_make_chunk(part, competitor, "g2_review", url, date_scraped, event_date, len(chunks)))
    return chunks


_REDDIT_UI_RE = re.compile(
    r"submitted \d+|permalink|\[share\]|\[save\]|\[hide\]|\[report\]|loading\.\.\.",
    re.I,
)


def _is_reddit_noise(text: str) -> bool:
    return len(_REDDIT_UI_RE.findall(text)) >= 3


def chunk_reddit(text: str, competitor: str, url: str, date_scraped: str) -> list[dict]:
    parts = re.split(r"\n\s*---\s*\n", text)
    if len(parts) == 1:
        parts = re.split(r"\n{2,}", text)
    chunks = []
    for part in parts:
        part = part.strip()
        if len(part.split()) < 20 or _is_reddit_noise(part):
            continue
        event_date = _extract_date(part)
        chunks.append(_make_chunk(part, competitor, "reddit", url, date_scraped, event_date, len(chunks)))
    return chunks


def chunk_by_tokens(text: str, max_tokens: int = 500, overlap: int = 50) -> list[str]:
    if overlap >= max_tokens:
        raise ValueError(f"overlap ({overlap}) must be less than max_tokens ({max_tokens})")
    words = text.split()
    if len(words) <= max_tokens:
        return [" ".join(words)]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunks.append(" ".join(words[start:end]))
        start += max_tokens - overlap
    return chunks
