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
