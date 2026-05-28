import chromadb


def _date_to_int(date_str: str) -> int:
    """Convert YYYY-MM-DD string to integer YYYYMMDD for numeric comparison."""
    return int(date_str.replace("-", ""))


class VectorStore:
    def __init__(self, persist_dir: str = "data/chroma"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name="competitor_intel",
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        self._collection.upsert(
            ids=[c["id"] for c in chunks],
            embeddings=embeddings,
            documents=[c["text"] for c in chunks],
            metadatas=[
                {
                    "competitor": c["competitor"],
                    "source_type": c["source_type"],
                    "url": c["url"],
                    "date_scraped": c["date_scraped"],
                    "date_scraped_int": _date_to_int(c["date_scraped"]),
                    "event_date": c["event_date"],
                    "chunk_index": c["chunk_index"],
                }
                for c in chunks
            ],
        )

    def query(
        self,
        embedding: list[float],
        competitor: str | None,
        cutoff_date: str | None,
        n_results: int = 8,
    ) -> list[dict]:
        where: dict = {}
        conditions = []
        if competitor:
            conditions.append({"competitor": {"$eq": competitor}})
        if cutoff_date:
            conditions.append({"date_scraped_int": {"$gte": _date_to_int(cutoff_date)}})

        if len(conditions) == 2:
            where = {"$and": conditions}
        elif len(conditions) == 1:
            where = conditions[0]

        if self._collection.count() == 0:
            return []

        kwargs = {"query_embeddings": [embedding], "n_results": n_results}
        if where:
            kwargs["where"] = where

        try:
            results = self._collection.query(**kwargs)
        except Exception:
            return []
        if not results["documents"] or not results["documents"][0]:
            return []

        return [
            {"text": doc, "metadata": meta}
            for doc, meta in zip(results["documents"][0], results["metadatas"][0])
        ]

    def get_most_recent_date(self, competitor: str) -> str | None:
        results = self._collection.get(
            where={"competitor": {"$eq": competitor}},
            include=["metadatas"],
        )
        if not results["metadatas"]:
            return None
        dates = [m["date_scraped"] for m in results["metadatas"]]
        return max(dates)

    def get_sources(self, competitor: str | None = None) -> list[dict]:
        where = {"competitor": {"$eq": competitor}} if competitor else {}
        kwargs = {"include": ["metadatas"]}
        if where:
            kwargs["where"] = where
        results = self._collection.get(**kwargs)

        seen: dict[str, dict] = {}
        for meta in results["metadatas"]:
            key = f"{meta['competitor']}-{meta['source_type']}-{meta['url']}"
            if key not in seen:
                seen[key] = {
                    "competitor": meta["competitor"],
                    "source_type": meta["source_type"],
                    "url": meta["url"],
                    "chunk_count": 0,
                    "last_ingested": meta["date_scraped"],
                }
            seen[key]["chunk_count"] += 1
            if meta["date_scraped"] > seen[key]["last_ingested"]:
                seen[key]["last_ingested"] = meta["date_scraped"]
        return list(seen.values())

    def delete_by_competitor(self, competitor: str) -> None:
        self._collection.delete(where={"competitor": {"$eq": competitor}})
