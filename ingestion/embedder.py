import os
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

load_dotenv()
_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "placeholder"))

_MODEL = "text-embedding-3-small"
_BATCH_SIZE = 100
_MAX_CHARS = 30000  # ~7500 tokens, safely under OpenAI's 8192-token limit


def embed_texts(texts: list[str]) -> list[list[float]]:
    try:
        results = []
        for i in range(0, len(texts), _BATCH_SIZE):
            batch = [t[:_MAX_CHARS] for t in texts[i : i + _BATCH_SIZE]]
            response = _client.embeddings.create(input=batch, model=_MODEL)
            results.extend([item.embedding for item in response.data])
        return results
    except OpenAIError as e:
        raise RuntimeError(f"Embedding failed: {e}") from e


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
