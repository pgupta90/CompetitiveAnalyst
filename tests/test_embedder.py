import pytest
from unittest.mock import MagicMock, patch
from openai import OpenAIError
from ingestion.embedder import embed_texts, embed_query

FAKE_VECTOR = [0.1] * 1536


def _mock_response(n: int):
    response = MagicMock()
    response.data = [MagicMock(embedding=FAKE_VECTOR) for _ in range(n)]
    return response


def test_embed_texts_returns_correct_count(mocker):
    mock_client = mocker.patch("ingestion.embedder._client")
    mock_client.embeddings.create.return_value = _mock_response(3)
    result = embed_texts(["a", "b", "c"])
    assert len(result) == 3
    assert len(result[0]) == 1536


def test_embed_texts_batches_large_input(mocker):
    mock_client = mocker.patch("ingestion.embedder._client")
    mock_client.embeddings.create.side_effect = [_mock_response(100), _mock_response(50)]
    texts = ["text"] * 150
    result = embed_texts(texts)
    assert mock_client.embeddings.create.call_count == 2
    assert len(result) == 150


def test_embed_query_returns_single_vector(mocker):
    mock_client = mocker.patch("ingestion.embedder._client")
    mock_client.embeddings.create.return_value = _mock_response(1)
    result = embed_query("What has Linear shipped?")
    assert len(result) == 1536


def test_embed_texts_invalid_api_key(mocker):
    mock_client = mocker.patch("ingestion.embedder._client")
    mock_client.embeddings.create.side_effect = OpenAIError("Invalid API key")
    with pytest.raises(RuntimeError, match="Embedding failed"):
        embed_texts(["hello"])
