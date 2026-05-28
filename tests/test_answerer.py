import pytest
from unittest.mock import MagicMock
from generation.answerer import answer, build_prompt, NO_DATA_MESSAGE

SAMPLE_CHUNKS = [
    {
        "text": "Launched Triage mode for inbox-zero workflows.",
        "metadata": {
            "url": "https://linear.app/changelog",
            "date_scraped": "2026-05-28",
            "event_date": "2026-03-15",
        },
    },
    {
        "text": "Added burndown charts to project views.",
        "metadata": {
            "url": "https://linear.app/changelog",
            "date_scraped": "2026-05-28",
            "event_date": "2026-04-01",
        },
    },
    {
        "text": "GitHub PR status syncs bidirectionally.",
        "metadata": {
            "url": "https://linear.app/changelog",
            "date_scraped": "2026-05-28",
            "event_date": "2026-03-20",
        },
    },
]


def test_answer_returns_no_data_message_when_no_chunks(mocker):
    mock_client = mocker.patch("generation.answerer._client")
    result = answer("What shipped?", [])
    assert result == NO_DATA_MESSAGE
    mock_client.messages.create.assert_not_called()


def test_answer_calls_claude_with_chunks(mocker):
    mock_client = mocker.patch("generation.answerer._client")
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text="SUMMARY\nLinear shipped X.\n\nKEY FINDINGS\n• Feature A (event: 2026-03-15 | ingested: 2026-05-28)\n  → https://linear.app/changelog\n\nSOURCES\n• https://linear.app/changelog (ingested: 2026-05-28)")]
    mock_client.messages.create.return_value = mock_response
    result = answer("What shipped?", SAMPLE_CHUNKS)
    assert mock_client.messages.create.called
    assert result == mock_response.content[0].text


def test_build_prompt_includes_all_chunks():
    system, user = build_prompt("What shipped?", SAMPLE_CHUNKS)
    for chunk in SAMPLE_CHUNKS:
        assert chunk["text"] in user


def test_build_prompt_includes_dates_in_user_message():
    system, user = build_prompt("What shipped?", SAMPLE_CHUNKS)
    assert "2026-05-28" in user
    assert "2026-03-15" in user


def test_build_prompt_system_contains_format_instructions():
    system, user = build_prompt("What shipped?", SAMPLE_CHUNKS)
    assert "SUMMARY" in system
    assert "KEY FINDINGS" in system
    assert "SOURCES" in system
    assert "training data" in system.lower() or "only" in system.lower()


def test_build_prompt_includes_question():
    system, user = build_prompt("What has Linear shipped recently?", SAMPLE_CHUNKS)
    assert "What has Linear shipped recently?" in user
