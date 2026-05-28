import os
from dotenv import load_dotenv
import anthropic

load_dotenv()
_client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", "placeholder"))

_MODEL = "claude-haiku-4-5-20251001"
_MAX_TOKENS = 1024

NO_DATA_MESSAGE = (
    "No ingested data found for this query. "
    "Run `ingest <competitor>` to add data, or widen your date range with `--days`."
)

_SYSTEM_PROMPT = """You are a competitive intelligence analyst. Answer questions about competitors using ONLY the source excerpts provided. Do not use your training data.

If the answer is not in the excerpts, respond exactly with:
"I don't have enough ingested data to answer this — try running ingest or widening your date range with --days."

Format your response exactly as follows:

SUMMARY
[2-sentence executive summary of the key findings]

KEY FINDINGS
• [Finding] (event: [event_date] | ingested: [date_scraped])
  → [source URL]

SOURCES
• [URL] (ingested: [date_scraped])

Rules:
- Every finding must include event date (or "date unknown") and ingestion date. Never omit these.
- List only URLs that were actually used in your findings under SOURCES.
- Be specific and factual. Avoid vague generalizations."""


def build_prompt(question: str, chunks: list[dict]) -> tuple[str, str]:
    source_lines = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        source_lines.append(
            f'[{i}] {meta["url"]} | ingested: {meta["date_scraped"]} | event: {meta["event_date"]}\n'
            f'    "{chunk["text"]}"'
        )
    user_message = "SOURCES\n" + "\n\n".join(source_lines) + f"\n\nQUESTION\n{question}"
    return _SYSTEM_PROMPT, user_message


def answer(question: str, chunks: list[dict]) -> str:
    if not chunks:
        return NO_DATA_MESSAGE
    system, user = build_prompt(question, chunks)
    response = _client.messages.create(
        model=_MODEL,
        max_tokens=_MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text
