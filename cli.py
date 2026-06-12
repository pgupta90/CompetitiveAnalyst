import sys
from datetime import date
import click
from config import COMPETITORS
from ingestion.scraper import scrape_url, scrape_paginated
from ingestion.chunker import chunk_changelog, chunk_reviews, chunk_reddit
from ingestion.embedder import embed_texts
from ingestion.reddit_scraper import fetch_subreddit_text
from storage.vector_store import VectorStore
from retrieval.retriever import retrieve
from generation.answerer import answer, NO_DATA_MESSAGE

_store = VectorStore()


@click.group()
def cli():
    pass


@cli.command()
@click.argument("competitor")
@click.option("--dry-run", is_flag=True, help="Print scraped text without storing.")
@click.option("--pages", default=5, show_default=True, help="Number of G2 review pages to ingest.")
@click.option("--reddit-posts", default=10, show_default=True, help="Number of Reddit posts to scrape per subreddit.")
def ingest(competitor: str, dry_run: bool, pages: int, reddit_posts: int):
    """Scrape and index competitor changelog and G2 reviews."""
    if competitor not in COMPETITORS:
        click.echo(f"Unknown competitor '{competitor}'. Add it to config.py.", err=True)
        click.echo(f"Known competitors: {', '.join(COMPETITORS)}")
        sys.exit(1)

    cfg = COMPETITORS[competitor]
    today = date.today().isoformat()
    all_chunks = []

    click.echo(f"→ Fetching changelog: {cfg['changelog_url']}")
    changelog_text = scrape_url(cfg["changelog_url"])
    if changelog_text:
        if dry_run:
            click.echo("--- CHANGELOG (dry run) ---")
            click.echo(changelog_text[:2000])
        else:
            chunks = chunk_changelog(changelog_text, competitor, cfg["changelog_url"], today)
            all_chunks.extend(chunks)
            click.echo(f"  ✓ {len(chunks)} changelog chunks ready")
    else:
        click.echo("  ⚠ Could not fetch changelog — skipping.", err=True)

    click.echo(f"→ Fetching G2 reviews ({pages} pages): {cfg['g2_url']}")
    review_pages = scrape_paginated(cfg["g2_url"], pages=pages)
    review_chunks = []
    for page_text in review_pages:
        if dry_run:
            click.echo("--- G2 REVIEWS (dry run) ---")
            click.echo(page_text[:2000])
        else:
            review_chunks.extend(chunk_reviews(page_text, competitor, cfg["g2_url"], today))
    if not dry_run:
        all_chunks.extend(review_chunks)
        if review_chunks:
            click.echo(f"  ✓ {len(review_chunks)} review chunks ready")
        elif review_pages:
            click.echo("  ⚠ Reviews scraped but produced no chunks.", err=True)

    for reddit_url in cfg.get("reddit_urls", []):
        label = reddit_url.split("/r/")[-1]
        click.echo(f"→ Fetching Reddit {label}: {reddit_url}")
        reddit_text = fetch_subreddit_text(reddit_url, max_posts=reddit_posts)
        if reddit_text:
            if dry_run:
                click.echo(f"--- REDDIT {label} (dry run) ---")
                click.echo(reddit_text[:2000])
            else:
                reddit_chunks = chunk_reddit(reddit_text, competitor, reddit_url, today)
                all_chunks.extend(reddit_chunks)
                if reddit_chunks:
                    click.echo(f"  ✓ {len(reddit_chunks)} Reddit chunks ready")
                else:
                    click.echo("  ⚠ Reddit scraped but produced no chunks.", err=True)

    if dry_run or not all_chunks:
        if not dry_run:
            click.echo("⚠ No data ingested.")
        return

    click.echo(f"→ Embedding {len(all_chunks)} chunks...")
    texts = [c["text"] for c in all_chunks]
    embeddings = embed_texts(texts)

    click.echo("→ Storing in ChromaDB...")
    _store.upsert(all_chunks, embeddings)
    click.echo(f"✓ Ingested {len(all_chunks)} chunks for '{competitor}'.")


@cli.command()
@click.argument("question")
@click.option("--competitor", default=None, help="Filter to a specific competitor.")
@click.option("--days", default=90, show_default=True, help="Only use data ingested within this many days.")
def query(question: str, competitor: str | None, days: int):
    """Answer a natural language question using ingested data."""
    chunks, is_stale, is_low_confidence = retrieve(question, _store, competitor=competitor, days=days)

    if not chunks:
        click.echo(NO_DATA_MESSAGE)
        return

    if is_stale:
        most_recent = _store.get_most_recent_date(competitor or "")
        click.echo(f"⚠ Warning: data for '{competitor or 'all competitors'}' was last ingested {most_recent}.")
        click.echo("  Answers may be outdated. Run `ingest <competitor>` to refresh.\n")

    if is_low_confidence:
        click.echo(f"⚠ Only {len(chunks)} relevant excerpt(s) found. Answer confidence: LOW.\n")

    result = answer(question, chunks)
    click.echo(result)

    # Data snapshot footer
    sources = _store.get_sources(competitor=competitor)
    total_indexed = sum(s["chunk_count"] for s in sources)
    by_type: dict[str, int] = {}
    dates: list[str] = []
    for c in chunks:
        src = c["metadata"]["source_type"]
        by_type[src] = by_type.get(src, 0) + 1
        dates.append(c["metadata"]["date_scraped"])
    type_summary = " · ".join(f"{src} ({n})" for src, n in sorted(by_type.items()))
    ingested_range = f"{min(dates)}" if min(dates) == max(dates) else f"{min(dates)} – {max(dates)}"
    click.echo(f"\n{'─' * 60}")
    click.echo(f"Data   {len(chunks)} of {total_indexed} indexed excerpts retrieved")
    click.echo(f"Types  {type_summary}")
    click.echo(f"Ingested  {ingested_range}")


@cli.command("list-sources")
@click.option("--competitor", default=None, help="Filter to a specific competitor.")
def list_sources(competitor: str | None):
    """Show what's indexed in the database."""
    sources = _store.get_sources(competitor=competitor)
    if not sources:
        msg = f"No data found for '{competitor}'." if competitor else "Database is empty."
        click.echo(msg)
        click.echo("Run: ingest <competitor>")
        return

    click.echo(f"{'COMPETITOR':<12} {'TYPE':<12} {'CHUNKS':<8} {'LAST INGESTED':<14} URL")
    click.echo("-" * 80)
    for s in sorted(sources, key=lambda x: (x["competitor"], x["source_type"])):
        click.echo(
            f"{s['competitor']:<12} {s['source_type']:<12} {s['chunk_count']:<8} "
            f"{s['last_ingested']:<14} {s['url']}"
        )


if __name__ == "__main__":
    cli()
