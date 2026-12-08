"""Embed active, non-repost jobs that lack an embedding from the current model.

python scripts/embed.py [--batch-size 64] [--limit N] [--backend local|fake]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.embeddings import FakeEmbedder, LocalEmbedder, get_embedder  # noqa: E402
from app.embeddings.base import Embedder  # noqa: E402
from app.embeddings.indexer import DEFAULT_BATCH_SIZE, EmbedStats, count_pending, embed_pending  # noqa: E402
from app.embeddings.job_text import embedding_tag  # noqa: E402
from app.migrate import migrate  # noqa: E402


def run_embed(dsn: str, embedder: Embedder, *, batch_size: int = DEFAULT_BATCH_SIZE,
              limit: int | None = None) -> EmbedStats:
    from tqdm import tqdm

    with get_connection(dsn, autocommit=True) as conn:
        pending = count_pending(conn, embedder)
        total = pending if limit is None else min(pending, limit)
        print(f"{pending} job(s) need embeddings with {embedding_tag(embedder.model_name)}")
        if total == 0:
            return EmbedStats()
        with tqdm(total=total, unit="job", dynamic_ncols=True) as bar:
            stats = embed_pending(conn, embedder, batch_size=batch_size, limit=limit, on_batch=bar.update)
    print(f"embedded {stats.embedded} job(s) in {stats.seconds:.1f}s "
          f"({stats.per_second:.1f} jobs/sec, {stats.batches} batches of <= {batch_size})")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--limit", type=int, help="embed at most N jobs")
    parser.add_argument("--backend", choices=["local", "fake"], help="override EMBED_BACKEND")
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.backend == "fake":
        embedder: Embedder = FakeEmbedder()
    elif args.backend == "local":
        embedder = LocalEmbedder(settings.embedding_model)
    else:
        embedder = get_embedder(settings)

    migrate(settings.database_url)
    run_embed(settings.database_url, embedder, batch_size=args.batch_size, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
