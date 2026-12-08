"""Ad-hoc semantic search over embedded jobs, for sanity checks.

python scripts/search.py "machine learning engineer bengaluru" [-k 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.embeddings.job_text import embedding_tag  # noqa: E402

SQL = """
SELECT title, company, location, country, is_remote, 1 - (embedding <=> %(q)s) AS cosine
FROM jobs
WHERE is_active AND duplicate_of IS NULL AND embedding_model = %(tag)s
ORDER BY embedding <=> %(q)s
LIMIT %(k)s
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("queries", nargs="+")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--show-sql", action="store_true")
    args = parser.parse_args(argv)

    embedder = get_embedder()
    if args.show_sql:
        print(SQL)
    with get_connection() as conn:
        for query in args.queries:
            q = embedder.embed_query(query)
            rows = conn.execute(SQL, {"q": q, "tag": embedding_tag(embedder.model_name), "k": args.k}).fetchall()
            print(f'\n"{query}"')
            for i, (title, company, location, country, remote, cos) in enumerate(rows, 1):
                where = f"{location or '-'}{' [remote]' if remote else ''}"
                print(f"  {i}. {cos:.3f}  {title} | {company} | {where} ({country or '??'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
