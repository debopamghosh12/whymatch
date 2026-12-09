"""LLM token budget: python scripts/llm_usage.py [--hours 24]

Tokens per model, per step (rerank / agent / resume) and per user over the last 24 hours
(from llm_calls, written by the bot, the worker and match_demo), and the daily quota left
per model (estimate: limits from app/llm/quotas.py minus the last 24h; usage from other
tools on the same API key isn't seen).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.llm.quotas import daily_limit  # noqa: E402


def _fmt(n) -> str:
    return "-" if n is None else f"{n:,}"


def _table(title: str, header: list[str], rows: list[list]) -> None:
    print(f"\n{title}")
    if not rows:
        print("  (no calls)")
        return
    cells = [header] + [[_fmt(c) if isinstance(c, int) or c is None else str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    for j, r in enumerate(cells):
        print("  " + "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))))
        if j == 0:
            print("  " + "  ".join("-" * w for w in widths))


def report(conn, hours: int = 24) -> None:
    window = (hours,)
    since = conn.execute("SELECT min(created_at) FROM llm_calls").fetchone()[0]
    print(f"LLM usage, last {hours}h")
    if since:
        print(f"Note: calls are logged since {since:%Y-%m-%d %H:%M %Z}; usage before that (and from other tools "
              "on the same API key) isn't counted, so 'left' may be lower in reality.")
    else:
        print("Note: no calls logged yet; usage before logging started isn't counted.")

    per_model = conn.execute(
        """SELECT provider, model, count(*), count(*) FILTER (WHERE ok),
                  count(*) FILTER (WHERE error_kind = 'quota'),
                  COALESCE(sum(prompt_tokens), 0), COALESCE(sum(completion_tokens), 0),
                  max(created_at) FILTER (WHERE error_kind = 'quota')
           FROM llm_calls WHERE created_at > now() - make_interval(hours => %s)
           GROUP BY provider, model ORDER BY 6 + 7 DESC""", window).fetchall()
    rows = []
    for provider, model, calls, ok, quota, p, c, last_quota in per_model:
        lim = daily_limit(model)
        total = p + c
        left = None if lim.tokens is None else max(lim.tokens - total, 0)
        pct = "-" if lim.tokens is None else f"{left / lim.tokens:.0%}"
        req_left = None if lim.requests is None else max(lim.requests - calls, 0)
        rows.append([f"{provider}:{model}", calls, ok, quota, p, c, total, lim.tokens, left, pct, req_left,
                     f"{last_quota:%H:%M}" if last_quota else "-"])
    _table("Per model", ["model", "calls", "ok", "quota 429", "prompt", "completion", "total",
                         "daily limit", "left (est.)", "left %", "requests left", "last quota hit"], rows)

    per_step = conn.execute(
        """SELECT COALESCE(step, '?'), model, count(*), COALESCE(sum(prompt_tokens), 0),
                  COALESCE(sum(completion_tokens), 0)
           FROM llm_calls WHERE created_at > now() - make_interval(hours => %s)
           GROUP BY 1, 2 ORDER BY 1, 4 + 5 DESC""", window).fetchall()
    _table("Per step", ["step", "model", "calls", "prompt", "completion", "total"],
           [[s, m, n, p, c, p + c] for s, m, n, p, c in per_step])

    per_user = conn.execute(
        """SELECT COALESCE(user_id::text, 'no user (scripts, demo)'), count(*),
                  count(*) FILTER (WHERE step = 'rerank'), count(*) FILTER (WHERE step IN ('agent', 'resume')),
                  COALESCE(sum(prompt_tokens), 0), COALESCE(sum(completion_tokens), 0)
           FROM llm_calls WHERE created_at > now() - make_interval(hours => %s)
           GROUP BY 1 ORDER BY 5 + 6 DESC LIMIT 25""", window).fetchall()
    _table("Per user (top 25)", ["user id", "calls", "rerank", "agent+resume", "prompt", "completion", "total"],
           [[u, n, r, a, p, c, p + c] for u, n, r, a, p, c in per_user])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hours", type=int, default=24)
    args = parser.parse_args(argv)
    with get_connection(get_settings().database_url) as conn:
        report(conn, args.hours)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
