"""Process match requests and send matches on Telegram: python scripts/worker.py [--once]

Runs until Ctrl+C, one request at a time. Needs TELEGRAM_BOT_TOKEN, DATABASE_URL, an LLM
(LLM_PROVIDER + key) and the embedding model (EMBED_BACKEND=local).
"""

from __future__ import annotations

import argparse
import functools
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.bot.notifier import TelegramNotifier  # noqa: E402
from app.bot.worker import Worker  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.llm import get_llm  # noqa: E402
from app.llm.usage import DbUsageRecorder  # noqa: E402
from scripts.nightly import next_delivery  # noqa: E402
from app.migrate import migrate  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--once", action="store_true", help="process at most one request, then exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="also log every LLM call")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # request lines contain the bot token
    if not args.verbose:
        logging.getLogger("app.llm").setLevel(logging.WARNING)

    settings = get_settings()
    if settings.telegram_bot_token is None or not settings.telegram_bot_token.get_secret_value():
        print("TELEGRAM_BOT_TOKEN is not set in .env (get one from @BotFather)")
        return 2
    if settings.llm_provider == "fake":
        print("LLM_PROVIDER=fake: set LLM_PROVIDER=gemini or groq and its API key in .env")
        return 2
    migrate(settings.database_url)
    worker = Worker(
        connect=functools.partial(get_connection, settings.database_url, autocommit=True),
        embedder=get_embedder(settings),
        llm=get_llm(settings, "rerank", recorder=DbUsageRecorder(settings.database_url)),
        rerank_n=settings.rerank_n_on_demand,
        rerank_n_nightly=settings.rerank_n_nightly,
        batch_size=settings.rerank_batch_size,
        notifier=TelegramNotifier(settings.telegram_bot_token.get_secret_value()),
        next_morning=lambda: next_delivery(datetime.now(timezone.utc), settings.delivery_time,
                                           settings.delivery_timezone),
    )
    log = logging.getLogger("worker")
    worker.warm_up()  # load the model before taking requests; logs how long it took
    if args.once:
        log.info("processed a request" if worker.run_once() else "queue empty")
        return 0
    log.info("worker running (polls every %.0fs); Ctrl+C to stop", settings.worker_poll_s)
    try:
        worker.run_forever(poll_s=settings.worker_poll_s)
    except KeyboardInterrupt:
        log.info("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
