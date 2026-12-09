"""Run the Telegram bot: python scripts/bot.py  (TELEGRAM_MODE=polling locally, webhook when deployed)

Needs TELEGRAM_BOT_TOKEN, DATABASE_URL and an LLM (LLM_PROVIDER + key) in .env.
Matches are computed and sent by the worker (scripts/worker.py), not by this process.
"""

from __future__ import annotations

import argparse
import functools
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.bot.core import BotCore  # noqa: E402
from app.bot.telegram_app import build_application, run  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import get_connection  # noqa: E402
from app.llm import get_llm  # noqa: E402
from app.llm.usage import DbUsageRecorder  # noqa: E402
from app.migrate import migrate  # noqa: E402

PROVIDER_NAMES = {"groq": "Groq", "gemini": "Google Gemini", "fake": "a test stub"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its request lines contain the bot token

    settings = get_settings()
    if settings.telegram_bot_token is None or not settings.telegram_bot_token.get_secret_value():
        print("TELEGRAM_BOT_TOKEN is not set in .env (get one from @BotFather)")
        return 2
    migrate(settings.database_url)
    core = BotCore(
        connect=functools.partial(get_connection, settings.database_url, autocommit=True),
        llm=get_llm(settings, "agent", recorder=DbUsageRecorder(settings.database_url)),
        resume_llm=get_llm(settings, "resume", recorder=DbUsageRecorder(settings.database_url)),
        daily_limit=settings.on_demand_daily_limit,
        provider_name=PROVIDER_NAMES.get(settings.llm_provider, settings.llm_provider),
    )
    app = build_application(settings.telegram_bot_token.get_secret_value(), core)
    secret = settings.telegram_webhook_secret.get_secret_value() if settings.telegram_webhook_secret else None
    logging.getLogger(__name__).info("bot starting (%s mode, LLM %s)", settings.telegram_mode, settings.llm_provider)
    run(app, settings.telegram_mode, webhook_url=settings.telegram_webhook_url, webhook_secret=secret,
        port=settings.telegram_webhook_port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
