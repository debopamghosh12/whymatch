"""Sending messages outside a bot update (the worker): `Notifier` protocol.

TelegramNotifier calls the Bot API's sendMessage with httpx (sync, like the rest of the
worker). FakeNotifier records messages for tests. The token is part of the URL, so it is
never logged or put in error messages.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpx

from app.bot.messages import Button, Outgoing

logger = logging.getLogger(__name__)

API = "https://api.telegram.org"
MAX_RETRY_AFTER_S = 30.0


class NotifierError(Exception):
    """The message could not be sent (e.g. the user blocked the bot)."""


@runtime_checkable
class Notifier(Protocol):
    def send(self, message: Outgoing) -> None: ...


def inline_keyboard(buttons: list[list[Button]]) -> dict[str, Any] | None:
    if not buttons:
        return None
    rows = []
    for row in buttons:
        rows.append([{"text": b.text, "url": b.url} if b.url else {"text": b.text, "callback_data": b.data}
                     for b in row])
    return {"inline_keyboard": rows}


def send_message_payload(message: Outgoing) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "chat_id": message.chat_id,
        "text": message.text,
        "parse_mode": "HTML",
        "link_preview_options": {"is_disabled": True},
    }
    markup = inline_keyboard(message.buttons)
    if markup:
        payload["reply_markup"] = markup
    return payload


@dataclass
class TelegramNotifier:
    token: str = field(repr=False)
    http: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=20.0))
    sleep: Callable[[float], None] = time.sleep

    def send(self, message: Outgoing) -> None:
        url = f"{API}/bot{self.token}/sendMessage"
        payload = send_message_payload(message)
        for attempt in (1, 2):
            try:
                resp = self.http.post(url, json=payload)
            except httpx.HTTPError as exc:
                if attempt == 2:
                    raise NotifierError(f"Telegram unreachable: {type(exc).__name__}") from None
                self.sleep(2.0)
                continue
            if resp.status_code == 429 and attempt == 1:
                retry = _json(resp).get("parameters", {}).get("retry_after", 5)
                self.sleep(min(float(retry), MAX_RETRY_AFTER_S))
                continue
            if resp.is_error:
                raise NotifierError(f"Telegram {resp.status_code}: {_json(resp).get('description', '')[:200]}")
            return


def _json(resp: httpx.Response) -> dict[str, Any]:
    try:
        data = resp.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


@dataclass
class FakeNotifier:
    sent: list[Outgoing] = field(default_factory=list)
    fail_for: set[int] = field(default_factory=set)  # chat ids whose sends raise

    def send(self, message: Outgoing) -> None:
        if message.chat_id in self.fail_for:
            raise NotifierError("Telegram 403: Forbidden: bot was blocked by the user")
        self.sent.append(message)

    def to(self, chat_id: int) -> list[Outgoing]:
        return [m for m in self.sent if m.chat_id == chat_id]
