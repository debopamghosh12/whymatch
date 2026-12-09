"""What the bot says, as plain data (no Telegram types), plus the HTML formatting.

The core (app/bot/core.py) returns `Response`s made of `Outgoing` messages; the
Telegram adapter and the worker's `Notifier` turn them into Bot API calls. Text is
Telegram HTML: everything user- or job-supplied goes through `esc`.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any

from app.profile import Profile

MAX_QUOTE_CHARS = 300
REASONS_SHOWN = 2
LOW_CONFIDENCE_NOTE = "⚠️ <b>Low confidence</b>: shown because there were fewer than 3 strong matches"


@dataclass(frozen=True)
class Button:
    text: str
    data: str | None = None  # callback data (<= 64 bytes)
    url: str | None = None


@dataclass(frozen=True)
class Outgoing:
    chat_id: int
    text: str  # Telegram HTML
    buttons: list[list[Button]] = field(default_factory=list)

    def button_labels(self) -> list[str]:
        return [b.text for row in self.buttons for b in row]


@dataclass
class Response:
    messages: list[Outgoing] = field(default_factory=list)
    toast: str | None = None  # callback answer shown briefly (button presses)
    replace_buttons: list[list[Button]] | None = None  # new keyboard for the pressed message

    def say(self, chat_id: int, text: str, buttons: list[list[Button]] | None = None) -> Response:
        self.messages.append(Outgoing(chat_id, text, buttons or []))
        return self


def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def feedback_buttons(delivered_id: int, chosen: str | None = None) -> list[list[Button]]:
    up = "👍 ✓" if chosen == "up" else "👍"
    down = "👎 ✓" if chosen == "down" else "👎"
    return [[Button(up, data=f"fb:{delivered_id}:up"), Button(down, data=f"fb:{delivered_id}:down")]]


def format_match(details: dict[str, Any]) -> str:
    """One delivered match. `details` is what the worker stores in delivered_matches.details."""
    lines = [f"<b>{esc(details['title'])}</b>", f"{esc(details['company'])} · {esc(details.get('location') or 'location not stated')}"]
    lines.append(f"Fit: <b>{details['fit_score']:g}/10</b>")
    if details.get("low_confidence"):
        lines.append(LOW_CONFIDENCE_NOTE)
    for reason in details.get("reasons", [])[:REASONS_SHOWN]:
        quote = reason["quote"]
        if len(quote) > MAX_QUOTE_CHARS:
            quote = quote[:MAX_QUOTE_CHARS - 1].rstrip() + "…"
        lines.append(f"\n✅ {esc(reason['claim'])}\n<i>“{esc(quote)}”</i>")
    concerns = details.get("concerns") or []
    if concerns:
        lines.append(f"\n⚠️ {esc(concerns[0])}")
    if details.get("url"):
        lines.append(f'\n<a href="{esc(details["url"])}">View the job</a>')
    return "\n".join(lines)


def format_explanation(details: dict[str, Any]) -> str:
    """All stored reasons and concerns for one delivered job (agent's explain_match)."""
    lines = [f"Why I suggested <b>{esc(details['title'])}</b> at {esc(details['company'])} "
             f"(fit {details['fit_score']:g}/10):"]
    for reason in details.get("reasons", []):
        via = f" [{esc(reason['profile_match'])}]" if reason.get("profile_match") else ""
        lines.append(f"\n✅ {esc(reason['claim'])}{via}\n<i>“{esc(reason['quote'])}”</i>")
    for concern in details.get("concerns", []):
        lines.append(f"⚠️ {esc(concern)}")
    if details.get("low_confidence"):
        lines.append("\nIt was a low-confidence pick: shown because there were fewer than 3 strong matches.")
    return "\n".join(lines)


def format_profile(profile: Profile) -> str:
    if profile.remote_only:
        where = (", ".join(profile.countries) + ": " if profile.countries else "") + "remote only"
    else:
        where = (", ".join(profile.countries) or "anywhere") + (" + remote" if profile.remote_ok else "")
    rows = [
        ("Roles", ", ".join(profile.target_roles)),
        ("Skills", ", ".join(profile.skills) or "-"),
        ("Experience", f"{profile.years_exp:g} years"),
        ("Level", ", ".join(profile.seniority) or "any"),
        ("Where", where),
        ("Dealbreakers", "; ".join(profile.dealbreakers) or "none"),
    ]
    if profile.min_pay:
        rows.append(("Minimum pay", profile.min_pay.describe()))
    return "\n".join(f"<b>{name}:</b> {esc(value)}" for name, value in rows)


HELP = """<b>WhyMatch</b> finds jobs that fit you and quotes the lines in each job description that show why.

/matches — find new matches now (up to 3 a day)
/profile — see your profile
/edit — change one part of it
/pause — stop the nightly matches
/resume — start them again
/delete — delete everything I store about you
/help — this message

You can also just write to me, e.g. "I don't want onsite jobs", "why did you suggest the AiPrise one?" or "show me new matches"."""
