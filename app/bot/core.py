"""The bot's behaviour, independent of Telegram: events in, `Response`s out.

The Telegram adapter (app/bot/telegram_app.py) turns updates into these events and
sends the responses; tests drive it with tests/fakes/fake_telegram.py. Each event is
handled on its own DB connection (autocommit); conversation state lives in users.state.

States (users.state["step"]):
  await_resume  waiting for a PDF
  q             quick question i (state["i"]) with a draft profile
  confirm       resume-derived draft shown, waiting for "Looks right" / "Edit"
  edit_pick     /edit field buttons shown (target: profile | draft)
  edit          waiting for the new value of state["field"]
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

import psycopg
from pydantic import ValidationError

from app.bot import queue, store
from app.bot.agent import AgentContext, add_turns, decide, parse_changes
from app.bot.messages import (
    HELP, Button, Response, esc, feedback_buttons, format_explanation, format_profile,
)
from app.bot.questions import BY_KEY, QUESTIONS, AnswerError, Question, answer, build_profile
from app.bot.resume import ResumeError, clean_resume, extract_profile, pdf_to_text
from app.llm.base import LLMClient, LLMError, LLMQuotaExhausted
from app.llm.usage import current_user
from app.profile import Profile

logger = logging.getLogger(__name__)
AT_CAPACITY = "I'm at capacity, try again in a few hours."


@dataclass(frozen=True)
class Command:
    chat_id: int
    name: str  # without the slash
    args: str = ""
    user_name: str | None = None


@dataclass(frozen=True)
class Text:
    chat_id: int
    text: str
    user_name: str | None = None


@dataclass(frozen=True)
class Document:
    chat_id: int
    file_name: str | None
    mime_type: str | None
    data: bytes


@dataclass(frozen=True)
class Callback:
    chat_id: int
    data: str
    user_name: str | None = None


Event = Command | Text | Document | Callback

METHOD_BUTTONS = [[Button("📄 Upload my resume (PDF)", "m:resume")],
                  [Button("✍️ Answer 5 quick questions", "m:q")]]
FIND_BUTTON = [[Button("🔎 Find my matches now", "find")]]


def intro_text(provider: str) -> str:
    return (
        "Hi! I'm <b>WhyMatch</b>. I send you up to 3 jobs that fit you, every morning or when you ask, "
        "each with the exact lines from the job description that show why it fits.\n\n"
        "<b>What I store:</b> your Telegram chat id and first name; your job preferences (roles, skills, "
        "experience, locations, dealbreakers); your resume text if you upload one (emails, phone numbers "
        "and links removed); the jobs I send you and your 👍/👎; and our last few messages.\n"
        f"Your resume text and messages to me are sent to an AI provider ({esc(provider)}) to build "
        "your profile and reply to you.\n\n"
        "/delete removes all of it, any time."
    )


def _plain(html_text: str) -> str:
    return re.sub(r"<[^>]+>", "", html_text)


@dataclass
class BotCore:
    connect: Callable[[], AbstractContextManager[psycopg.Connection]]  # autocommit connections
    llm: LLMClient
    daily_limit: int = 3
    provider_name: str = "an AI model provider"
    pdf_reader: Callable[[bytes], str] = pdf_to_text
    resume_llm: LLMClient | None = None  # LLM_MODEL_RESUME; None: same as llm

    # --- entry point -------------------------------------------------------------

    def handle(self, event: Event) -> Response:
        token = current_user.set(None)  # LLM calls made for this event are logged under the user
        try:
            return self._handle(event)
        finally:
            current_user.reset(token)

    def _handle(self, event: Event) -> Response:
        r = Response()
        with self.connect() as conn:
            user = store.get_user(conn, event.chat_id)
            if isinstance(event, Command) and event.name == "start":
                return self._start(conn, user, event, r)
            if isinstance(event, Command) and event.name == "help":
                return r.say(event.chat_id, HELP)
            if isinstance(event, Callback) and event.data == "consent":
                return self._consent(conn, event, r)
            if user is None or user.consent_at is None:
                if isinstance(event, Callback):
                    r.toast = "Please tap /start first"
                return r.say(event.chat_id, "Tap /start to begin.")
            store.touch(conn, user.id)
            current_user.set(user.id)
            if self._awaiting_confirm(user) and (
                    (isinstance(event, Command) and event.name not in ("delete", "edit"))
                    or (isinstance(event, Callback) and event.data == "find")):
                return self._confirm_first(user, r)
            if isinstance(event, Command):
                return self._command(conn, user, event, r)
            if isinstance(event, Callback):
                return self._callback(conn, user, event, r)
            if isinstance(event, Document):
                return self._document(conn, user, event, r)
            return self._text(conn, user, event, r)

    # --- onboarding ------------------------------------------------------------

    def _start(self, conn, user: store.User | None, event: Command, r: Response) -> Response:
        if user is not None and user.consent_at is not None:
            store.touch(conn, user.id)
            if self._awaiting_confirm(user):
                return self._confirm_first(user, r)
            if store.get_profile(conn, user.id):
                store.set_state(conn, user.id, {})
                return r.say(event.chat_id, "Welcome back! 👋\n\n" + HELP)
            store.set_state(conn, user.id, {})
            return r.say(event.chat_id, "How should I learn what you're looking for?", METHOD_BUTTONS)
        return r.say(event.chat_id, intro_text(self.provider_name),
                     [[Button("✅ I agree, let's start", "consent")]])

    def _consent(self, conn, event: Callback, r: Response) -> Response:
        user = store.create_user(conn, event.chat_id, event.user_name)
        store.set_state(conn, user.id, {})
        r.replace_buttons = []
        if store.get_profile(conn, user.id):
            return r.say(event.chat_id, "You're all set. " + HELP)
        return r.say(event.chat_id, "Thanks! How should I learn what you're looking for?", METHOD_BUTTONS)

    def _ask(self, chat_id: int, q: Question, r: Response, error: str | None = None) -> Response:
        buttons = [[Button(label, f"a:{value}")] for label, value in q.options]
        text = (f"{error}\n\n" if error else "") + q.prompt
        return r.say(chat_id, text, buttons)

    def _answer(self, conn, user: store.User, value: str, r: Response) -> Response:
        state = user.state
        chat = user.chat_id
        if state.get("step") == "q":
            i = state["i"]
            q = QUESTIONS[i]
            try:
                updates = answer(q.key, value)
            except AnswerError as exc:
                return self._ask(chat, q, r, str(exc))
            draft = {**state.get("draft", {}), **updates}
            if i + 1 < len(QUESTIONS):
                store.set_state(conn, user.id, {"step": "q", "i": i + 1, "draft": draft})
                return self._ask(chat, QUESTIONS[i + 1], r)
            return self._save_new_profile(conn, user, draft, None, r)
        if state.get("step") == "edit":
            q = BY_KEY[state["field"]]
            try:
                updates = answer(q.key, value)
            except AnswerError as exc:
                return self._ask(chat, q, r, str(exc))
            if state.get("target") == "draft":
                draft = {**state["draft"], **updates}
                store.set_state(conn, user.id, {"step": "confirm", "draft": draft,
                                                 "resume_text": state.get("resume_text")})
                return self._show_draft(chat, draft, r)
            current = store.get_profile(conn, user.id)
            if current is None:
                return self._need_profile(conn, user, r)
            profile = Profile.model_validate({**current[0].model_dump(), **updates})
            store.save_profile(conn, user.id, profile)
            store.set_state(conn, user.id, {})
            return r.say(chat, "Updated ✅\n\n" + format_profile(profile), FIND_BUTTON)
        return r.say(chat, "That button is from an old question. /edit to change your profile.")

    def _save_new_profile(self, conn, user: store.User, draft: dict[str, Any], resume_text: str | None,
                          r: Response, show_profile: bool = True) -> Response:
        try:
            profile = build_profile(draft)
        except ValidationError:
            logger.warning("incomplete draft for user %s", user.id)
            store.set_state(conn, user.id, {"step": "q", "i": 0, "draft": {}})
            return self._ask(user.chat_id, QUESTIONS[0], r, "Something was missing, let's go through it again.")
        store.save_profile(conn, user.id, profile, resume_text)
        store.set_state(conn, user.id, {})
        shown = "\n\n" + format_profile(profile) if show_profile else ""  # resume path: just confirmed it
        return r.say(user.chat_id, "Your profile is saved ✅" + shown
                     + "\n\nI'll send new matches every morning. Want some now?", FIND_BUTTON)

    def _show_draft(self, chat_id: int, draft: dict[str, Any], r: Response, intro: str | None = None) -> Response:
        try:
            text = format_profile(build_profile(draft))
        except ValidationError:
            text = esc(draft)
        if draft.get("remote_ok") is None:  # the resume didn't say: ask first, show the profile after
            lead = f"{intro}\n\n" if intro else "I've read your resume. One question first:\n\n"
            return r.say(chat_id, lead + "<b>Open to remote jobs?</b>",
                         [[Button("Yes", "rm:yes"), Button("No", "rm:no")]])
        return r.say(chat_id, (intro or "Here's what I got from your resume:") + "\n\n" + text,
                     [[Button("👍 Looks right", "ok"), Button("✏️ Edit", "edit")]])

    def _set_draft_remote(self, conn, user: store.User, value: bool, r: Response) -> Response:
        draft = {**user.state["draft"], "remote_ok": value}
        store.set_state(conn, user.id, {**user.state, "draft": draft})
        return self._show_draft(user.chat_id, draft, r, "Got it. Here's your profile:")

    def _confirm_first(self, user: store.User, r: Response) -> Response:
        """Commands while a resume draft awaits confirmation: keep the draft, ask again."""
        return self._show_draft(user.chat_id, user.state["draft"], r, "Please confirm your profile first.")

    @staticmethod
    def _awaiting_confirm(user: store.User | None) -> bool:
        return bool(user and user.state.get("step") == "confirm" and user.state.get("draft") is not None)

    def _document(self, conn, user: store.User, event: Document, r: Response) -> Response:
        is_pdf = (event.mime_type == "application/pdf") or (event.file_name or "").lower().endswith(".pdf")
        if not is_pdf:
            return r.say(user.chat_id, "Please send your resume as a PDF file.")
        try:
            resume_text = clean_resume(self.pdf_reader(event.data))
            draft = extract_profile(self.resume_llm or self.llm, resume_text)
        except ResumeError as exc:
            return r.say(user.chat_id, str(exc), [[Button("✍️ Answer 5 quick questions", "m:q")]])
        except LLMQuotaExhausted:
            logger.warning("resume extraction: every model's daily quota is used up (user %s)", user.id)
            return r.say(user.chat_id, AT_CAPACITY + " Or answer 5 quick questions now (no AI needed).",
                         [[Button("✍️ Answer 5 quick questions", "m:q")]])
        except LLMError:
            logger.exception("resume extraction failed for user %s", user.id)
            return r.say(user.chat_id, "Sorry, I couldn't read it right now. Please try again in a minute, "
                         "or answer 5 quick questions instead.", [[Button("✍️ Answer 5 quick questions", "m:q")]])
        store.set_state(conn, user.id, {"step": "confirm", "draft": draft, "resume_text": resume_text})
        return self._show_draft(user.chat_id, draft, r)

    def _need_profile(self, conn, user: store.User, r: Response) -> Response:
        store.set_state(conn, user.id, {})
        return r.say(user.chat_id, "Let's set up your profile first. How should I learn what you're looking for?",
                     METHOD_BUTTONS)

    def _edit_menu(self, conn, user: store.User, r: Response) -> Response:
        state = user.state
        if state.get("step") in ("confirm", "edit_pick", "edit") and state.get("draft") is not None:
            new_state = {"step": "edit_pick", "target": "draft", "draft": state["draft"],
                         "resume_text": state.get("resume_text")}
        elif store.get_profile(conn, user.id):
            new_state = {"step": "edit_pick", "target": "profile"}
        else:
            return self._need_profile(conn, user, r)
        store.set_state(conn, user.id, new_state)
        buttons = [[Button(q.label, f"ef:{q.key}") for q in QUESTIONS[i:i + 2]] for i in range(0, len(QUESTIONS), 2)]
        return r.say(user.chat_id, "What would you like to change?", buttons)

    # --- commands / callbacks / text ---------------------------------------------

    def _command(self, conn, user: store.User, event: Command, r: Response) -> Response:
        chat = user.chat_id
        name = event.name
        if name == "matches":
            return self.request_matches(conn, user, r)
        if name == "profile":
            prof = store.get_profile(conn, user.id)
            if prof is None:
                return self._need_profile(conn, user, r)
            return r.say(chat, "<b>Your profile</b>\n\n" + format_profile(prof[0]),
                         [[Button("✏️ Edit", "edit")]])
        if name == "edit":
            return self._edit_menu(conn, user, r)
        if name == "pause":
            store.set_paused(conn, user.id, True)
            return r.say(chat, "Paused ⏸ No nightly matches until you send /resume. /matches still works.")
        if name == "resume":
            store.set_paused(conn, user.id, False)
            return r.say(chat, "Resumed ▶️ You'll get new matches every morning again.")
        if name == "delete":
            return r.say(chat, "This deletes your profile, resume text, match history, feedback and our "
                         "messages. It can't be undone. Are you sure?",
                         [[Button("🗑 Yes, delete everything", "del:yes"), Button("Cancel", "del:no")]])
        return r.say(chat, "I don't know that command.\n\n" + HELP)

    def _callback(self, conn, user: store.User, event: Callback, r: Response) -> Response:
        data = event.data
        chat = user.chat_id
        if data == "m:resume":
            store.set_state(conn, user.id, {"step": "await_resume"})
            return r.say(chat, "Send me your resume as a PDF (max 5 MB).")
        if data == "m:q":
            store.set_state(conn, user.id, {"step": "q", "i": 0, "draft": {}})
            return self._ask(chat, QUESTIONS[0], r)
        if data.startswith("a:"):
            r.replace_buttons = []
            return self._answer(conn, user, data[2:], r)
        if data == "ok":
            state = user.state
            if state.get("step") != "confirm":
                r.toast = "Already saved"
                return r
            r.replace_buttons = []
            if state["draft"].get("remote_ok") is None:
                return self._show_draft(chat, state["draft"], r, "One more thing first.")
            return self._save_new_profile(conn, user, state["draft"], state.get("resume_text"), r,
                                          show_profile=False)
        if data in ("rm:yes", "rm:no"):
            if not self._awaiting_confirm(user):
                r.toast = "That button has expired"
                return r
            r.replace_buttons = []
            return self._set_draft_remote(conn, user, data == "rm:yes", r)
        if data == "edit":
            return self._edit_menu(conn, user, r)
        if data.startswith("ef:") and data[3:] in BY_KEY:
            state = user.state
            store.set_state(conn, user.id, {"step": "edit", "field": data[3:],
                                             "target": state.get("target", "profile"),
                                             "draft": state.get("draft"), "resume_text": state.get("resume_text")})
            return self._ask(chat, BY_KEY[data[3:]], r)
        if data == "find":
            return self.request_matches(conn, user, r)
        if data.startswith("fb:"):
            return self._feedback(conn, user, data, r)
        if data == "del:yes":
            counts = store.delete_user(conn, user.id)
            logger.info("deleted user %s: %s", user.id, counts)
            r.replace_buttons = []
            return r.say(chat, "Done. Everything I stored about you is deleted. Send /start if you ever "
                         "want to come back.")
        if data == "del:no":
            r.replace_buttons = []
            return r.say(chat, "Cancelled, nothing was deleted.")
        r.toast = "That button has expired"
        return r

    def _feedback(self, conn, user: store.User, data: str, r: Response) -> Response:
        try:
            _, delivered_id, value = data.split(":")
            row = store.set_feedback(conn, user.id, value, delivered_id=int(delivered_id))
        except ValueError:
            r.toast = "That button has expired"
            return r
        if row is None:
            r.toast = "I no longer have that match"
            return r
        r.toast = "Thanks! 👍 saved" if value == "up" else "Thanks! 👎 saved"
        r.replace_buttons = feedback_buttons(row["id"], value)
        return r

    def _text(self, conn, user: store.User, event: Text, r: Response) -> Response:
        step = user.state.get("step")
        if step in ("q", "edit"):
            return self._answer(conn, user, event.text, r)
        if step == "await_resume":
            return r.say(user.chat_id, "Please send your resume as a PDF file, or answer questions instead.",
                         [[Button("✍️ Answer 5 quick questions", "m:q")]])
        if step == "confirm":
            reply = event.text.strip().lower().rstrip("!.")
            if user.state["draft"].get("remote_ok") is None and reply in ("yes", "y", "no", "n"):
                return self._set_draft_remote(conn, user, reply.startswith("y"), r)
            return self._show_draft(user.chat_id, user.state["draft"], r)
        if step == "edit_pick":
            store.set_state(conn, user.id, {})
        prof = store.get_profile(conn, user.id)
        if prof is None:
            return self._need_profile(conn, user, r)
        return self._agent(conn, user, prof[0], event.text, r)

    # --- matches ------------------------------------------------------------------

    def request_matches(self, conn, user: store.User, r: Response) -> Response:
        chat = user.chat_id
        if store.get_profile(conn, user.id) is None:
            return self._need_profile(conn, user, r)
        pending = queue.pending_request(conn, user.id, "on_demand")
        if pending is not None and pending[1] == "running":
            return r.say(chat, "Working on your matches now. They'll arrive here in a few minutes.")
        if pending is None and queue.on_demand_count(conn, user.id) >= self.daily_limit:
            return r.say(chat, f"You've used your {self.daily_limit} searches for today. New matches still "
                         "arrive every morning" + (" once you /resume." if user.paused else "."))
        eq = queue.enqueue(conn, user.id, "on_demand")
        if not eq.created:
            return r.say(chat, f"I'm already working on your matches. You're #{eq.position} in the queue.")
        return r.say(chat, "Working on it, I'll message you in a few minutes. "
                     f"You're #{eq.position} in the queue.")

    # --- agent --------------------------------------------------------------------

    def _agent(self, conn, user: store.User, profile: Profile, text: str, r: Response) -> Response:
        turns, summary = store.get_memory(conn, user.id)
        ctx = AgentContext(profile, store.recent_deliveries(conn, user.id, limit=8), turns, summary)
        try:
            step = decide(self.llm, ctx, text)
        except LLMQuotaExhausted:
            logger.warning("agent: every model's daily quota is used up (user %s)", user.id)
            return r.say(user.chat_id, AT_CAPACITY + " Commands still work: /help")
        except LLMError:
            logger.exception("agent call failed for user %s", user.id)
            return r.say(user.chat_id, "Sorry, I can't answer right now (the AI service is busy). "
                         "Commands still work: /help")
        d = step.decision
        if d.tool is None:
            r.say(user.chat_id, esc(d.reply or "OK."))
        else:
            self._run_tool(conn, user, profile, d.tool.name, d.tool.args, r)
        said = "\n".join(_plain(m.text) for m in r.messages) or d.reply
        tool_note = f" [tool: {d.tool.name}]" if d.tool else ""
        store.save_memory(conn, user.id, add_turns(step.turns, text, said + tool_note), step.summary)
        return r

    def _run_tool(self, conn, user: store.User, profile: Profile, name: str, args: dict[str, Any],
                  r: Response) -> Response:
        chat = user.chat_id
        if name == "find_matches":
            return self.request_matches(conn, user, r)
        if name == "update_preferences":
            try:
                new, notes = parse_changes(args).apply(profile)
            except ValidationError:
                logger.warning("bad update_preferences args: %s", args)
                return r.say(chat, "I couldn't turn that into a profile change. You can use /edit instead.")
            if not notes:
                return r.say(chat, "Your profile already says that 👍")
            store.save_profile(conn, user.id, new)
            lines = "\n".join(f"• {esc(n)}" for n in notes)
            return r.say(chat, f"Updated ✅\n{lines}\n\nYour next matches will use this.", FIND_BUTTON)
        job_id = _int(args.get("job_id"))
        if name == "explain_match":
            row = store.get_delivery(conn, user.id, job_id) if job_id is not None else None
            if row is None:
                return r.say(chat, "I can only explain jobs I've sent you. Which one do you mean?")
            return r.say(chat, format_explanation(row["details"]))
        if name == "give_feedback":
            value = args.get("value")
            row = (store.set_feedback(conn, user.id, value, job_id=job_id)
                   if job_id is not None and value in ("up", "down") else None)
            if row is None:
                return r.say(chat, "Which job do you mean? I can only take feedback on jobs I've sent you.")
            return r.say(chat, f"Thanks, noted {'👍' if value == 'up' else '👎'} for "
                         f"{esc(row['details'].get('title'))} at {esc(row['details'].get('company'))}.")
        return r.say(chat, "Sorry, I can't do that.")


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
