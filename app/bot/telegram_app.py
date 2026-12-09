"""python-telegram-bot adapter: Telegram updates -> core events -> sent responses.

The core is sync (psycopg, LLM over httpx), so each update runs it in a worker thread
(asyncio.to_thread). Polling or webhook is chosen by TELEGRAM_MODE.
"""

from __future__ import annotations

import asyncio
import logging

from telegram import (
    BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions, Update,
)
from telegram.constants import ParseMode
from telegram.ext import (
    Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters,
)

from app.bot.core import BotCore, Callback, Command, Document, Event, Text
from app.bot.messages import Button, Response
from app.bot.resume import MAX_PDF_BYTES

logger = logging.getLogger(__name__)

COMMANDS = [
    ("matches", "Find new matches now"),
    ("profile", "See your profile"),
    ("edit", "Change one part of your profile"),
    ("pause", "Stop nightly matches"),
    ("resume", "Start nightly matches again"),
    ("delete", "Delete everything stored about you"),
    ("help", "What I can do"),
]
CORE_KEY = "core"


def markup(buttons: list[list[Button]] | None) -> InlineKeyboardMarkup | None:
    if not buttons:
        return None
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(b.text, url=b.url) if b.url else InlineKeyboardButton(b.text, callback_data=b.data)
         for b in row]
        for row in buttons
    ])


async def _send(context: ContextTypes.DEFAULT_TYPE, response: Response) -> None:
    for m in response.messages:
        await context.bot.send_message(
            chat_id=m.chat_id, text=m.text, parse_mode=ParseMode.HTML,
            reply_markup=markup(m.buttons), link_preview_options=LinkPreviewOptions(is_disabled=True),
        )


async def _run(context: ContextTypes.DEFAULT_TYPE, event: Event) -> Response:
    core: BotCore = context.application.bot_data[CORE_KEY]
    return await asyncio.to_thread(core.handle, event)


def _name(update: Update) -> str | None:
    user = update.effective_user
    return user.first_name if user else None


async def on_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = update.message.text or ""
    name, _, args = text.lstrip("/").partition(" ")
    name = name.split("@", 1)[0].lower()  # /start@WhyMatchBot
    await _send(context, await _run(context, Command(update.effective_chat.id, name, args, _name(update))))


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    event = Text(update.effective_chat.id, update.message.text or "", _name(update))
    await update.effective_chat.send_chat_action("typing")
    await _send(context, await _run(context, event))


async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    doc = update.message.document
    chat_id = update.effective_chat.id
    if doc.file_size and doc.file_size > MAX_PDF_BYTES:
        await context.bot.send_message(chat_id, "That file is over 5 MB. Please send a smaller PDF.")
        return
    await update.effective_chat.send_chat_action("typing")
    data = bytes(await (await doc.get_file()).download_as_bytearray())
    await _send(context, await _run(context, Document(chat_id, doc.file_name, doc.mime_type, data)))


async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    response = await _run(context, Callback(update.effective_chat.id, query.data or "", _name(update)))
    await query.answer(response.toast)
    if response.replace_buttons is not None:
        try:
            await query.edit_message_reply_markup(markup(response.replace_buttons))
        except Exception:  # noqa: BLE001 - "message is not modified" etc. are harmless
            logger.debug("could not edit buttons", exc_info=True)
    await _send(context, response)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("update failed", exc_info=context.error)
    if isinstance(update, Update) and update.effective_chat:
        try:
            await context.bot.send_message(update.effective_chat.id, "Sorry, something went wrong. Please try again.")
        except Exception:  # noqa: BLE001
            pass


async def _post_init(app: Application) -> None:
    await app.bot.set_my_commands([BotCommand(name, desc) for name, desc in COMMANDS])


def build_application(token: str, core: BotCore) -> Application:
    app = Application.builder().token(token).post_init(_post_init).build()
    app.bot_data[CORE_KEY] = core
    private = filters.ChatType.PRIVATE
    names = ["start", "help"] + [name for name, _ in COMMANDS if name != "help"]
    app.add_handler(CommandHandler(names, on_command, filters=private))
    app.add_handler(MessageHandler(private & filters.COMMAND, on_command))  # unknown commands -> help
    app.add_handler(MessageHandler(private & filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, on_text))
    app.add_handler(CallbackQueryHandler(on_callback))
    app.add_error_handler(on_error)
    return app


def run(app: Application, mode: str, *, webhook_url: str | None = None, webhook_secret: str | None = None,
        port: int = 8443) -> None:
    if mode == "webhook":
        if not webhook_url:
            raise ValueError("TELEGRAM_MODE=webhook needs TELEGRAM_WEBHOOK_URL")
        path = "telegram"
        app.run_webhook(listen="0.0.0.0", port=port, url_path=path,
                        webhook_url=f"{webhook_url.rstrip('/')}/{path}", secret_token=webhook_secret,
                        allowed_updates=Update.ALL_TYPES)
    else:
        app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=False)

