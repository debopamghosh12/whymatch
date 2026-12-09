"""A fake Telegram chat for driving BotCore in tests: send commands/text/files, tap buttons."""

from __future__ import annotations

from app.bot.core import BotCore, Callback, Command, Document, Text
from app.bot.messages import Outgoing, Response


class FakeChat:
    def __init__(self, core: BotCore, chat_id: int = 1001, name: str = "Asha") -> None:
        self.core = core
        self.chat_id = chat_id
        self.name = name
        self.messages: list[Outgoing] = []  # everything the bot said, in order
        self.last: Response = Response()

    def _go(self, event) -> Response:
        self.last = self.core.handle(event)
        self.messages.extend(self.last.messages)
        return self.last

    def command(self, name: str, args: str = "") -> Response:
        return self._go(Command(self.chat_id, name, args, self.name))

    def say(self, text: str) -> Response:
        return self._go(Text(self.chat_id, text, self.name))

    def upload(self, data: bytes, file_name: str = "resume.pdf", mime: str = "application/pdf") -> Response:
        return self._go(Document(self.chat_id, file_name, mime, data))

    def press(self, data: str) -> Response:
        return self._go(Callback(self.chat_id, data, self.name))

    def tap(self, label: str) -> Response:
        """Press the newest button whose text contains `label`."""
        for message in reversed(self.messages):
            for row in message.buttons:
                for button in row:
                    if label.lower() in button.text.lower() and button.data:
                        return self.press(button.data)
        raise AssertionError(f"no button {label!r}; last buttons: {self.messages[-1].button_labels() if self.messages else []}")

    @property
    def text(self) -> str:
        """Text of the last response's messages."""
        return "\n".join(m.text for m in self.last.messages)
