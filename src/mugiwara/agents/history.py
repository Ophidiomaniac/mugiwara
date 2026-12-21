class ConversationHistory:
    """Store a single conversation's text messages in memory."""

    def __init__(self) -> None:
        self._messages: list[dict[str, str]] = []

    def add_user(self, content: str) -> None:
        """Append a user message."""
        self._add_message("user", content)

    def add_assistant(self, content: str) -> None:
        """Append an assistant message."""
        self._add_message("assistant", content)

    def _add_message(self, role: str, content: str) -> None:
        if not isinstance(content, str):
            raise TypeError("Message content must be a string.")
        self._messages.append({"role": role, "content": content})

    def get_messages(self) -> list[dict[str, str]]:
        """Return copies of the messages in conversation order."""
        return [message.copy() for message in self._messages]

    def clear(self) -> None:
        """Remove all messages from this history."""
        self._messages.clear()
