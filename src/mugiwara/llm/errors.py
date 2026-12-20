# --------------------------------------------------
# Exceptions
# --------------------------------------------------

class LLMError(Exception):
    """Base exception for LLM-related errors."""


class LLMConnectionError(LLMError):
    """Unable to connect to the inference server."""


class LLMServerError(LLMError):
    """The inference server returned an error."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code