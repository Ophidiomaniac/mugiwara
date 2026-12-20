from dataclasses import dataclass
from typing import Any

# --------------------------------------------------
# Response models
# --------------------------------------------------

@dataclass
class LLMResponse:
    """Complete response returned by the LLM."""

    content: str
    reasoning_content: str | None
    finish_reason: str | None
    usage: dict | None
    model: str | None
    tool_calls: list | None = None
    raw: Any = None


@dataclass
class LLMStreamChunk:
    """A single chunk received during streaming."""

    content: str = ""
    reasoning_content: str = ""
    finish_reason: str | None = None
    tool_calls: list | None = None
    usage: dict | None = None

