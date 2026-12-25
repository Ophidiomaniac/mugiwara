from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..llm import LLMResponse


class IncompleteResponseError(RuntimeError):
    """The model returned no usable text for an agent turn."""

    def __init__(self, response: LLMResponse) -> None:
        self.response = response
        super().__init__(
            f"LLM returned empty response content (finish_reason={response.finish_reason!r})."
        )


class ToolCallError(RuntimeError):
    """The model returned an invalid or unexpected tool call."""


class ToolRoundLimitError(ToolCallError):
    """The agent reached its configured tool-round limit."""


class PendingToolRunError(ToolCallError):
    """A pending tool run must be resumed or discarded explicitly."""


class AgentApprovalRequired(ToolCallError):
    """A tool batch is paused until the user approves or rejects it."""

    def __init__(self, requests: list[dict]) -> None:
        from copy import deepcopy

        self.requests = deepcopy(requests)
        super().__init__("Tool actions require approval. Inspect requests, then resume(approved=True/False).")
