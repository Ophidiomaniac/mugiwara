import json
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

from ..llm import LLMClient, LLMResponse
from ..prompts import AgentPrompt
from ..tools import ToolRegistry
from .errors import (
    AgentApprovalRequired,
    IncompleteResponseError,
    PendingToolRunError,
    ToolCallError,
    ToolRoundLimitError,
)
from .history import ConversationHistory
from .tool_history import ToolExecutionHistory


@dataclass
class _PendingToolRun:
    message: str
    messages: list[dict]
    response: LLMResponse
    seen_ids: set[str]
    registry: ToolRegistry
    approvals: list[dict] | None = None
    remaining_rounds: int | None = None


class BaseAgent:
    """Run synchronous conversations with optional local tool calls."""

    def __init__(
        self,
        config: AgentPrompt,
        llm_client: LLMClient,
        tool_registry: ToolRegistry | None = None,
        max_tool_rounds: int = 5,
    ) -> None:
        self._validate_round_limit(max_tool_rounds)
        self.config = config
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.max_tool_rounds = max_tool_rounds
        self.history = ConversationHistory()
        self.tool_history = ToolExecutionHistory()
        self._pending_run: _PendingToolRun | None = None

    @staticmethod
    def _validate_round_limit(limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("max_tool_rounds must be a non-negative integer.")

    @property
    def has_pending_run(self) -> bool:
        return self._pending_run is not None

    @property
    def pending_approvals(self) -> list[dict]:
        """Return previews of actions awaiting approval."""
        return deepcopy(self._pending_run.approvals or []) if self._pending_run else []

    def get_messages(self) -> list[dict[str, str]]:
        """Build the system prompt and saved conversation for an LLM request."""
        return [
            {"role": "system", "content": self.config.system_prompt},
            *self.history.get_messages(),
        ]

    def respond(self, message: str) -> LLMResponse:
        """Generate a response and save the turn after generation succeeds."""
        if self.has_pending_run:
            raise PendingToolRunError("Resume or discard the pending tool run first.")
        if not isinstance(message, str):
            raise TypeError("Message must be a string.")

        messages = self.get_messages()
        messages.append({"role": "user", "content": message})
        return self._run(message, messages, set(), self.max_tool_rounds)

    def resume(
        self, *, max_tool_rounds: int | None = None, approved: bool | None = None
    ) -> LLMResponse:
        """Continue a paused run with a fresh round allowance."""
        if self._pending_run is None:
            raise PendingToolRunError("There is no pending tool run to resume.")
        pending = self._pending_run
        if pending.approvals and not isinstance(approved, bool):
            raise PendingToolRunError("This run needs an explicit approved=True or approved=False decision.")
        if not pending.approvals and approved is not None:
            raise PendingToolRunError("This run is paused for a round limit, not approval.")
        limit = max_tool_rounds
        if limit is None:
            limit = pending.remaining_rounds if pending.approvals else self.max_tool_rounds
        self._validate_round_limit(limit)
        if self.tool_registry is not pending.registry:
            raise PendingToolRunError("The tool registry changed while the run was paused.")
        self._pending_run = None
        return self._run(
            pending.message, pending.messages, pending.seen_ids, limit,
            pending_response=pending.response, approval=approved,
            previous_previews=pending.approvals,
        )

    def discard_pending_run(self) -> None:
        """Forget a paused run. Completed tool effects remain on disk."""
        self._pending_run = None

    def _run(
        self,
        message: str,
        messages: list[dict],
        seen_call_ids: set[str],
        round_limit: int,
        *,
        pending_response: LLMResponse | None = None,
        approval: bool | None = None,
        previous_previews: list[dict] | None = None,
    ) -> LLMResponse:
        generation = self.config.generation
        extra_options = {}
        if generation.reasoning_budget_tokens is not None:
            extra_options["extra_body"] = {
                "reasoning_budget_tokens": generation.reasoning_budget_tokens
            }
        schemas = self.tool_registry.get_schemas() if self.tool_registry is not None else []
        if schemas:
            extra_options["tools"] = schemas

        rounds = 0
        while True:
            if pending_response is not None:
                response = pending_response
                pending_response = None
            else:
                response = self.llm_client.generate(
                    messages=messages,
                    temperature=generation.temperature,
                    max_tokens=generation.max_tokens,
                    reasoning_effort=generation.reasoning_effort,
                    **extra_options,
                )

            if not isinstance(response.content, str):
                raise TypeError("Response content must be a string.")
            if not response.tool_calls:
                if not response.content.strip():
                    raise IncompleteResponseError(response)
                break
            if not schemas or self.tool_registry is None:
                raise ToolCallError("The model requested tools, but none are available.")
            if rounds >= round_limit:
                self._pending_run = _PendingToolRun(
                    message, deepcopy(messages), response, set(seen_call_ids), self.tool_registry,
                )
                raise ToolRoundLimitError(
                    f"Tool round limit ({round_limit}) reached. Use resume() to continue."
                )

            next_seen_ids = set(seen_call_ids)
            calls = self._parse_tool_calls(response.tool_calls, next_seen_ids)
            # Validate the entire batch before executing any of its calls.
            protected = []
            for call, arguments in calls:
                name = call["function"]["name"]
                self.tool_registry.get(name).validate_arguments(arguments)
                if self.tool_registry.needs_approval(name):
                    protected.append((call, arguments))
            previews = []
            if protected and approval is not False:
                for call, arguments in protected:
                    name = call["function"]["name"]
                    previews.append({
                        "call_id": call["id"], "name": name, "arguments": deepcopy(arguments),
                        "preview": self.tool_registry.preview(name, arguments),
                    })
            if protected and (approval is None or (approval is True and previews != previous_previews)):
                self._pending_run = _PendingToolRun(
                    message, deepcopy(messages), response, set(seen_call_ids), self.tool_registry,
                    approvals=previews, remaining_rounds=round_limit - rounds,
                )
                raise AgentApprovalRequired(previews)
            seen_call_ids.update(next_seen_ids)
            assistant_message = {
                "role": "assistant",
                "content": response.content or None,
                "tool_calls": [call for call, _ in calls],
            }
            if response.reasoning_content:
                assistant_message["reasoning_content"] = response.reasoning_content
            messages.append(assistant_message)
            for call, arguments in calls:
                needs_approval = self.tool_registry.needs_approval(call["function"]["name"])
                if needs_approval and approval is False:
                    self.tool_history.record(
                        call_id=call["id"], name=call["function"]["name"], arguments=arguments,
                        status="denied", duration_seconds=0, error="User denied this action.",
                    )
                    result = {"error": "User denied this action."}
                else:
                    result = self._execute_tool(call, arguments, approved=needs_approval and approval is True)
                try:
                    content = result if isinstance(result, str) else json.dumps(result)
                except (TypeError, ValueError) as error:
                    raise ToolCallError("Tool result cannot be serialized as JSON.") from error
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
            rounds += 1
            approval = None
            previous_previews = None

        self.history.add_user(message)
        self.history.add_assistant(response.content)
        return response

    def _execute_tool(self, call: dict, arguments: dict, *, approved: bool = False) -> object:
        name = call["function"]["name"]
        started = perf_counter()
        try:
            if approved:
                result = self.tool_registry.execute(name, arguments, approved=True)
            else:
                result = self.tool_registry.execute(name, arguments)
        except Exception as error:
            self.tool_history.record(
                call_id=call["id"], name=name, arguments=arguments, status="error",
                duration_seconds=perf_counter() - started, error=str(error),
            )
            raise
        self.tool_history.record(
            call_id=call["id"], name=name, arguments=arguments, status="success",
            duration_seconds=perf_counter() - started,
        )
        return result

    @staticmethod
    def _parse_tool_calls(tool_calls: list, seen_ids: set[str]) -> list[tuple[dict, dict]]:
        if not isinstance(tool_calls, list):
            raise ToolCallError("Tool calls must be a list.")
        parsed = []
        for call in tool_calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise ToolCallError("Expected a function tool call.")
            call_id = call.get("id")
            function = call.get("function")
            if not isinstance(call_id, str) or not call_id or call_id in seen_ids:
                raise ToolCallError("Tool call IDs must be non-empty and unique.")
            if not isinstance(function, dict):
                raise ToolCallError("Tool call must include a function.")
            name, raw_arguments = function.get("name"), function.get("arguments")
            if not isinstance(name, str) or not name or not isinstance(raw_arguments, str):
                raise ToolCallError("Tool call must include a name and JSON arguments.")
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as error:
                raise ToolCallError(f"Invalid JSON arguments for '{name}'.") from error
            if not isinstance(arguments, dict):
                raise ToolCallError(f"Arguments for '{name}' must be a JSON object.")
            seen_ids.add(call_id)
            parsed.append(({
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": raw_arguments},
            }, arguments))
        return parsed

    def clear_history(self) -> None:
        """Clear the saved conversation and any paused run; keep the tool log."""
        self.history.clear()
        self.discard_pending_run()
