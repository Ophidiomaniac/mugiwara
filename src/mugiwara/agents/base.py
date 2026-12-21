import json

from ..llm import LLMClient, LLMResponse
from ..prompts import AgentPrompt
from ..tools import ToolRegistry
from .errors import IncompleteResponseError, ToolCallError, ToolRoundLimitError
from .history import ConversationHistory


class BaseAgent:
    """Run synchronous conversations with optional local tool calls."""

    def __init__(
        self,
        config: AgentPrompt,
        llm_client: LLMClient,
        tool_registry: ToolRegistry | None = None,
        max_tool_rounds: int = 5,
    ) -> None:
        if isinstance(max_tool_rounds, bool) or not isinstance(max_tool_rounds, int) or max_tool_rounds < 0:
            raise ValueError("max_tool_rounds must be a non-negative integer.")
        self.config = config
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.max_tool_rounds = max_tool_rounds
        self.history = ConversationHistory()

    def get_messages(self) -> list[dict[str, str]]:
        """Build the system prompt and saved conversation for an LLM request."""
        return [
            {"role": "system", "content": self.config.system_prompt},
            *self.history.get_messages(),
        ]

    def respond(self, message: str) -> LLMResponse:
        """Generate a response and save the turn after generation succeeds."""
        if not isinstance(message, str):
            raise TypeError("Message must be a string.")

        messages = self.get_messages()
        messages.append({"role": "user", "content": message})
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
        seen_call_ids: set[str] = set()
        while True:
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
            if rounds >= self.max_tool_rounds:
                raise ToolRoundLimitError(f"Tool round limit ({self.max_tool_rounds}) reached.")

            calls = self._parse_tool_calls(response.tool_calls, seen_call_ids)
            # Validate the entire batch before executing any of its calls.
            for call, arguments in calls:
                self.tool_registry.get(call["function"]["name"]).validate_arguments(arguments)
            assistant_message = {
                "role": "assistant",
                "content": response.content or None,
                "tool_calls": [call for call, _ in calls],
            }
            if response.reasoning_content:
                assistant_message["reasoning_content"] = response.reasoning_content
            messages.append(assistant_message)
            for call, arguments in calls:
                result = self.tool_registry.execute(call["function"]["name"], arguments)
                try:
                    content = result if isinstance(result, str) else json.dumps(result)
                except (TypeError, ValueError) as error:
                    raise ToolCallError("Tool result cannot be serialized as JSON.") from error
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
            rounds += 1

        self.history.add_user(message)
        self.history.add_assistant(response.content)
        return response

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
        """Clear this agent's saved conversation."""
        self.history.clear()
