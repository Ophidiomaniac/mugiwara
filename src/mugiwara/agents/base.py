from ..llm import LLMClient, LLMResponse
from ..prompts import AgentPrompt
from .errors import IncompleteResponseError
from .history import ConversationHistory


class BaseAgent:
    """Run synchronous text conversations with an agent's prompt and history."""

    def __init__(self, config: AgentPrompt, llm_client: LLMClient) -> None:
        self.config = config
        self.llm_client = llm_client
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
        response = self.llm_client.generate(
            messages=messages,
            temperature=generation.temperature,
            max_tokens=generation.max_tokens,
            reasoning_effort=generation.reasoning_effort,
            **extra_options,
        )

        if not isinstance(response.content, str):
            raise TypeError("Response content must be a string.")
        if not response.content.strip():
            raise IncompleteResponseError(response)

        self.history.add_user(message)
        self.history.add_assistant(response.content)
        return response

    def clear_history(self) -> None:
        """Clear this agent's saved conversation."""
        self.history.clear()
