
from typing import Any

from openai import OpenAI


class LLMClient:
    """Client for communicating with Mugiwara's local LLM server."""

    def __init__(
        self,
        base_url: str = "http://llm-server:8000/v1",
        model: str = "mugiwara-9b",
        api_key: str = "not-needed",
        timeout: float = 120.0,
    ):
        self.model = model

        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )


    def generate(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
        stream: bool = False,
        **kwargs: Any,
    ):
        """Generate a chat completion, optionally streaming."""

        request = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
            **kwargs,
        }

        if reasoning_effort is not None:
            request["extra_body"] = {
                "reasoning_effort": reasoning_effort
            }

        return self.client.chat.completions.create(**request)


    def close(self):
        """Close the underlying HTTP client."""
        self.client.close()
