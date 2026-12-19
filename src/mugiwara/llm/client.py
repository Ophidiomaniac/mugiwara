
from dataclasses import dataclass
from typing import Any, Iterator

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
)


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


# --------------------------------------------------
# LLM Client
# --------------------------------------------------

class LLMClient:
    """Client for Mugiwara's local LLM inference server."""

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

    # --------------------------------------------------
    # Request construction
    # --------------------------------------------------

    def _build_request(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        reasoning_effort: str | None,
        **kwargs,
    ) -> dict:

        request = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **kwargs,
        }

        # Preserve any additional template/API settings.
        if reasoning_effort is not None:
            extra_body = request.get("extra_body", {}).copy()
            extra_body["reasoning_effort"] = reasoning_effort
            request["extra_body"] = extra_body

        return request

    # --------------------------------------------------
    # Error handling
    # --------------------------------------------------

    @staticmethod
    def _handle_error(error: Exception) -> None:

        if isinstance(error, (APIConnectionError, APITimeoutError)):
            raise LLMConnectionError(
                f"Could not connect to LLM server: {error}"
            ) from error

        if isinstance(error, APIStatusError):
            raise LLMServerError(
                f"LLM server returned an error: {error}",
                status_code=error.status_code,
            ) from error

        raise LLMError(f"LLM request failed: {error}") from error

    # --------------------------------------------------
    # Normal generation
    # --------------------------------------------------

    def generate(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
        **kwargs,
    ) -> LLMResponse:
        """Generate a complete response."""

        request = self._build_request(
            messages,
            temperature,
            max_tokens,
            reasoning_effort,
            **kwargs,
        )

        try:
            response = self.client.chat.completions.create(**request)

            choice = response.choices[0]
            message = choice.message

            return LLMResponse(
                content=message.content or "",
                reasoning_content=getattr(
                    message, "reasoning_content", None
                ),
                finish_reason=choice.finish_reason,
                usage=(
                    response.usage.model_dump()
                    if response.usage else None
                ),
                model=response.model,
                tool_calls=(
                    [call.model_dump() for call in message.tool_calls]
                    if message.tool_calls else None
                ),
                raw=response,
            )

        except Exception as error:
            self._handle_error(error)

    # --------------------------------------------------
    # Streaming generation
    # --------------------------------------------------

    def stream(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
        **kwargs,
    ) -> Iterator[LLMStreamChunk]:
        """Stream response chunks as they arrive."""

        request = self._build_request(
            messages,
            temperature,
            max_tokens,
            reasoning_effort,
            **kwargs,
        )

        try:
            response = self.client.chat.completions.create(
                **request,
                stream=True,
            )

            for chunk in response:

                # Some servers may send usage-only chunks.
                usage = (
                    chunk.usage.model_dump()
                    if chunk.usage else None
                )

                if not chunk.choices:
                    yield LLMStreamChunk(usage=usage)
                    continue

                delta = chunk.choices[0].delta

                yield LLMStreamChunk(
                    content=getattr(delta, "content", None) or "",
                    reasoning_content=getattr(
                        delta, "reasoning_content", None
                    ) or "",
                    finish_reason=chunk.choices[0].finish_reason,
                    tool_calls=(
                        [
                            call.model_dump()
                            for call in delta.tool_calls
                        ]
                        if delta.tool_calls else None
                    ),
                    usage=usage,
                )

        except Exception as error:
            self._handle_error(error)

    # --------------------------------------------------
    # Cleanup
    # --------------------------------------------------

    def close(self):
        """Close the underlying HTTP client."""

        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
