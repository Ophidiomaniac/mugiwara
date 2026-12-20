import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from openai import APIConnectionError, APIStatusError

from mugiwara.llm import (
    LLMClient,
    LLMConnectionError,
    LLMError,
    LLMResponse,
    LLMServerError,
    LLMStreamChunk,
)


def make_choice(content="hello", reasoning=None, tool_calls=None, finish="stop"):
    message = SimpleNamespace(
        content=content, reasoning_content=reasoning, tool_calls=tool_calls
    )
    return SimpleNamespace(message=message, finish_reason=finish)


def make_chunk(content=None, reasoning=None, tools=None, finish=None, usage=None):
    delta = SimpleNamespace(content=content, reasoning_content=reasoning, tool_calls=tools)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish)], usage=usage
    )


class LLMClientTests(unittest.TestCase):
    def setUp(self):
        self.sdk_patch = patch("mugiwara.llm.client.OpenAI")
        self.sdk_factory = self.sdk_patch.start()
        self.addCleanup(self.sdk_patch.stop)
        self.sdk = self.sdk_factory.return_value
        self.create = self.sdk.chat.completions.create
        self.client = LLMClient(base_url="http://localhost:8000/v1", model="test-model")
        self.messages = [{"role": "user", "content": "Hello"}]

    def test_client_configuration_and_cleanup(self):
        self.sdk_factory.assert_called_once_with(
            base_url="http://localhost:8000/v1", api_key="not-needed", timeout=120.0
        )
        with self.client as client:
            self.assertIs(client, self.client)
        self.sdk.close.assert_called_once_with()

    def test_generate_builds_request_and_maps_response(self):
        tool = Mock()
        tool.model_dump.return_value = {"id": "call_1", "type": "function"}
        usage = Mock()
        usage.model_dump.return_value = {"total_tokens": 12}
        raw = SimpleNamespace(
            choices=[make_choice("answer", "thinking", [tool], "tool_calls")],
            usage=usage,
            model="test-model",
        )
        self.create.return_value = raw
        response = self.client.generate(
            self.messages, temperature=0.2, max_tokens=42,
            reasoning_effort="high", extra_body={"custom": True},
            response_format={"type": "json_object"},
        )
        self.create.assert_called_once_with(
            model="test-model", messages=self.messages, temperature=0.2, max_tokens=42,
            extra_body={"custom": True, "reasoning_effort": "high"},
            response_format={"type": "json_object"},
        )
        self.assertIsInstance(response, LLMResponse)
        self.assertEqual(response.content, "answer")
        self.assertEqual(response.reasoning_content, "thinking")
        self.assertEqual(response.finish_reason, "tool_calls")
        self.assertEqual(response.usage, {"total_tokens": 12})
        self.assertEqual(response.tool_calls, [{"id": "call_1", "type": "function"}])
        self.assertIs(response.raw, raw)

    def test_generate_handles_absent_content_and_metadata(self):
        self.create.return_value = SimpleNamespace(
            choices=[make_choice(content=None)], usage=None, model="test-model"
        )
        response = self.client.generate(self.messages)
        self.assertEqual(response.content, "")
        self.assertIsNone(response.usage)
        self.assertIsNone(response.tool_calls)
        self.assertNotIn("extra_body", self.create.call_args.kwargs)

    def test_stream_maps_chunks_and_usage_only_events(self):
        tool = Mock()
        tool.model_dump.return_value = {"index": 0}
        usage = Mock()
        usage.model_dump.return_value = {"total_tokens": 8}
        self.create.return_value = iter([
            make_chunk(reasoning="thinking"),
            make_chunk(content="hello", tools=[tool], finish="tool_calls"),
            SimpleNamespace(choices=[], usage=usage),
        ])
        chunks = list(self.client.stream(self.messages, reasoning_effort="low"))
        self.assertTrue(all(isinstance(chunk, LLMStreamChunk) for chunk in chunks))
        self.assertEqual(chunks[0].reasoning_content, "thinking")
        self.assertEqual(chunks[1].content, "hello")
        self.assertEqual(chunks[1].tool_calls, [{"index": 0}])
        self.assertEqual(chunks[1].finish_reason, "tool_calls")
        self.assertEqual(chunks[2].usage, {"total_tokens": 8})
        self.assertTrue(self.create.call_args.kwargs["stream"])
        self.assertEqual(self.create.call_args.kwargs["extra_body"]["reasoning_effort"], "low")

    def test_connection_error_is_translated(self):
        self.create.side_effect = APIConnectionError(request=Mock())
        with self.assertRaises(LLMConnectionError) as caught:
            self.client.generate(self.messages)
        self.assertIsInstance(caught.exception.__cause__, APIConnectionError)

    def test_server_error_preserves_status(self):
        response = MagicMock(status_code=503)
        self.create.side_effect = APIStatusError("unavailable", response=response, body=None)
        with self.assertRaises(LLMServerError) as caught:
            self.client.generate(self.messages)
        self.assertEqual(caught.exception.status_code, 503)

    def test_stream_iteration_errors_are_translated(self):
        def failing_stream():
            yield make_chunk(content="partial")
            raise APIConnectionError(request=Mock())

        self.create.return_value = failing_stream()
        stream = self.client.stream(self.messages)
        self.assertEqual(next(stream).content, "partial")
        with self.assertRaises(LLMConnectionError):
            next(stream)

    def test_unexpected_errors_are_wrapped(self):
        self.create.side_effect = ValueError("bad response")
        with self.assertRaises(LLMError) as caught:
            self.client.generate(self.messages)
        self.assertIsInstance(caught.exception.__cause__, ValueError)


if __name__ == "__main__":
    unittest.main()
