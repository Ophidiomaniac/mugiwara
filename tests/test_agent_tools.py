import unittest
from copy import deepcopy
from unittest.mock import Mock

from mugiwara.agents import BaseAgent, IncompleteResponseError, ToolCallError, ToolRoundLimitError
from mugiwara.llm import LLMClient, LLMResponse
from mugiwara.prompts import AgentPrompt
from mugiwara.tools import Tool, ToolExecutionError, ToolNotFoundError, ToolRegistry, ToolValidationError


def response(content="", calls=None):
    return LLMResponse(
        content=content, reasoning_content=None,
        finish_reason="tool_calls" if calls else "stop",
        usage=None, model="test", tool_calls=calls,
    )


def call(call_id="call_1", name="echo", arguments='{"text": "hello"}'):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class AgentToolTests(unittest.TestCase):
    def setUp(self):
        self.config = AgentPrompt("franky", "engineer", "Writes code", "You are Franky.")
        self.llm = Mock(spec=LLMClient)
        self.registry = ToolRegistry()
        self.handler = Mock(side_effect=lambda text: text.upper())
        self.registry.register(Tool("echo", "Uppercase text.", {"text": str}, self.handler))
        self.agent = BaseAgent(self.config, self.llm, self.registry, max_tool_rounds=2)

    def test_tool_result_is_sent_back_and_final_turn_is_saved(self):
        requests = []
        replies = iter([response(calls=[call()]), response("Done")])

        def generate(**kwargs):
            requests.append(deepcopy(kwargs))
            return next(replies)

        self.llm.generate.side_effect = generate
        self.assertEqual(self.agent.respond("Uppercase hello").content, "Done")
        self.handler.assert_called_once_with(text="hello")
        self.assertEqual(requests[0]["tools"], self.registry.get_schemas())
        self.assertEqual(requests[1]["messages"][-2:], [
            {"role": "assistant", "content": None, "tool_calls": [call()]},
            {"role": "tool", "tool_call_id": "call_1", "content": "HELLO"},
        ])
        self.assertEqual(self.agent.history.get_messages(), [
            {"role": "user", "content": "Uppercase hello"},
            {"role": "assistant", "content": "Done"},
        ])

    def test_multiple_calls_and_json_results(self):
        self.registry.register(Tool("count", "Count.", {}, lambda: {"count": 2}))
        self.llm.generate.side_effect = [
            response(calls=[call(), call("call_2", "count", "{}")]), response("Done"),
        ]
        self.agent.respond("Run both")
        messages = self.llm.generate.call_args.kwargs["messages"]
        self.assertEqual(messages[-2], {"role": "tool", "tool_call_id": "call_1", "content": "HELLO"})
        self.assertEqual(messages[-1], {"role": "tool", "tool_call_id": "call_2", "content": '{"count": 2}'})

    def test_multiple_rounds_and_limit(self):
        self.llm.generate.side_effect = [
            response(calls=[call("a")]), response(calls=[call("b")]), response(calls=[call("c")]),
        ]
        with self.assertRaises(ToolRoundLimitError):
            self.agent.respond("Keep going")
        self.assertEqual(self.handler.call_count, 2)
        self.assertEqual(self.llm.generate.call_count, 3)
        self.assertEqual(self.agent.history.get_messages(), [])

    def test_no_tools_preserves_text_only_behavior(self):
        agent = BaseAgent(self.config, self.llm)
        self.llm.generate.return_value = response("Hello")
        self.assertEqual(agent.respond("Hi").content, "Hello")
        self.assertNotIn("tools", self.llm.generate.call_args.kwargs)
        self.llm.generate.return_value = response(calls=[call()])
        with self.assertRaises(ToolCallError):
            agent.respond("Use a tool")

    def test_invalid_calls_do_not_execute_any_batch_members(self):
        for invalid, error in (
            (call("b", arguments="{broken"), ToolCallError),
            (call("b", arguments="[]"), ToolCallError),
            (call("b", name="missing"), ToolNotFoundError),
            (call("b", arguments='{"text": 1}'), ToolValidationError),
            (call("a"), ToolCallError),
            ({"id": "b", "type": "other"}, ToolCallError),
        ):
            with self.subTest(invalid=invalid):
                self.llm.generate.return_value = response(calls=[call("a"), invalid])
                with self.assertRaises(error):
                    self.agent.respond("Try")
                self.handler.assert_not_called()
                self.assertEqual(self.agent.history.get_messages(), [])

    def test_tool_failure_and_empty_final_response_preserve_history(self):
        self.llm.generate.return_value = response("First")
        self.agent.respond("Previous")
        before = self.agent.history.get_messages()
        self.handler.side_effect = ValueError("failed")
        self.llm.generate.return_value = response(calls=[call()])
        with self.assertRaises(ToolExecutionError):
            self.agent.respond("Try")
        self.assertEqual(self.agent.history.get_messages(), before)
        self.handler.side_effect = lambda text: text
        self.llm.generate.side_effect = [response(calls=[call()]), response()]
        with self.assertRaises(IncompleteResponseError):
            self.agent.respond("Try again")
        self.assertEqual(self.agent.history.get_messages(), before)

    def test_invalid_round_limits_are_rejected(self):
        for limit in (-1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                BaseAgent(self.config, self.llm, self.registry, max_tool_rounds=limit)


if __name__ == "__main__":
    unittest.main()
