import unittest
from copy import deepcopy
from unittest.mock import Mock

from mugiwara.agents import BaseAgent, PendingToolRunError, ToolRoundLimitError
from mugiwara.llm import LLMClient, LLMResponse
from mugiwara.prompts import AgentPrompt
from mugiwara.tools import Tool, ToolExecutionError, ToolRegistry


def reply(content="", call_id=None, text="hello"):
    calls = None if call_id is None else [{
        "id": call_id, "type": "function",
        "function": {"name": "echo", "arguments": '{"text": "' + text + '"}'},
    }]
    return LLMResponse(
        content=content, reasoning_content=None,
        finish_reason="tool_calls" if calls else "stop",
        usage=None, model="test", tool_calls=calls,
    )


class ToolContinuationTests(unittest.TestCase):
    def setUp(self):
        self.llm = Mock(spec=LLMClient)
        self.handler = Mock(side_effect=lambda text: text.upper())
        self.registry = ToolRegistry()
        self.registry.register(Tool("echo", "Uppercase text.", {"text": str}, self.handler))
        self.agent = BaseAgent(
            AgentPrompt("franky", "engineer", "Writes code", "You are Franky."),
            self.llm, self.registry, max_tool_rounds=1,
        )

    def test_resume_executes_pending_call_without_replaying_completed_calls(self):
        requests = []
        replies = iter([reply(call_id="a", text="first"), reply(call_id="b", text="second"), reply("Done")])

        def generate(**kwargs):
            requests.append(deepcopy(kwargs["messages"]))
            return next(replies)

        self.llm.generate.side_effect = generate
        with self.assertRaises(ToolRoundLimitError):
            self.agent.respond("Run twice")
        self.assertTrue(self.agent.has_pending_run)
        self.assertEqual(self.handler.call_count, 1)
        self.assertEqual(self.agent.history.get_messages(), [])
        self.assertEqual(self.agent.resume().content, "Done")
        self.assertFalse(self.agent.has_pending_run)
        self.assertEqual([c.kwargs["text"] for c in self.handler.call_args_list], ["first", "second"])
        self.assertEqual([e["call_id"] for e in self.agent.tool_history.get_entries()], ["a", "b"])
        self.assertEqual([m["tool_call_id"] for m in requests[-1] if m["role"] == "tool"], ["a", "b"])
        self.assertEqual(self.agent.history.get_messages()[-1]["content"], "Done")

    def test_log_records_success_and_failure_and_returns_copies(self):
        self.llm.generate.side_effect = [reply(call_id="a"), reply("Done")]
        self.agent.respond("First")
        entries = self.agent.tool_history.get_entries()
        self.assertEqual(entries[0]["status"], "success")
        self.assertEqual(entries[0]["name"], "echo")
        self.assertGreaterEqual(entries[0]["duration_seconds"], 0)
        entries[0]["arguments"]["text"] = "changed"
        self.assertEqual(self.agent.tool_history.get_entries()[0]["arguments"]["text"], "hello")

        self.handler.side_effect = ValueError("failed")
        self.llm.generate.side_effect = [reply(call_id="b")]
        with self.assertRaises(ToolExecutionError):
            self.agent.respond("Second")
        failed = self.agent.tool_history.get_entries()[-1]
        self.assertEqual(failed["status"], "error")
        self.assertIn("failed", failed["error"])

    def test_pending_run_requires_explicit_resume_or_discard(self):
        self.llm.generate.return_value = reply(call_id="a")
        with self.assertRaises(ToolRoundLimitError):
            self.agent.respond("Start")
        with self.assertRaises(PendingToolRunError):
            self.agent.respond("Different task")
        with self.assertRaises(ValueError):
            self.agent.resume(max_tool_rounds=-1)
        self.assertTrue(self.agent.has_pending_run)
        self.agent.discard_pending_run()
        self.assertFalse(self.agent.has_pending_run)
        with self.assertRaises(PendingToolRunError):
            self.agent.resume()
        self.assertEqual(self.handler.call_count, 1)

    def test_zero_limit_pauses_before_execution_and_can_resume_with_override(self):
        self.agent.max_tool_rounds = 0
        self.llm.generate.side_effect = [reply(call_id="a"), reply("Done")]
        with self.assertRaises(ToolRoundLimitError):
            self.agent.respond("Start")
        self.handler.assert_not_called()
        self.assertEqual(self.agent.resume(max_tool_rounds=1).content, "Done")
        self.handler.assert_called_once_with(text="hello")

    def test_clear_history_discards_pending_but_preserves_tool_log(self):
        self.llm.generate.side_effect = [reply(call_id="a"), reply(call_id="b")]
        with self.assertRaises(ToolRoundLimitError):
            self.agent.respond("Start")
        self.agent.clear_history()
        self.assertFalse(self.agent.has_pending_run)
        self.assertEqual(len(self.agent.tool_history.get_entries()), 1)
        self.agent.tool_history.clear()
        self.assertEqual(self.agent.tool_history.get_entries(), [])


if __name__ == "__main__":
    unittest.main()
