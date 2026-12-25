import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from mugiwara.agents import AgentApprovalRequired, BaseAgent, PendingToolRunError
from mugiwara.llm import LLMClient, LLMResponse
from mugiwara.prompts import AgentPrompt
from mugiwara.tools import (
    Tool, ToolApprovalRequired, ToolPermissionError, ToolRegistry, create_edit_file_tool,
)


def reply(content="", calls=None):
    return LLMResponse(content, None, "tool_calls" if calls else "stop", None, "test", calls)


def call(name, arguments, call_id="a"):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments),
    }}


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.file = self.root / "code.py"
        self.file.write_text("value = 1\n", encoding="utf-8")
        self.registry = ToolRegistry()
        self.registry.register(create_edit_file_tool(self.root, writable_paths=["."]))
        self.llm = Mock(spec=LLMClient)
        self.agent = BaseAgent(AgentPrompt("franky", "engineer", "Codes", "You are Franky."), self.llm, self.registry)
        self.args = {"path": "code.py", "old_text": "value = 1", "new_text": "value = 2"}

    def test_registry_modes_and_explicit_approval(self):
        with self.assertRaises(ToolApprovalRequired):
            self.registry.execute("edit_file", self.args)
        readonly = ToolRegistry(mode="read_only")
        readonly.register(self.registry.get("edit_file"))
        self.assertEqual(readonly.get_schemas(), [])
        with self.assertRaises(ToolPermissionError):
            readonly.execute("edit_file", self.args, approved=True)
        self.registry.execute("edit_file", self.args, approved=True)
        self.assertEqual(self.file.read_text(encoding="utf-8"), "value = 2\n")
        with self.assertRaises(ValueError):
            ToolRegistry(mode="unknown")

    def test_agent_previews_and_waits_for_explicit_approval(self):
        self.llm.generate.side_effect = [reply(calls=[call("edit_file", self.args)]), reply("Done")]
        with self.assertRaises(AgentApprovalRequired) as caught:
            self.agent.respond("Change value")
        self.assertIn("-value = 1", caught.exception.requests[0]["preview"])
        self.assertIn("+value = 2", self.agent.pending_approvals[0]["preview"])
        self.assertEqual(self.file.read_text(encoding="utf-8"), "value = 1\n")
        with self.assertRaises(PendingToolRunError):
            self.agent.resume()
        self.assertTrue(self.agent.has_pending_run)
        self.assertEqual(self.agent.resume(approved=True).content, "Done")
        self.assertEqual(self.file.read_text(encoding="utf-8"), "value = 2\n")
        self.assertEqual(self.agent.tool_history.get_entries()[0]["status"], "success")

    def test_rejection_is_sent_to_model_without_editing(self):
        self.llm.generate.side_effect = [reply(calls=[call("edit_file", self.args)]), reply("Denied")]
        with self.assertRaises(AgentApprovalRequired):
            self.agent.respond("Change")
        self.assertEqual(self.agent.resume(approved=False).content, "Denied")
        self.assertEqual(self.file.read_text(encoding="utf-8"), "value = 1\n")
        self.assertEqual(self.agent.tool_history.get_entries()[0]["status"], "denied")
        self.assertIn("denied", self.llm.generate.call_args.kwargs["messages"][-1]["content"])

    def test_changed_preview_requires_new_approval(self):
        self.llm.generate.side_effect = [reply(calls=[call("edit_file", self.args)]), reply("Done")]
        with self.assertRaises(AgentApprovalRequired):
            self.agent.respond("Change")
        self.file.write_text("# changed\nvalue = 1\n", encoding="utf-8")
        with self.assertRaises(AgentApprovalRequired):
            self.agent.resume(approved=True)
        self.assertIn("# changed", self.agent.pending_approvals[0]["preview"])
        self.assertEqual(self.agent.resume(approved=True).content, "Done")
        self.assertIn("value = 2", self.file.read_text(encoding="utf-8"))

    def test_batch_pauses_before_any_calls_and_authorized_mode_runs(self):
        handler = Mock(return_value="read")
        self.registry.register(Tool("read", "Read.", {}, handler))
        self.llm.generate.side_effect = [
            reply(calls=[call("read", {}, "r"), call("edit_file", self.args, "w")]), reply("Done"),
        ]
        with self.assertRaises(AgentApprovalRequired):
            self.agent.respond("Change")
        handler.assert_not_called()
        self.agent.resume(approved=False)
        handler.assert_called_once_with()
        authorized = ToolRegistry(mode="authorized")
        authorized.register(self.registry.get("edit_file"))
        authorized.execute("edit_file", self.args)
        self.assertIn("value = 2", self.file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
