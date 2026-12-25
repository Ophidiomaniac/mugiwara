import json
import unittest
from unittest.mock import Mock

from mugiwara.agents import BaseAgent
from mugiwara.llm import LLMClient, LLMResponse
from mugiwara.prompts import AgentPrompt
from mugiwara.tasks import CodingTaskRunner, CodingTaskStateError, CodingTaskStatus
from mugiwara.tools import Tool, ToolRegistry


def reply(content="Done", calls=None):
    return LLMResponse(content, None, "tool_calls" if calls else "stop", None, "test", calls)


def call(name, arguments, call_id="a"):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments),
    }}


def make_test_result(passed, count=1):
    return {
        "passed": passed, "exit_code": 0 if passed else 1, "timed_out": False,
        "stdout": "", "stderr": f"Ran {count} tests in 0.01s\n" + ("OK" if passed else "FAILED"),
    }


class CodingTaskRunnerTests(unittest.TestCase):
    def make_runner(self, *, mode="authorized", results=None, max_fix_attempts=2, rounds=5):
        self.llm = Mock(spec=LLMClient)
        self.edit = Mock(return_value={"path": "src/code.py", "replacements": 1})
        self.tests = Mock(side_effect=results or [make_test_result(True)])
        registry = ToolRegistry(mode=mode)
        registry.register(Tool("edit_file", "Edit.", {"path": str}, self.edit, effect="write"))
        registry.register(Tool("run_tests", "Test.", {"test_path": str}, self.tests, effect="execute"))
        self.agent = BaseAgent(
            AgentPrompt("franky", "engineer", "Codes", "You are Franky."),
            self.llm, registry, max_tool_rounds=rounds,
        )
        return CodingTaskRunner(self.agent, max_fix_attempts=max_fix_attempts)

    def test_passing_task_reports_tests_and_edits(self):
        runner = self.make_runner()
        self.llm.generate.side_effect = [reply("", [call("edit_file", {"path": "src/code.py"})]), reply("Edited")]
        result = runner.start("Fix code", test_path="tests/test_code.py")
        self.assertEqual(result.status, CodingTaskStatus.PASSED)
        self.assertEqual(result.fix_attempts, 0)
        self.tests.assert_called_once_with(test_path="tests/test_code.py")
        self.assertIn("src/code.py", result.report())
        self.assertEqual(len(result.tool_events), 1)
        result.test_runs.clear()
        self.assertEqual(len(runner.result.test_runs), 1)

    def test_failed_tests_feed_back_into_bounded_correction(self):
        runner = self.make_runner(results=[make_test_result(False), make_test_result(True)])
        self.llm.generate.side_effect = [reply("Initial"), reply("Fixed")]
        result = runner.start("Fix balance")
        self.assertEqual(result.status, CodingTaskStatus.PASSED)
        self.assertEqual(result.fix_attempts, 1)
        self.assertEqual(len(result.test_runs), 2)
        self.assertIn("FAILED", self.llm.generate.call_args.kwargs["messages"][-1]["content"])
        self.assertEqual(result.agent_reports, ["Initial", "Fixed"])

    def test_correction_limit_stops_after_initial_and_allowed_attempts(self):
        runner = self.make_runner(results=[make_test_result(False), make_test_result(False)], max_fix_attempts=1)
        self.llm.generate.side_effect = [reply("Initial"), reply("Attempt")]
        result = runner.start("Fix")
        self.assertEqual(result.status, CodingTaskStatus.FAILED)
        self.assertEqual(result.fix_attempts, 1)
        self.assertEqual(self.tests.call_count, 2)

    def test_agent_and_test_approvals_are_separate(self):
        runner = self.make_runner(mode="approval_required")
        self.llm.generate.side_effect = [reply("", [call("edit_file", {"path": "src/code.py"})]), reply("Edited")]
        result = runner.start("Fix")
        self.assertEqual(result.status, CodingTaskStatus.AGENT_APPROVAL)
        self.edit.assert_not_called()
        with self.assertRaises(CodingTaskStateError):
            runner.resume()
        result = runner.resume(approved=True)
        self.assertEqual(result.status, CodingTaskStatus.TEST_APPROVAL)
        self.edit.assert_called_once()
        self.tests.assert_not_called()
        self.assertEqual(result.pending_requests[0]["name"], "run_tests")
        result = runner.resume(approved=True)
        self.assertEqual(result.status, CodingTaskStatus.PASSED)
        self.tests.assert_called_once()

    def test_denied_tests_cancel_without_correction(self):
        runner = self.make_runner(mode="approval_required")
        self.llm.generate.return_value = reply("Done")
        self.assertEqual(runner.start("Fix").status, CodingTaskStatus.TEST_APPROVAL)
        result = runner.resume(approved=False)
        self.assertEqual(result.status, CodingTaskStatus.CANCELLED)
        self.tests.assert_not_called()
        self.assertEqual(result.fix_attempts, 0)

    def test_round_limit_can_resume_without_repeating_edits(self):
        runner = self.make_runner(rounds=1)
        self.llm.generate.side_effect = [
            reply("", [call("edit_file", {"path": "a.py"}, "a")]),
            reply("", [call("edit_file", {"path": "b.py"}, "b")]), reply("Done"),
        ]
        self.assertEqual(runner.start("Fix").status, CodingTaskStatus.ROUND_LIMIT)
        self.assertEqual(self.edit.call_count, 1)
        result = runner.resume(max_tool_rounds=2)
        self.assertEqual(result.status, CodingTaskStatus.PASSED)
        self.assertEqual(self.edit.call_count, 2)

    def test_zero_discovered_tests_is_not_a_pass(self):
        runner = self.make_runner(results=[make_test_result(True, count=0)])
        self.llm.generate.return_value = reply("Done")
        result = runner.start("Fix")
        self.assertEqual(result.status, CodingTaskStatus.ERROR)
        self.assertIn("nonzero unittest summary", result.error)

    def test_cancel_and_invalid_transitions(self):
        runner = self.make_runner(mode="approval_required")
        self.llm.generate.return_value = reply("Done")
        runner.start("Fix")
        with self.assertRaises(CodingTaskStateError):
            runner.start("Another")
        self.assertEqual(runner.cancel().status, CodingTaskStatus.CANCELLED)
        with self.assertRaises(CodingTaskStateError):
            runner.resume(approved=True)

    def test_agent_failure_is_reported_and_does_not_run_tests(self):
        runner = self.make_runner()
        self.llm.generate.side_effect = RuntimeError("offline")
        result = runner.start("Fix")
        self.assertEqual(result.status, CodingTaskStatus.ERROR)
        self.assertIn("offline", result.error)
        self.tests.assert_not_called()

    def test_invalid_configuration_is_rejected(self):
        runner = self.make_runner(mode="read_only")
        with self.assertRaises(Exception):
            runner.start("Fix")
        with self.assertRaises(ValueError):
            CodingTaskRunner(self.agent, max_fix_attempts=-1)


if __name__ == "__main__":
    unittest.main()
