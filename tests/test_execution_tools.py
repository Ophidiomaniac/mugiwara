import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mugiwara.tools import (
    ToolApprovalRequired, ToolExecutionError, ToolRegistry,
    create_run_command_tool, create_run_tests_tool,
)


class ExecutionToolsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "tests").mkdir()
        (self.root / "tests" / "test_example.py").write_text("", encoding="utf-8")
        self.registry = ToolRegistry()
        self.registry.register(create_run_tests_tool(self.root, timeout=3, max_output_bytes=5))
        self.registry.register(create_run_command_tool(
            self.root, {"version": [sys.executable, "--version"]}, timeout=4,
        ))

    def test_execution_requires_approval(self):
        with patch("mugiwara.tools.execution.subprocess.run") as run:
            for name, args in (("run_tests", {"test_path": ""}), ("run_command", {"command": "version"})):
                with self.subTest(name=name), self.assertRaises(ToolApprovalRequired):
                    self.registry.execute(name, args)
            run.assert_not_called()

    def test_tests_use_unittest_without_a_shell_and_bound_output(self):
        def fake_run(argv, **kwargs):
            self.assertEqual(argv, [sys.executable, "-m", "unittest", "discover", "-s", str(self.root / "tests"), "-p", "test_example.py"])
            self.assertFalse(kwargs["shell"])
            self.assertEqual(kwargs["cwd"], self.root)
            self.assertEqual(kwargs["timeout"], 3)
            kwargs["stdout"].write(b"abcdef")
            kwargs["stderr"].write(b"fail")
            return subprocess.CompletedProcess(argv, 1)

        with patch("mugiwara.tools.execution.subprocess.run", side_effect=fake_run):
            result = self.registry.execute("run_tests", {"test_path": "tests/test_example.py"}, approved=True)
        self.assertEqual(result["exit_code"], 1)
        self.assertFalse(result["passed"])
        self.assertEqual(result["stdout"], "abcde")
        self.assertTrue(result["stdout_truncated"])
        self.assertEqual(result["stderr"], "fail")

    def test_default_discovery_and_timeout(self):
        def timeout(argv, **kwargs):
            self.assertEqual(argv[-2:], ["-s", str(self.root / "tests")])
            raise subprocess.TimeoutExpired(argv, 3)

        with patch("mugiwara.tools.execution.subprocess.run", side_effect=timeout):
            result = self.registry.execute("run_tests", {"test_path": ""}, approved=True)
        self.assertTrue(result["timed_out"])
        self.assertIsNone(result["exit_code"])
        self.assertFalse(result["passed"])

    def test_command_is_selected_from_fixed_allowlist(self):
        with patch("mugiwara.tools.execution.subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as run:
            result = self.registry.execute("run_command", {"command": "version"}, approved=True)
            self.assertEqual(run.call_args.args[0], [sys.executable, "--version"])
            self.assertFalse(run.call_args.kwargs["shell"])
            self.assertTrue(result["passed"])
            with self.assertRaises(ToolExecutionError):
                self.registry.execute("run_command", {"command": "version; other"}, approved=True)
            self.assertEqual(run.call_count, 1)

    def test_test_paths_cannot_escape_workspace(self):
        with patch("mugiwara.tools.execution.subprocess.run") as run:
            with self.assertRaises(ToolExecutionError):
                self.registry.execute("run_tests", {"test_path": "../outside.py"}, approved=True)
            run.assert_not_called()

    def test_invalid_configuration_is_rejected(self):
        for commands in ({}, {"bad": "echo hi"}, {"bad": []}):
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                create_run_command_tool(self.root, commands)
        for timeout in (0, -1, True, float("inf")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                create_run_tests_tool(self.root, timeout=timeout)

    def test_previews_do_not_execute_commands(self):
        with patch("mugiwara.tools.execution.subprocess.run") as run:
            self.assertIn("--version", self.registry.preview("run_command", {"command": "version"}))
            self.assertIn("unittest", self.registry.preview("run_tests", {"test_path": ""}))
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
