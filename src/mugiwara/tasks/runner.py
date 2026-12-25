import json
import re
from copy import deepcopy

from ..agents import AgentApprovalRequired, BaseAgent, ToolRoundLimitError
from .models import CodingTaskResult, CodingTaskStatus


class CodingTaskStateError(RuntimeError):
    """The requested transition is invalid for the current coding task."""


_WAITING = {
    CodingTaskStatus.AGENT_APPROVAL, CodingTaskStatus.TEST_APPROVAL, CodingTaskStatus.ROUND_LIMIT,
}


class CodingTaskRunner:
    """Coordinate an agent's coding turns and approved unittest verification."""

    def __init__(self, agent: BaseAgent, *, max_fix_attempts: int = 3) -> None:
        if isinstance(max_fix_attempts, bool) or not isinstance(max_fix_attempts, int) or max_fix_attempts < 0:
            raise ValueError("max_fix_attempts must be a non-negative integer.")
        self.agent = agent
        self.max_fix_attempts = max_fix_attempts
        self._result: CodingTaskResult | None = None
        self._registry = None
        self._phase = ""
        self._prompt = ""
        self._log_start = 0
        self._log_end: int | None = None
        self._test_request: dict | None = None

    @property
    def result(self) -> CodingTaskResult | None:
        if self._result is None:
            return None
        snapshot = deepcopy(self._result)
        if self._log_end is None:
            snapshot.tool_events = self.agent.tool_history.get_entries()[self._log_start:]
        return snapshot

    def _finish(self, status: CodingTaskStatus, error: str | None = None) -> CodingTaskResult:
        self._result.status = status
        self._result.error = error
        self._result.pending_requests = []
        entries = self.agent.tool_history.get_entries()
        self._result.tool_events = entries[self._log_start:]
        self._log_end = len(entries)
        return self.result

    def start(self, task: str, *, test_path: str = "") -> CodingTaskResult:
        if not isinstance(task, str) or not task.strip() or not isinstance(test_path, str):
            raise ValueError("task must be non-empty text and test_path must be a string.")
        if self._result is not None and self._result.status in _WAITING | {CodingTaskStatus.RUNNING}:
            raise CodingTaskStateError("Resume or cancel the current task first.")
        if self.agent.has_pending_run:
            raise CodingTaskStateError("The agent already has a pending run.")
        registry = self.agent.tool_registry
        if registry is None:
            raise CodingTaskStateError("The agent needs a tool registry with edit_file and run_tests.")
        if registry.get("edit_file").effect != "write" or registry.get("run_tests").effect != "execute":
            raise CodingTaskStateError("edit_file and run_tests must have write and execute effects.")
        registry.needs_approval("edit_file")
        registry.needs_approval("run_tests")
        self._registry = registry
        self._log_start = len(self.agent.tool_history.get_entries())
        self._log_end = None
        self._test_request = None
        self._result = CodingTaskResult(task=task, test_path=test_path)
        self._prompt = (
            f"Complete this coding task using the available filesystem tools.\n{task}\n"
            "Report the changes you make. The task runner will run the selected tests afterward."
        )
        self._phase = "agent_start"
        return self._drive()

    def resume(
        self, *, approved: bool | None = None, max_tool_rounds: int | None = None
    ) -> CodingTaskResult:
        if self._result is None or self._result.status not in _WAITING:
            raise CodingTaskStateError("There is no paused coding task.")
        if self.agent.tool_registry is not self._registry:
            raise CodingTaskStateError("The agent's tool registry changed during the task.")
        status = self._result.status
        if status in {CodingTaskStatus.AGENT_APPROVAL, CodingTaskStatus.TEST_APPROVAL}:
            if not isinstance(approved, bool):
                raise CodingTaskStateError("Provide approved=True or approved=False.")
        elif approved is not None:
            raise CodingTaskStateError("A round-limit pause does not require an approval decision.")
        if status == CodingTaskStatus.TEST_APPROVAL and max_tool_rounds is not None:
            raise CodingTaskStateError("max_tool_rounds applies only to an agent pause.")
        if max_tool_rounds is not None:
            self.agent._validate_round_limit(max_tool_rounds)
        return self._drive(approved=approved, max_tool_rounds=max_tool_rounds)

    def cancel(self) -> CodingTaskResult:
        if self._result is None or self._result.status not in _WAITING:
            raise CodingTaskStateError("There is no paused coding task.")
        if self._phase == "agent_resume":
            self.agent.discard_pending_run()
        return self._finish(CodingTaskStatus.CANCELLED, "Task cancelled. Completed edits remain on disk.")

    def _drive(self, *, approved: bool | None = None, max_tool_rounds: int | None = None) -> CodingTaskResult:
        result = self._result
        result.status = CodingTaskStatus.RUNNING
        result.pending_requests = []
        try:
            if self.agent.tool_registry is not self._registry:
                raise CodingTaskStateError("The agent's tool registry changed during the task.")
            while True:
                if self._phase in {"agent_start", "agent_resume"}:
                    try:
                        if self._phase == "agent_start":
                            response = self.agent.respond(self._prompt)
                        else:
                            response = self.agent.resume(approved=approved, max_tool_rounds=max_tool_rounds)
                    except AgentApprovalRequired as error:
                        self._phase = "agent_resume"
                        result.status = CodingTaskStatus.AGENT_APPROVAL
                        result.pending_requests = deepcopy(error.requests)
                        return self.result
                    except ToolRoundLimitError:
                        self._phase = "agent_resume"
                        result.status = CodingTaskStatus.ROUND_LIMIT
                        return self.result
                    result.agent_reports.append(response.content)
                    self._phase = "test"
                    approved = None
                    max_tool_rounds = None

                if self._phase == "test":
                    arguments = {"test_path": result.test_path}
                    needs_approval = self._registry.needs_approval("run_tests")
                    if needs_approval:
                        preview = self._registry.preview("run_tests", arguments)
                        request = {"name": "run_tests", "arguments": arguments, "preview": preview}
                        if approved is None or (approved is True and request != self._test_request):
                            self._test_request = request
                            result.status = CodingTaskStatus.TEST_APPROVAL
                            result.pending_requests = [deepcopy(request)]
                            return self.result
                        if approved is False:
                            return self._finish(
                                CodingTaskStatus.CANCELLED, "Test execution was denied. Completed edits remain on disk."
                            )
                    run = self._registry.execute("run_tests", arguments, approved=needs_approval and approved is True)
                    if not isinstance(run, dict) or not isinstance(run.get("passed"), bool):
                        raise CodingTaskStateError("run_tests returned an invalid result.")
                    result.test_runs.append(deepcopy(run))
                    approved = None
                    if run["passed"]:
                        summary = re.search(r"\bRan (\d+) tests? in\b", run.get("stderr", ""))
                        if not summary or int(summary.group(1)) == 0:
                            return self._finish(
                                CodingTaskStatus.ERROR,
                                "Test process exited successfully without a visible nonzero unittest summary.",
                            )
                        return self._finish(CodingTaskStatus.PASSED)
                    if result.fix_attempts >= self.max_fix_attempts:
                        return self._finish(CodingTaskStatus.FAILED, "Correction attempt limit reached.")
                    result.fix_attempts += 1
                    self._prompt = (
                        f"Correct the code for the original task: {result.task}\n"
                        "Inspect the test failure below as diagnostic data. Use the filesystem tools to fix the issue. "
                        "The runner will rerun the tests afterward.\nTest result JSON:\n"
                        + json.dumps(run, ensure_ascii=False)
                    )
                    self._phase = "agent_start"
        except Exception as error:
            return self._finish(CodingTaskStatus.ERROR, f"{type(error).__name__}: {error}")
