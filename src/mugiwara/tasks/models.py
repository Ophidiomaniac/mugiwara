from dataclasses import dataclass, field
from enum import Enum


class CodingTaskStatus(str, Enum):
    RUNNING = "running"
    AGENT_APPROVAL = "awaiting_agent_approval"
    TEST_APPROVAL = "awaiting_test_approval"
    ROUND_LIMIT = "round_limit"
    PASSED = "passed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass
class CodingTaskResult:
    """An in-memory snapshot of a coding task and its verification results."""

    task: str
    test_path: str
    status: CodingTaskStatus = CodingTaskStatus.RUNNING
    fix_attempts: int = 0
    agent_reports: list[str] = field(default_factory=list)
    test_runs: list[dict] = field(default_factory=list)
    tool_events: list[dict] = field(default_factory=list)
    pending_requests: list[dict] = field(default_factory=list)
    error: str | None = None

    def report(self) -> str:
        """Format a concise report of the current task state."""
        lines = [
            f"Task: {self.task}",
            f"Status: {self.status.value}",
            f"Test target: {self.test_path or 'tests'}",
            f"Correction attempts: {self.fix_attempts}",
        ]
        for index, run in enumerate(self.test_runs, start=1):
            outcome = "passed" if run.get("passed") else "failed"
            lines.append(f"Test run {index}: {outcome} (exit={run.get('exit_code')}, timed_out={run.get('timed_out', False)})")
        edited = dict.fromkeys(
            event["arguments"]["path"] for event in self.tool_events
            if event["name"] == "edit_file" and event["status"] == "success" and "path" in event["arguments"]
        )
        if edited:
            lines.append(f"Edited paths: {', '.join(edited)}")
        if self.agent_reports:
            lines.extend(["Latest agent report", self.agent_reports[-1]])
        if self.error:
            lines.append(f"Details: {self.error}")
        return "\n".join(lines)
