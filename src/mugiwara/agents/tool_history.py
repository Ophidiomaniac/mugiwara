from copy import deepcopy
from datetime import datetime, timezone


class ToolExecutionHistory:
    """Keep tool execution metadata in memory for inspection."""

    def __init__(self) -> None:
        self._entries: list[dict] = []

    def record(
        self,
        *,
        call_id: str,
        name: str,
        arguments: dict,
        status: str,
        duration_seconds: float,
        error: str | None = None,
    ) -> None:
        self._entries.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "call_id": call_id,
            "name": name,
            "arguments": deepcopy(arguments),
            "status": status,
            "duration_seconds": duration_seconds,
            "error": error,
        })

    def get_entries(self) -> list[dict]:
        """Return a copy of the recorded executions."""
        return deepcopy(self._entries)

    def clear(self) -> None:
        self._entries.clear()
