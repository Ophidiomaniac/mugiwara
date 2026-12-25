from collections.abc import Mapping

from .errors import (
    ToolApprovalRequired, ToolError, ToolExecutionError, ToolNotFoundError,
    ToolPermissionError, ToolValidationError,
)
from .models import Tool


class ToolRegistry:
    """Register and execute local tools by name."""

    def __init__(self, mode: str = "approval_required") -> None:
        if mode not in {"read_only", "approval_required", "authorized"}:
            raise ValueError("Unknown tool permission mode.")
        self._mode = mode
        self._tools: dict[str, Tool] = {}

    @property
    def mode(self) -> str:
        return self._mode

    def register(self, tool: Tool) -> None:
        if not isinstance(tool, Tool):
            raise ToolValidationError("Expected a Tool definition.")
        if tool.name in self._tools:
            raise ToolValidationError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get_schemas(self) -> list[dict]:
        """Return schemas for tools available under the current policy."""
        return [
            tool.to_openai_tool() for tool in self._tools.values()
            if self.mode != "read_only" or tool.effect == "read"
        ]

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as error:
            raise ToolNotFoundError(f"Tool '{name}' is not registered.") from error

    def needs_approval(self, name: str) -> bool:
        tool = self.get(name)
        if tool.effect != "read" and self.mode == "read_only":
            raise ToolPermissionError(f"Tool '{name}' is disabled in read-only mode.")
        return tool.effect != "read" and self.mode == "approval_required"

    def preview(self, name: str, arguments: Mapping[str, object]) -> str:
        tool = self.get(name)
        tool.validate_arguments(arguments)
        try:
            return tool.preview_handler(**arguments) if tool.preview_handler else f"{name}({dict(arguments)!r})"
        except ToolError:
            raise
        except Exception as error:
            raise ToolExecutionError(f"Could not preview '{name}': {error}") from error

    def execute(
        self, name: str, arguments: Mapping[str, object], *, approved: bool = False
    ) -> object:
        tool = self.get(name)
        tool.validate_arguments(arguments)
        if self.needs_approval(name) and approved is not True:
            raise ToolApprovalRequired(f"Tool '{name}' requires explicit approval.")
        try:
            return tool.handler(**arguments)
        except ToolError:
            raise
        except Exception as error:
            raise ToolExecutionError(f"Tool '{name}' failed: {error}") from error
