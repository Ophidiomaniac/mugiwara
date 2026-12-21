from collections.abc import Mapping

from .errors import ToolError, ToolExecutionError, ToolNotFoundError, ToolValidationError
from .models import Tool


class ToolRegistry:
    """Register and execute local tools by name."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not isinstance(tool, Tool):
            raise ToolValidationError("Expected a Tool definition.")
        if tool.name in self._tools:
            raise ToolValidationError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get_schemas(self) -> list[dict]:
        """Return function schemas for the registered tools."""
        return [tool.to_openai_tool() for tool in self._tools.values()]

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as error:
            raise ToolNotFoundError(f"Tool '{name}' is not registered.") from error

    def execute(self, name: str, arguments: Mapping[str, object]) -> object:
        tool = self.get(name)
        tool.validate_arguments(arguments)
        try:
            return tool.handler(**arguments)
        except ToolError:
            raise
        except Exception as error:
            raise ToolExecutionError(f"Tool '{name}' failed: {error}") from error
