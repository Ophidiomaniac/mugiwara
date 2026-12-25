class ToolError(Exception):
    """Base error for local tools."""


class ToolValidationError(ToolError):
    """A tool definition or its arguments are invalid."""


class ToolNotFoundError(ToolError):
    """The requested tool is not registered."""


class ToolExecutionError(ToolError):
    """A registered tool could not complete its operation."""


class ToolPermissionError(ToolError):
    """The current tool policy prohibits the operation."""


class ToolApprovalRequired(ToolPermissionError):
    """The operation needs explicit approval before execution."""
