import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .errors import ToolValidationError


_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}
_NAME = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


@dataclass(frozen=True)
class Tool:
    """A local callable with required, scalar arguments."""

    name: str
    description: str
    parameters: Mapping[str, type]
    handler: Callable[..., object] = field(repr=False, compare=False)
    effect: str = "read"
    preview_handler: Callable[..., str] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name):
            raise ToolValidationError("Tool name must be an identifier.")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ToolValidationError("Tool description must be a non-empty string.")
        if not callable(self.handler) or not isinstance(self.parameters, Mapping):
            raise ToolValidationError("Tool requires a callable and parameter mapping.")
        if self.effect not in {"read", "write", "execute"}:
            raise ToolValidationError("Tool effect must be read, write, or execute.")
        if self.preview_handler is not None and not callable(self.preview_handler):
            raise ToolValidationError("Tool preview handler must be callable.")
        parameters = dict(self.parameters)
        for name, value_type in parameters.items():
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                raise ToolValidationError(f"Invalid parameter name: {name!r}.")
            if value_type not in (str, int, float, bool):
                raise ToolValidationError(f"Unsupported type for parameter '{name}'.")
        object.__setattr__(self, "parameters", MappingProxyType(parameters))

    def to_openai_tool(self) -> dict:
        """Return a function definition suitable for an LLM tools request."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        name: {"type": _JSON_TYPES[value_type]}
                        for name, value_type in self.parameters.items()
                    },
                    "required": list(self.parameters),
                    "additionalProperties": False,
                },
            },
        }

    def validate_arguments(self, arguments: Mapping[str, object]) -> None:
        if not isinstance(arguments, Mapping):
            raise ToolValidationError("Tool arguments must be a mapping.")
        missing = self.parameters.keys() - arguments.keys()
        unexpected = arguments.keys() - self.parameters.keys()
        if missing or unexpected:
            raise ToolValidationError(
                f"Invalid arguments for '{self.name}'. "
                f"Missing: {sorted(missing)}; unexpected: {sorted(unexpected, key=str)}."
            )
        for name, value_type in self.parameters.items():
            if type(arguments[name]) is not value_type:
                raise ToolValidationError(f"'{name}' must be of type {value_type.__name__}.")
