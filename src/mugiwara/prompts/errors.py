# ---------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------

class PromptError(Exception):
    """Base exception for prompt configuration errors."""


class PromptFileError(PromptError):
    """Raised when a prompt file cannot be loaded or parsed."""


class PromptValidationError(PromptError):
    """Raised when a prompt configuration is invalid."""


class PromptNotFoundError(PromptError):
    """Raised when an agent or template does not exist."""


class TemplateRenderError(PromptError):
    """Raised when a template cannot be rendered."""
