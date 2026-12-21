from pathlib import Path

from .models import Tool


def create_read_file_tool(workspace_root: str | Path, max_bytes: int = 65536) -> Tool:
    """Create a UTF-8 file reader restricted to a workspace directory."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    root = Path(workspace_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"Workspace is not a directory: {root}")

    def read_file(path: str) -> str:
        if not path:
            raise ValueError("File path cannot be empty.")
        relative = Path(path)
        if relative.is_absolute():
            raise ValueError("File path must be relative to the workspace.")
        target = (root / relative).resolve()
        if not target.is_relative_to(root):
            raise PermissionError("File path is outside the workspace.")
        if not target.is_file():
            raise FileNotFoundError(f"File not found or not a regular file: {path}")
        with target.open("rb") as file:
            content = file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise ValueError(f"File exceeds the {max_bytes}-byte limit: {path}")
        return content.decode("utf-8")

    return Tool(
        name="read_file",
        description="Read a UTF-8 text file by its path relative to the workspace.",
        parameters={"path": str},
        handler=read_file,
    )
