from collections.abc import Iterable
from pathlib import Path

from .models import Tool


def create_read_file_tool(
    workspace_root: str | Path,
    max_bytes: int = 65536,
    *,
    allowed_paths: Iterable[str | Path] = (),
) -> Tool:
    """Read UTF-8 files in the workspace and explicitly allowed locations."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    root = Path(workspace_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"Workspace is not a directory: {root}")
    if isinstance(allowed_paths, (str, Path)):
        raise TypeError("allowed_paths must be an iterable of paths.")

    allowed_dirs = [root]
    allowed_files = set()
    for path in allowed_paths:
        location = Path(path).expanduser()
        if not location.is_absolute():
            location = root / location
        location = location.resolve(strict=True)
        if location.is_dir():
            allowed_dirs.append(location)
        elif location.is_file():
            allowed_files.add(location)
        else:
            raise ValueError(f"Allowed path must be a file or directory: {location}")
    directories = tuple(allowed_dirs)
    files = frozenset(allowed_files)

    def read_file(path: str) -> str:
        if not path:
            raise ValueError("File path cannot be empty.")
        requested = Path(path).expanduser()
        target = (root / requested).resolve()
        if target not in files and not any(target.is_relative_to(directory) for directory in directories):
            raise PermissionError("File path is outside the authorized locations.")
        if not target.is_file():
            raise FileNotFoundError(f"File not found or not a regular file: {path}")
        with target.open("rb") as file:
            content = file.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise ValueError(f"File exceeds the {max_bytes}-byte limit: {path}")
        return content.decode("utf-8")

    return Tool(
        name="read_file",
        description=(
            "Read a UTF-8 text file from an authorized location. "
            "Use a workspace-relative path or an absolute path."
        ),
        parameters={"path": str},
        handler=read_file,
    )
