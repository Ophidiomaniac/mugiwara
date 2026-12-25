import os
import stat
import tempfile
from collections.abc import Iterable
from difflib import unified_diff
from pathlib import Path

from .models import Tool
from .paths import PathScope


def _positive_limit(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _read_text(target: Path, max_bytes: int) -> str:
    if not target.is_file():
        raise FileNotFoundError(f"File not found or not a regular file: {target}")
    with target.open("rb") as file:
        content = file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError(f"File exceeds the {max_bytes}-byte limit: {target}")
    return content.decode("utf-8")


def create_read_file_tool(
    workspace_root: str | Path,
    max_bytes: int = 65536,
    *,
    allowed_paths: Iterable[str | Path] = (),
) -> Tool:
    """Create a UTF-8 file reader for authorized locations."""
    _positive_limit(max_bytes, "max_bytes")
    scope = PathScope(workspace_root, allowed_paths=allowed_paths)

    def read_file(path: str) -> str:
        return _read_text(scope.resolve(path), max_bytes)

    return Tool(
        name="read_file",
        description=(
            "Read a UTF-8 text file from an authorized location. "
            "Use a workspace-relative path or an absolute path."
        ),
        parameters={"path": str},
        handler=read_file,
    )


def create_list_directory_tool(
    workspace_root: str | Path,
    *,
    allowed_paths: Iterable[str | Path] = (),
    max_entries: int = 200,
) -> Tool:
    """List authorized entries in one directory."""
    _positive_limit(max_entries, "max_entries")
    scope = PathScope(workspace_root, allowed_paths=allowed_paths)

    def list_directory(path: str) -> dict:
        directory = scope.resolve(path)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        entries = []
        for entry in sorted(directory.iterdir(), key=lambda item: item.name):
            try:
                target = scope.resolve(str(entry))
            except (OSError, RuntimeError):
                continue
            if entry.is_symlink():
                kind = "symlink"
            elif target.is_dir():
                kind = "directory"
            elif target.is_file():
                kind = "file"
            else:
                continue
            entries.append({"name": entry.name, "type": kind})
        return {"entries": entries[:max_entries], "truncated": len(entries) > max_entries}

    return Tool(
        name="list_directory",
        description="List files and directories in an authorized location.",
        parameters={"path": str},
        handler=list_directory,
    )


def create_search_files_tool(
    workspace_root: str | Path,
    *,
    allowed_paths: Iterable[str | Path] = (),
    max_matches: int = 100,
    max_files: int = 5000,
    max_file_bytes: int = 1048576,
) -> Tool:
    """Search UTF-8 files for a literal, case-sensitive string."""
    for name, value in (
        ("max_matches", max_matches), ("max_files", max_files),
        ("max_file_bytes", max_file_bytes),
    ):
        _positive_limit(value, name)
    scope = PathScope(workspace_root, allowed_paths=allowed_paths)
    excluded_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules"}

    def search_files(path: str, query: str) -> dict:
        if not query:
            raise ValueError("Search query cannot be empty.")
        directory = scope.resolve(path)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        matches = []
        visited = searched = skipped = 0
        truncated = False
        for current, dirs, names in os.walk(directory, followlinks=False):
            dirs[:] = sorted(
                name for name in dirs
                if name not in excluded_dirs and not (Path(current) / name).is_symlink()
            )
            for name in sorted(names):
                candidate = Path(current) / name
                if candidate.is_symlink():
                    continue
                if visited >= max_files:
                    truncated = True
                    break
                visited += 1
                try:
                    target = scope.resolve(str(candidate))
                    text = _read_text(target, max_file_bytes)
                except (OSError, ValueError, UnicodeError):
                    skipped += 1
                    continue
                searched += 1
                for number, line in enumerate(text.splitlines(), start=1):
                    if query in line:
                        matches.append({
                            "path": scope.display(target), "line": number,
                            "text": line[:500], "line_truncated": len(line) > 500,
                        })
                        if len(matches) >= max_matches:
                            truncated = True
                            break
                if truncated:
                    break
            if truncated:
                break
        return {
            "matches": matches, "files_searched": searched,
            "skipped_files": skipped, "truncated": truncated,
        }

    return Tool(
        name="search_files",
        description="Search authorized directories for a literal, case-sensitive text query.",
        parameters={"path": str, "query": str},
        handler=search_files,
    )


def create_edit_file_tool(
    workspace_root: str | Path,
    *,
    allowed_paths: Iterable[str | Path] = (),
    writable_paths: Iterable[str | Path] = (),
    max_bytes: int = 1048576,
) -> Tool:
    """Replace one unique text occurrence in an explicitly writable file."""
    _positive_limit(max_bytes, "max_bytes")
    scope = PathScope(workspace_root, allowed_paths=allowed_paths, writable_paths=writable_paths)

    def prepare_edit(path: str, old_text: str, new_text: str) -> tuple[Path, str, str]:
        target = scope.resolve(path, write=True)
        if not old_text:
            raise ValueError("old_text cannot be empty.")
        if old_text == new_text:
            raise ValueError("Replacement must differ from old_text.")
        original = _read_text(target, max_bytes)
        index = original.find(old_text)
        if index < 0:
            raise ValueError("old_text was not found.")
        if original.find(old_text, index + 1) >= 0:
            raise ValueError("old_text must match exactly once.")
        updated = original[:index] + new_text + original[index + len(old_text):]
        if len(updated.encode("utf-8")) > max_bytes:
            raise ValueError(f"Edited file exceeds the {max_bytes}-byte limit.")
        return target, original, updated

    def preview_edit(path: str, old_text: str, new_text: str) -> str:
        target, original, updated = prepare_edit(path, old_text, new_text)
        label = scope.display(target)
        return "".join(unified_diff(
            original.splitlines(keepends=True), updated.splitlines(keepends=True),
            fromfile=label, tofile=label,
        ))

    def edit_file(path: str, old_text: str, new_text: str) -> dict:
        target, _, updated = prepare_edit(path, old_text, new_text)
        mode = stat.S_IMODE(target.stat().st_mode)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as file:
                temp_path = Path(file.name)
                file.write(updated.encode("utf-8"))
            os.chmod(temp_path, mode)
            os.replace(temp_path, target)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        return {"path": scope.display(target), "replacements": 1}

    return Tool(
        name="edit_file",
        description="Replace one unique exact text occurrence in an explicitly writable UTF-8 file.",
        parameters={"path": str, "old_text": str, "new_text": str},
        handler=edit_file,
        effect="write",
        preview_handler=preview_edit,
    )
