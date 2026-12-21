from collections.abc import Iterable
from pathlib import Path


class PathScope:
    """Resolve tool paths against explicit read and write grants."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        allowed_paths: Iterable[str | Path] = (),
        writable_paths: Iterable[str | Path] = (),
    ) -> None:
        self.root = Path(workspace_root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(f"Workspace is not a directory: {self.root}")
        self.read_dirs, self.read_files = self._grants(allowed_paths, include_root=True)
        self.write_dirs, self.write_files = self._grants(writable_paths)
        for path in (*self.write_dirs, *self.write_files):
            if not self.can_read(path):
                raise PermissionError(f"Writable path is outside read scope: {path}")

    def _grants(
        self, paths: Iterable[str | Path], *, include_root: bool = False
    ) -> tuple[tuple[Path, ...], frozenset[Path]]:
        if isinstance(paths, (str, Path)):
            raise TypeError("Path grants must be an iterable of paths.")
        directories = [self.root] if include_root else []
        files = set()
        for path in paths:
            location = (self.root / Path(path).expanduser()).resolve(strict=True)
            if location.is_dir():
                directories.append(location)
            elif location.is_file():
                files.add(location)
            else:
                raise ValueError(f"Path grant must be a file or directory: {location}")
        return tuple(directories), frozenset(files)

    def can_read(self, resolved: Path) -> bool:
        return resolved in self.read_files or any(
            resolved.is_relative_to(directory) for directory in self.read_dirs
        )

    def resolve(self, path: str, *, write: bool = False) -> Path:
        if not path:
            raise ValueError("Path cannot be empty.")
        target = (self.root / Path(path).expanduser()).resolve()
        if not self.can_read(target):
            raise PermissionError("Path is outside the authorized read locations.")
        if write and target not in self.write_files and not any(
            target.is_relative_to(directory) for directory in self.write_dirs
        ):
            raise PermissionError("Path is outside the authorized write locations.")
        return target

    def display(self, path: Path) -> str:
        """Show workspace paths relative to the workspace."""
        return str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)
