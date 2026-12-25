import math
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter

from .models import Tool
from .paths import PathScope


def _limits(timeout: float, max_output_bytes: int) -> None:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number.")
    if isinstance(max_output_bytes, bool) or not isinstance(max_output_bytes, int) or max_output_bytes <= 0:
        raise ValueError("max_output_bytes must be a positive integer.")


def _run(argv: Sequence[str], root: Path, timeout: float, max_output_bytes: int) -> dict:
    started = perf_counter()
    timed_out = False
    exit_code = None
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            result = subprocess.run(
                list(argv), cwd=root, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                timeout=timeout, shell=False, check=False,
            )
            exit_code = result.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
        duration = perf_counter() - started

        def read_output(file) -> tuple[str, bool]:
            file.seek(0)
            data = file.read(max_output_bytes + 1)
            return data[:max_output_bytes].decode("utf-8", errors="replace"), len(data) > max_output_bytes

        out, out_truncated = read_output(stdout)
        err, err_truncated = read_output(stderr)
    return {
        "exit_code": exit_code, "passed": exit_code == 0 and not timed_out,
        "timed_out": timed_out, "duration_seconds": duration,
        "stdout": out, "stderr": err,
        "stdout_truncated": out_truncated, "stderr_truncated": err_truncated,
    }


def create_run_tests_tool(
    workspace_root: str | Path, *, timeout: float = 120, max_output_bytes: int = 65536
) -> Tool:
    """Run unittest discovery in the workspace or for one test file."""
    _limits(timeout, max_output_bytes)
    scope = PathScope(workspace_root)

    def command(test_path: str) -> list[str]:
        target = scope.resolve(test_path or "tests")
        if target.is_dir():
            return [sys.executable, "-m", "unittest", "discover", "-s", str(target)]
        if target.is_file() and re.fullmatch(r"test[A-Za-z0-9_]*\.py", target.name):
            return [sys.executable, "-m", "unittest", "discover", "-s", str(target.parent), "-p", target.name]
        raise ValueError("test_path must be a directory or a test*.py file in the workspace.")

    def run_tests(test_path: str) -> dict:
        return _run(command(test_path), scope.root, timeout, max_output_bytes)

    return Tool(
        name="run_tests",
        description="Run Python unittest discovery. Use an empty test_path for the workspace tests directory.",
        parameters={"test_path": str}, handler=run_tests, effect="execute",
        preview_handler=lambda test_path: repr(command(test_path)),
    )


def create_run_command_tool(
    workspace_root: str | Path,
    commands: Mapping[str, Sequence[str]],
    *,
    timeout: float = 60,
    max_output_bytes: int = 65536,
) -> Tool:
    """Run only named, preconfigured argument lists in the workspace."""
    _limits(timeout, max_output_bytes)
    scope = PathScope(workspace_root)
    if not isinstance(commands, Mapping) or not commands:
        raise ValueError("commands must be a non-empty mapping of names to argument lists.")
    configured = {}
    for name, argv in commands.items():
        if (
            not isinstance(name, str) or not name.strip()
            or isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence)
            or not argv or any(not isinstance(arg, str) or not arg for arg in argv)
        ):
            raise ValueError("Each command needs a name and a non-empty list of arguments.")
        configured[name] = tuple(argv)

    def command_argv(command: str) -> tuple[str, ...]:
        if command not in configured:
            raise ValueError(f"Command '{command}' is not allowed.")
        return configured[command]

    def run_command(command: str) -> dict:
        return _run(command_argv(command), scope.root, timeout, max_output_bytes)

    return Tool(
        name="run_command",
        description=f"Run a configured command by name. Available names: {', '.join(configured)}.",
        parameters={"command": str}, handler=run_command, effect="execute",
        preview_handler=lambda command: repr(command_argv(command)),
    )
