import stat
import tempfile
import unittest
from pathlib import Path

from mugiwara.tools import (
    PathScope,
    ToolExecutionError,
    ToolRegistry,
    ToolValidationError,
    create_edit_file_tool,
    create_list_directory_tool,
    create_read_file_tool,
    create_search_files_tool,
)


class FilesystemToolsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name) / "workspace"
        self.root.mkdir()
        (self.root / "src").mkdir()
        self.file = self.root / "src" / "tracker.py"
        self.file.write_bytes(b"def track():\r\n    return 1\r\n")
        self.registry = ToolRegistry(mode="authorized")
        self.registry.register(create_list_directory_tool(self.root))
        self.registry.register(create_search_files_tool(self.root))
        self.registry.register(create_edit_file_tool(self.root, writable_paths=["src"]))

    def execute(self, name, **arguments):
        return self.registry.execute(name, arguments)

    def test_lists_directory_and_limits_entries(self):
        (self.root / "a.txt").write_text("a", encoding="utf-8")
        result = self.execute("list_directory", path=".")
        self.assertEqual(result["entries"], [
            {"name": "a.txt", "type": "file"},
            {"name": "src", "type": "directory"},
        ])
        self.assertFalse(result["truncated"])
        limited = ToolRegistry()
        limited.register(create_list_directory_tool(self.root, max_entries=1))
        self.assertTrue(limited.execute("list_directory", {"path": "."})["truncated"])

    def test_listing_requires_authorized_directory(self):
        for path in ("src/tracker.py", "..", ""):
            with self.subTest(path=path), self.assertRaises(ToolExecutionError):
                self.execute("list_directory", path=path)

    def test_search_returns_paths_and_line_numbers(self):
        result = self.execute("search_files", path=".", query="return")
        self.assertEqual(result["matches"], [{
            "path": str(Path("src/tracker.py")), "line": 2,
            "text": "    return 1", "line_truncated": False,
        }])
        self.assertEqual(result["files_searched"], 1)
        self.assertFalse(result["truncated"])
        self.assertEqual(self.execute("search_files", path=".", query="RETURN")["matches"], [])

    def test_search_limits_and_skips_unreadable_content(self):
        (self.root / "binary.bin").write_bytes(b"\xff\xfe")
        (self.root / "large.txt").write_bytes(b"x" * 100)
        registry = ToolRegistry()
        registry.register(create_search_files_tool(self.root, max_file_bytes=50))
        result = registry.execute("search_files", {"path": ".", "query": "track"})
        self.assertEqual(result["skipped_files"], 2)
        self.assertEqual(len(result["matches"]), 1)

        limited = ToolRegistry()
        limited.register(create_search_files_tool(self.root, max_matches=1))
        self.assertTrue(limited.execute("search_files", {"path": ".", "query": "def"})["truncated"])
        limited = ToolRegistry()
        limited.register(create_search_files_tool(self.root, max_files=1))
        self.assertTrue(limited.execute("search_files", {"path": ".", "query": "absent"})["truncated"])

    def test_empty_search_and_invalid_limits_are_rejected(self):
        with self.assertRaises(ToolExecutionError):
            self.execute("search_files", path=".", query="")
        for factory, options in (
            (create_list_directory_tool, {"max_entries": 0}),
            (create_search_files_tool, {"max_files": True}),
            (create_edit_file_tool, {"max_bytes": -1}),
        ):
            with self.subTest(factory=factory), self.assertRaises(ValueError):
                factory(self.root, **options)

    def test_edit_replaces_once_and_preserves_newlines_and_mode(self):
        mode = stat.S_IMODE(self.file.stat().st_mode)
        result = self.execute("edit_file", path="src/tracker.py", old_text="return 1", new_text="return 2")
        self.assertEqual(result["replacements"], 1)
        self.assertEqual(self.file.read_bytes(), b"def track():\r\n    return 2\r\n")
        self.assertEqual(stat.S_IMODE(self.file.stat().st_mode), mode)

    def test_edit_requires_explicit_write_grant(self):
        registry = ToolRegistry(mode="authorized")
        registry.register(create_edit_file_tool(self.root))
        with self.assertRaises(ToolExecutionError) as caught:
            registry.execute("edit_file", {"path": "src/tracker.py", "old_text": "1", "new_text": "2"})
        self.assertIsInstance(caught.exception.__cause__, PermissionError)
        self.assertIn(b"return 1", self.file.read_bytes())

    def test_edit_rejects_missing_ambiguous_and_empty_matches(self):
        self.file.write_text("aaa", encoding="utf-8")
        for old in ("missing", "aa", ""):
            with self.subTest(old=old), self.assertRaises(ToolExecutionError):
                self.execute("edit_file", path="src/tracker.py", old_text=old, new_text="x")
        self.assertEqual(self.file.read_text(encoding="utf-8"), "aaa")

    def test_edit_rejects_oversized_output_and_missing_files(self):
        registry = ToolRegistry(mode="authorized")
        registry.register(create_edit_file_tool(self.root, writable_paths=["src"], max_bytes=32))
        for path, old, new in (("src/tracker.py", "1", "x" * 40), ("src/missing.py", "a", "b")):
            with self.subTest(path=path), self.assertRaises(ToolExecutionError):
                registry.execute("edit_file", {"path": path, "old_text": old, "new_text": new})
        self.assertIn(b"return 1", self.file.read_bytes())
        self.assertFalse((self.root / "src/missing.py").exists())

    def test_external_read_and_write_grants_are_independent(self):
        external = self.root.parent / "external"
        external.mkdir()
        other = external / "other.py"
        other.write_text("old", encoding="utf-8")
        with self.assertRaises(PermissionError):
            create_edit_file_tool(self.root, writable_paths=[external])
        registry = ToolRegistry(mode="authorized")
        registry.register(create_read_file_tool(self.root, allowed_paths=[external]))
        registry.register(create_edit_file_tool(self.root, allowed_paths=[external], writable_paths=[other]))
        self.assertEqual(registry.execute("read_file", {"path": str(other)}), "old")
        registry.execute("edit_file", {"path": str(other), "old_text": "old", "new_text": "new"})
        self.assertEqual(other.read_text(encoding="utf-8"), "new")
        with self.assertRaises(ToolExecutionError):
            registry.execute("edit_file", {"path": "src/tracker.py", "old_text": "1", "new_text": "2"})

    def test_symlinks_cannot_escape_scope(self):
        outside = self.root.parent / "outside.py"
        outside.write_text("secret", encoding="utf-8")
        try:
            (self.root / "link.py").symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("Symlink creation is unavailable.")
        entries = self.execute("list_directory", path=".")["entries"]
        self.assertNotIn("link.py", [entry["name"] for entry in entries])
        self.assertEqual(self.execute("search_files", path=".", query="secret")["matches"], [])
        with self.assertRaises(ToolExecutionError):
            self.execute("edit_file", path="link.py", old_text="secret", new_text="changed")
        self.assertEqual(outside.read_text(encoding="utf-8"), "secret")

    def test_tool_arguments_and_scope_validation(self):
        with self.assertRaises(ToolValidationError):
            self.execute("search_files", path=".")
        with self.assertRaises(TypeError):
            PathScope(self.root, writable_paths="src")


if __name__ == "__main__":
    unittest.main()
