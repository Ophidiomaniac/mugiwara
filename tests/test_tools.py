import tempfile
import unittest
from pathlib import Path

from mugiwara.tools import (
    Tool,
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistry,
    ToolValidationError,
    create_read_file_tool,
)


class ToolRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = ToolRegistry()
        self.tool = Tool("echo", "Echo text.", {"text": str}, lambda text: text)
        self.registry.register(self.tool)

    def test_registration_and_execution(self):
        self.assertEqual(self.registry.list_tools(), [self.tool])
        self.assertIs(self.registry.get("echo"), self.tool)
        self.assertEqual(self.registry.execute("echo", {"text": "hello"}), "hello")

    def test_get_schemas_exports_registered_tools(self):
        self.assertEqual(self.registry.get_schemas(), [self.tool.to_openai_tool()])
        self.assertEqual(ToolRegistry().get_schemas(), [])

    def test_schema_describes_required_arguments(self):
        schema = self.tool.to_openai_tool()
        self.assertEqual(schema["type"], "function")
        self.assertEqual(schema["function"]["parameters"], {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        })
        schema["function"]["parameters"]["properties"].clear()
        self.assertIn("text", self.tool.to_openai_tool()["function"]["parameters"]["properties"])

    def test_duplicate_and_unknown_tools_are_rejected(self):
        with self.assertRaises(ToolValidationError):
            self.registry.register(self.tool)
        with self.assertRaises(ToolNotFoundError):
            self.registry.execute("missing", {})

    def test_invalid_arguments_do_not_execute_handler(self):
        calls = []
        self.registry.register(Tool("record", "Record a number.", {"count": int}, calls.append))
        for arguments in ({}, {"count": True}, {"count": "1"}, {"count": 1, "extra": 2}, []):
            with self.subTest(arguments=arguments), self.assertRaises(ToolValidationError):
                self.registry.execute("record", arguments)
        self.assertEqual(calls, [])

    def test_invalid_definitions_are_rejected(self):
        for name, description, parameters in (
            ("bad name", "Description", {}),
            ("valid", "", {}),
            ("valid", "Description", {"bad name": str}),
            ("valid", "Description", {"items": list}),
        ):
            with self.subTest(name=name, parameters=parameters), self.assertRaises(ToolValidationError):
                Tool(name, description, parameters, lambda: None)

    def test_handler_errors_are_wrapped(self):
        def fail():
            raise ValueError("failure")

        self.registry.register(Tool("fail", "Fail deliberately.", {}, fail))
        with self.assertRaises(ToolExecutionError) as caught:
            self.registry.execute("fail", {})
        self.assertIsInstance(caught.exception.__cause__, ValueError)


class ReadFileToolTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name) / "workspace"
        self.root.mkdir()
        self.registry = ToolRegistry()
        self.registry.register(create_read_file_tool(self.root, max_bytes=12))

    def read(self, path):
        return self.registry.execute("read_file", {"path": path})

    def test_reads_utf8_relative_file(self):
        (self.root / "notes.txt").write_text("Hello, café", encoding="utf-8")
        self.assertEqual(self.read("notes.txt"), "Hello, café")

    def test_rejects_missing_directory_and_absolute_paths(self):
        for path in ("missing.txt", ".", str(self.root / "notes.txt"), ""):
            with self.subTest(path=path), self.assertRaises(ToolExecutionError):
                self.read(path)

    def test_rejects_path_traversal(self):
        (self.root.parent / "outside.txt").write_text("outside", encoding="utf-8")
        with self.assertRaises(ToolExecutionError) as caught:
            self.read("../outside.txt")
        self.assertIsInstance(caught.exception.__cause__, PermissionError)

    def test_explicit_directory_allows_its_files(self):
        external = self.root.parent / "other-project"
        external.mkdir()
        (external / "code.py").write_text("print('hi')", encoding="utf-8")
        self.registry = ToolRegistry()
        self.registry.register(create_read_file_tool(self.root, allowed_paths=[external]))

        self.assertEqual(self.read(str(external / "code.py")), "print('hi')")
        self.assertEqual(self.read("../other-project/code.py"), "print('hi')")
        with self.assertRaises(ToolExecutionError) as caught:
            self.read(str(self.root.parent / "other-project-extra" / "code.py"))
        self.assertIsInstance(caught.exception.__cause__, PermissionError)

    def test_explicit_file_does_not_allow_siblings(self):
        allowed = self.root.parent / "allowed.py"
        other = self.root.parent / "other.py"
        allowed.write_text("allowed", encoding="utf-8")
        other.write_text("private", encoding="utf-8")
        self.registry = ToolRegistry()
        self.registry.register(create_read_file_tool(self.root, allowed_paths=[allowed]))

        self.assertEqual(self.read(str(allowed)), "allowed")
        with self.assertRaises(ToolExecutionError) as caught:
            self.read(str(other))
        self.assertIsInstance(caught.exception.__cause__, PermissionError)

    def test_relative_grants_are_resolved_from_workspace(self):
        folder = self.root / "docs"
        folder.mkdir()
        (folder / "notes.txt").write_text("notes", encoding="utf-8")
        self.registry = ToolRegistry()
        self.registry.register(create_read_file_tool(self.root, allowed_paths=["docs"]))
        self.assertEqual(self.read(str(folder / "notes.txt")), "notes")

    def test_grants_must_exist_and_be_a_collection(self):
        with self.assertRaises(FileNotFoundError):
            create_read_file_tool(self.root, allowed_paths=["missing"])
        with self.assertRaises(TypeError):
            create_read_file_tool(self.root, allowed_paths="somewhere")

    def test_rejects_symlink_outside_workspace(self):
        outside = self.root.parent / "outside.txt"
        outside.write_text("outside", encoding="utf-8")
        try:
            (self.root / "link.txt").symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("Symlink creation is unavailable.")
        with self.assertRaises(ToolExecutionError) as caught:
            self.read("link.txt")
        self.assertIsInstance(caught.exception.__cause__, PermissionError)

    def test_enforces_byte_limit_and_utf8(self):
        (self.root / "large.txt").write_bytes(b"a" * 13)
        (self.root / "binary.txt").write_bytes(b"\xff")
        for path, cause in (("large.txt", ValueError), ("binary.txt", UnicodeDecodeError)):
            with self.subTest(path=path), self.assertRaises(ToolExecutionError) as caught:
                self.read(path)
            self.assertIsInstance(caught.exception.__cause__, cause)

    def test_invalid_workspace_and_limit_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            create_read_file_tool(self.root / "missing")
        for limit in (0, -1, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                create_read_file_tool(self.root, max_bytes=limit)


if __name__ == "__main__":
    unittest.main()
