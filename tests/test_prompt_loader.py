import tempfile
import unittest
from pathlib import Path

from mugiwara.prompts import (
    PromptFileError,
    PromptLoader,
    PromptNotFoundError,
    PromptValidationError,
    TemplateRenderError,
)


class PromptLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        (self.root / "agents").mkdir()
        (self.root / "shared").mkdir()
        self.loader = PromptLoader(self.root)
        self.agent_path = self.root / "agents" / "franky.yaml"
        self.agent_path.write_text(
            """name: franky
role: software_engineer
description: Implements code.
system_prompt: You are Franky.
generation:
  temperature: 0.2
  max_tokens: 4096
  reasoning_effort: high
  reasoning_budget_tokens: 1024
skills: [python-debugging, code-review]
templates:
  implement_task: 'Task {{task}} in {{context}}'
""",
            encoding="utf-8",
        )
        (self.root / "shared" / "common.yaml").write_text(
            """templates:
  summarize:
    description: Summarize context.
    prompt: 'Summarize {{context}}'
""",
            encoding="utf-8",
        )

    def test_load_agent_and_render_template(self):
        agent = self.loader.load_agent("franky")
        self.assertEqual(agent.name, "franky")
        self.assertEqual(agent.role, "software_engineer")
        self.assertEqual(agent.generation.temperature, 0.2)
        self.assertEqual(agent.generation.max_tokens, 4096)
        self.assertEqual(agent.generation.reasoning_effort, "high")
        self.assertEqual(agent.generation.reasoning_budget_tokens, 1024)
        self.assertEqual(agent.skills, ["python-debugging", "code-review"])
        template = self.loader.get_agent_template(agent, "implement_task")
        self.assertEqual(
            self.loader.render_template(template, task="parse", context="Python"),
            "Task parse in Python",
        )

    def test_load_shared_and_render_template(self):
        templates = self.loader.load_shared("common")
        self.assertEqual(templates["summarize"].description, "Summarize context.")
        template = self.loader.get_shared_template(templates, "summarize")
        self.assertEqual(self.loader.render_template(template, context="notes"), "Summarize notes")

    def test_missing_files_and_templates(self):
        with self.assertRaises(PromptNotFoundError):
            self.loader.load_agent("missing")
        with self.assertRaises(PromptNotFoundError):
            self.loader.load_shared("missing")
        agent = self.loader.load_agent("franky")
        with self.assertRaises(PromptNotFoundError):
            self.loader.get_agent_template(agent, "missing")
        with self.assertRaises(PromptNotFoundError):
            self.loader.get_shared_template({}, "missing")

    def test_rejects_invalid_names(self):
        for name in ("../franky", "", "with spaces", "a/b"):
            with self.subTest(name=name), self.assertRaises(PromptValidationError):
                self.loader.load_agent(name)

    def test_invalid_yaml_and_non_mapping(self):
        for content, error in (("name: [", PromptFileError), ("- item", PromptValidationError)):
            with self.subTest(content=content):
                self.agent_path.write_text(content, encoding="utf-8")
                with self.assertRaises(error):
                    self.loader.load_agent("franky")

    def test_rejects_missing_unknown_and_mismatched_fields(self):
        original = self.agent_path.read_text(encoding="utf-8")
        cases = (
            original.replace("role: software_engineer\n", ""),
            original + "unknown: true\n",
            original.replace("name: franky", "name: zoro"),
            original.replace("role: software_engineer", "role: ''"),
        )
        for content in cases:
            with self.subTest(content=content):
                self.agent_path.write_text(content, encoding="utf-8")
                with self.assertRaises(PromptValidationError):
                    self.loader.load_agent("franky")

    def test_generation_defaults_and_validation(self):
        defaults = self.loader._load_generation({})
        self.assertEqual(defaults.temperature, 0.7)
        self.assertEqual(defaults.max_tokens, 1024)
        self.assertIsNone(defaults.reasoning_effort)
        self.assertIsNone(defaults.reasoning_budget_tokens)
        cases = (
            {"temperature": -0.1}, {"temperature": 2.1}, {"temperature": True},
            {"max_tokens": 0}, {"max_tokens": True}, {"max_tokens": 1.5},
            {"reasoning_effort": "extreme"}, {"unknown": 1}, None,
            {"reasoning_budget_tokens": -2}, {"reasoning_budget_tokens": True},
            {"reasoning_budget_tokens": 1.5}, {"reasoning_budget_tokens": "1024"},
        )
        for data in cases:
            with self.subTest(data=data), self.assertRaises(PromptValidationError):
                self.loader._load_generation(data)

    def test_accepts_reasoning_budget_values(self):
        for budget in (-1, 0, 1024):
            with self.subTest(budget=budget):
                generation = self.loader._load_generation({"reasoning_budget_tokens": budget})
                self.assertEqual(generation.reasoning_budget_tokens, budget)

    def test_rejects_invalid_skills_and_templates(self):
        for skills in (["review", "review"], [""], "review"):
            with self.subTest(skills=skills), self.assertRaises(PromptValidationError):
                self.loader._load_skills(skills)
        for templates in ({"bad name": "text"}, {"task": ""}, []):
            with self.subTest(templates=templates), self.assertRaises(PromptValidationError):
                self.loader._load_agent_templates(templates)

    def test_rejects_invalid_shared_definition(self):
        path = self.root / "shared" / "common.yaml"
        for content in (
            "templates: []",
            "templates:\n  task: {description: Test}",
            "templates:\n  task: {description: Test, prompt: Text, extra: true}",
        ):
            with self.subTest(content=content):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(PromptValidationError):
                    self.loader.load_shared("common")

    def test_render_repeated_variables_and_literal_values(self):
        self.assertEqual(
            self.loader.render_template("{{ x }} / {{x}} / {{n}}", x="{{y}}", n=3),
            "{{y}} / {{y}} / 3",
        )
        self.assertEqual(self.loader.render_template("Plain text"), "Plain text")

    def test_render_rejects_missing_unexpected_and_malformed_variables(self):
        cases = (
            ("{{task}}", {}),
            ("{{task}}", {"task": "x", "extra": "y"}),
            ("{{bad-name}}", {}),
            ("{{unclosed", {}),
            (None, {}),
        )
        for template, variables in cases:
            with self.subTest(template=template), self.assertRaises(TemplateRenderError):
                self.loader.render_template(template, **variables)


if __name__ == "__main__":
    unittest.main()
