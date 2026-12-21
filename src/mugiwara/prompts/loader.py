from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


from .errors import (
    PromptFileError,
    PromptNotFoundError,
    PromptValidationError,
    TemplateRenderError,
)
from .models import AgentPrompt, GenerationConfig, SharedTemplate


# ---------------------------------------------------------------------
# Prompt loader
# ---------------------------------------------------------------------

class PromptLoader:
    AGENT_REQUIRED_FIELDS = {
        "name",
        "role",
        "description",
        "system_prompt",
    }

    AGENT_OPTIONAL_FIELDS = {
        "generation",
        "skills",
        "templates",
    }

    GENERATION_FIELDS = {
        "temperature",
        "max_tokens",
        "reasoning_effort",
        "reasoning_budget_tokens",
    }

    VALID_REASONING_EFFORTS = {
        "none",
        "low",
        "medium",
        "high",
    }

    TEMPLATE_PATTERN = re.compile(
        r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}"
    )

    NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")

    def __init__(self, prompts_dir: str | Path):
        self.prompts_dir = Path(prompts_dir).resolve()
        self.agents_dir = self.prompts_dir / "agents"
        self.shared_dir = self.prompts_dir / "shared"

    # -----------------------------------------------------------------
    # YAML loading
    # -----------------------------------------------------------------

    def _load_yaml(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise PromptNotFoundError(
                f"Prompt configuration not found: {path}"
            )

        try:
            with path.open("r", encoding="utf-8") as file:
                data = yaml.safe_load(file)

        except yaml.YAMLError as error:
            raise PromptFileError(
                f"Invalid YAML in {path}: {error}"
            ) from error

        except OSError as error:
            raise PromptFileError(
                f"Could not read {path}: {error}"
            ) from error

        if not isinstance(data, dict):
            raise PromptValidationError(
                f"{path} must contain a YAML mapping."
            )

        return data

    @classmethod
    def _validate_name(cls, name: str) -> None:
        if not isinstance(name, str) or not cls.NAME_PATTERN.fullmatch(name):
            raise PromptValidationError(
                f"Invalid configuration name: {name!r}"
            )

    @staticmethod
    def _validate_string(value: Any, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PromptValidationError(
                f"'{field_name}' must be a non-empty string."
            )
        return value

    @staticmethod
    def _check_fields(
        data: dict,
        required: set[str],
        optional: set[str],
        context: str,
    ) -> None:
        missing = required - data.keys()
        unknown = data.keys() - required - optional

        if missing:
            raise PromptValidationError(
                f"{context}: missing fields: {sorted(missing)}"
            )

        if unknown:
            raise PromptValidationError(
                f"{context}: unknown fields: {sorted(unknown)}"
            )

    # -----------------------------------------------------------------
    # Agent configuration
    # -----------------------------------------------------------------

    def load_agent(self, name: str) -> AgentPrompt:
        self._validate_name(name)

        path = self.agents_dir / f"{name}.yaml"
        data = self._load_yaml(path)

        self._check_fields(
            data,
            self.AGENT_REQUIRED_FIELDS,
            self.AGENT_OPTIONAL_FIELDS,
            str(path),
        )

        for field_name in (
            "name",
            "role",
            "description",
            "system_prompt",
        ):
            self._validate_string(data[field_name], field_name)

        if data["name"] != name:
            raise PromptValidationError(
                f"Agent name in {path} is '{data['name']}', "
                f"but filename identifies it as '{name}'."
            )

        generation = self._load_generation(data.get("generation", {}))
        skills = self._load_skills(data.get("skills", []))
        templates = self._load_agent_templates(
            data.get("templates", {})
        )

        return AgentPrompt(
            name=data["name"],
            role=data["role"],
            description=data["description"],
            system_prompt=data["system_prompt"],
            generation=generation,
            skills=skills,
            templates=templates,
        )

    def _load_generation(self, data: Any) -> GenerationConfig:
        if not isinstance(data, dict):
            raise PromptValidationError(
                "'generation' must be a mapping."
            )

        unknown = data.keys() - self.GENERATION_FIELDS
        if unknown:
            raise PromptValidationError(
                f"Unknown generation fields: {sorted(unknown)}"
            )

        temperature = data.get("temperature", 0.7)
        max_tokens = data.get("max_tokens", 1024)
        reasoning_effort = data.get("reasoning_effort")
        reasoning_budget_tokens = data.get("reasoning_budget_tokens")

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not 0 <= temperature <= 2
        ):
            raise PromptValidationError(
                "'generation.temperature' must be between 0 and 2."
            )

        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise PromptValidationError(
                "'generation.max_tokens' must be a positive integer."
            )

        if reasoning_effort is not None:
            if (
                not isinstance(reasoning_effort, str)
                or reasoning_effort not in self.VALID_REASONING_EFFORTS
            ):
                raise PromptValidationError(
                    "'generation.reasoning_effort' must be one of "
                    f"{sorted(self.VALID_REASONING_EFFORTS)}."
                )

        if reasoning_budget_tokens is not None and (
            isinstance(reasoning_budget_tokens, bool)
            or not isinstance(reasoning_budget_tokens, int)
            or reasoning_budget_tokens < -1
        ):
            raise PromptValidationError(
                "'generation.reasoning_budget_tokens' must be an integer >= -1."
            )

        return GenerationConfig(
            temperature=float(temperature),
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            reasoning_budget_tokens=reasoning_budget_tokens,
        )

    def _load_skills(self, data: Any) -> list[str]:
        if not isinstance(data, list):
            raise PromptValidationError("'skills' must be a list.")

        for skill in data:
            self._validate_string(skill, "skill")

        if len(data) != len(set(data)):
            raise PromptValidationError(
                "'skills' cannot contain duplicate entries."
            )

        return data

    def _load_agent_templates(self, data: Any) -> dict[str, str]:
        if not isinstance(data, dict):
            raise PromptValidationError(
                "'templates' must be a mapping."
            )

        templates = {}

        for name, prompt in data.items():
            self._validate_name(name)
            templates[name] = self._validate_string(
                prompt,
                f"templates.{name}",
            )

        return templates

    # -----------------------------------------------------------------
    # Shared templates
    # -----------------------------------------------------------------

    def load_shared(self, name: str) -> dict[str, SharedTemplate]:
        self._validate_name(name)

        path = self.shared_dir / f"{name}.yaml"
        data = self._load_yaml(path)

        if set(data) != {"templates"}:
            raise PromptValidationError(
                f"{path} must contain only a 'templates' field."
            )

        raw_templates = data["templates"]

        if not isinstance(raw_templates, dict):
            raise PromptValidationError(
                f"'templates' in {path} must be a mapping."
            )

        templates = {}

        for template_name, definition in raw_templates.items():
            self._validate_name(template_name)

            if not isinstance(definition, dict):
                raise PromptValidationError(
                    f"Shared template '{template_name}' must be a mapping."
                )

            self._check_fields(
                definition,
                {"description", "prompt"},
                set(),
                f"Shared template '{template_name}'",
            )

            description = self._validate_string(
                definition["description"],
                f"{template_name}.description",
            )
            prompt = self._validate_string(
                definition["prompt"],
                f"{template_name}.prompt",
            )

            templates[template_name] = SharedTemplate(
                name=template_name,
                description=description,
                prompt=prompt,
            )

        return templates

    # -----------------------------------------------------------------
    # Template retrieval and rendering
    # -----------------------------------------------------------------

    def get_agent_template(
        self,
        agent: AgentPrompt,
        template_name: str,
    ) -> str:
        try:
            return agent.templates[template_name]
        except KeyError as error:
            raise PromptNotFoundError(
                f"Template '{template_name}' not found "
                f"for agent '{agent.name}'."
            ) from error

    def get_shared_template(
        self,
        shared_templates: dict[str, SharedTemplate],
        template_name: str,
    ) -> str:
        try:
            return shared_templates[template_name].prompt
        except KeyError as error:
            raise PromptNotFoundError(
                f"Shared template '{template_name}' not found."
            ) from error

    @classmethod
    def render_template(
        cls,
        template: str,
        **variables: Any,
    ) -> str:
        if not isinstance(template, str):
            raise TemplateRenderError(
                "Template must be a string."
            )

        matches = list(cls.TEMPLATE_PATTERN.finditer(template))
        required_variables = {
            match.group(1) for match in matches
        }

        # Detect malformed or unsupported brace expressions.
        remaining = cls.TEMPLATE_PATTERN.sub("", template)

        if "{{" in remaining or "}}" in remaining:
            raise TemplateRenderError(
                "Template contains malformed placeholders."
            )

        supplied_variables = set(variables)

        missing = required_variables - supplied_variables
        unexpected = supplied_variables - required_variables

        if missing:
            raise TemplateRenderError(
                f"Missing template variables: {sorted(missing)}"
            )

        if unexpected:
            raise TemplateRenderError(
                f"Unexpected template variables: {sorted(unexpected)}"
            )

        return cls.TEMPLATE_PATTERN.sub(
            lambda match: str(variables[match.group(1)]),
            template,
        )
