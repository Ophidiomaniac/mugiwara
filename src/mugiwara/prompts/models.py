from dataclasses import dataclass, field

# ---------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------

@dataclass
class GenerationConfig:
    temperature: float = 0.7
    max_tokens: int = 1024
    reasoning_effort: str | None = None
    reasoning_budget_tokens: int | None = None


@dataclass
class AgentPrompt:
    name: str
    role: str
    description: str
    system_prompt: str
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    skills: list[str] = field(default_factory=list)
    templates: dict[str, str] = field(default_factory=dict)


@dataclass
class SharedTemplate:
    name: str
    description: str
    prompt: str

