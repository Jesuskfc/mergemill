"""Load and validate ``factory.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from . import NAME

DEFAULT_CONFIG_FILE = "factory.yaml"


class ConfigError(Exception):
    """Raised when factory.yaml is missing or invalid."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StageConfig(_Strict):
    """Settings shared by LLM-backed stages."""

    model: str | None = None  # falls back to models.default
    max_iterations: int = Field(default=10, ge=1)  # tool-loop turns
    max_output_tokens: int = Field(default=4000, ge=1)
    temperature: float | None = None
    # Extra LiteLLM params, e.g. {"api_base": "http://localhost:11434"} for Ollama.
    params: dict = Field(default_factory=dict)


class TesterConfig(_Strict):
    max_retries: int = Field(default=2, ge=0)  # coder<->tester round trips after the first


class StagesConfig(_Strict):
    planner: StageConfig = Field(default_factory=lambda: StageConfig(max_iterations=6, max_output_tokens=2000))
    coder: StageConfig = Field(default_factory=lambda: StageConfig(max_iterations=30))
    tester: TesterConfig = Field(default_factory=TesterConfig)
    reviewer: StageConfig = Field(default_factory=lambda: StageConfig(max_iterations=6, max_output_tokens=3000))


class ModelsConfig(_Strict):
    default: str = "anthropic/claude-sonnet-4-5"


class ReviewerSpec(_Strict):
    """One entry of ``reviewers:``. Every configured reviewer must approve."""

    # llm: adversarial LLM review. falsify: the built-in review graph (mergemill.falsify),
    # run in-process and charged to this run's budget. command: any tool that writes SARIF.
    type: Literal["llm", "falsify", "command"] = "llm"
    name: str | None = None
    # type=falsify only: path to a falsify.toml (default: <repo>/falsify.toml, else built-in
    # defaults) and an optional extra cap in USD for one review pass.
    config: str | None = None
    max_usd: float | None = Field(default=None, gt=0)
    # type=command only. Placeholders: {repo} {diff} {sarif} {sarif_dir} {base} {budget_usd}
    command: str | None = None
    sarif_path: str | None = None  # default: temp file passed as {sarif}
    # Env vars the reviewer command may see (all *TOKEN*/*KEY* vars are scrubbed otherwise)
    pass_env: list[str] = Field(default_factory=list)
    block_on: Literal["error", "warning", "note"] = "error"
    timeout: int = Field(default=900, ge=1)

    @model_validator(mode="after")
    def _check(self) -> "ReviewerSpec":
        if self.type == "command" and not self.command:
            raise ValueError("reviewer of type 'command' needs a 'command'")
        return self


class BudgetConfig(_Strict):
    currency: str = "USD"
    # LiteLLM reports USD. Set e.g. 0.92 to express all caps in EUR.
    usd_to_currency: float = Field(default=1.0, gt=0)
    max_per_run: float = Field(default=2.0, ge=0)
    max_per_issue: float = Field(default=5.0, ge=0)
    max_per_day: float = Field(default=20.0, ge=0)
    # What to do when a model has no known price: refuse to run, or count it as 0.
    on_unknown_price: Literal["fail", "warn"] = "fail"
    db_path: str = f"~/.{NAME}/spend.db"


class ModelPrice(_Strict):
    """Manual price in USD per million tokens. Overrides LiteLLM's price table."""

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)


class TestsConfig(_Strict):
    __test__ = False  # not a pytest class
    commands: list[str] = Field(default_factory=lambda: ["pytest -q"])
    timeout: int = Field(default=900, ge=1)


class WorkspaceConfig(_Strict):
    # Glob patterns relative to the repo root. '**' crosses directories.
    allow_write: list[str] = Field(default_factory=lambda: ["**"])
    deny: list[str] = Field(
        default_factory=lambda: [".git/**", ".github/**", "**/.env", "**/.env.*", "**/*.pem", "**/*.key",
                                 # what steers or judges the agents must not be editable by them
                                 "factory.yaml", "falsify.toml", ".falsify.toml", "AGENTS.md", "MERGEMILL.md",
                                 "skills/**"]
    )
    # Commands the agent may run, matched by argv prefix (no shell).
    commands: list[str] = Field(default_factory=lambda: ["pytest", "python -m pytest"])
    command_timeout: int = Field(default=300, ge=1)
    max_read_bytes: int = Field(default=200_000, ge=1)
    max_tool_output_chars: int = Field(default=12_000, ge=200)
    search_max_results: int = Field(default=50, ge=1)  # cap on search_code matches per call


class ContextConfig(_Strict):
    """How much conversation history the tool loops keep (controls context size and cost)."""

    # The system prompt, the task/plan message and the last N tool turns are kept verbatim.
    # Older tool results are replaced by a short deterministic summary (no model call).
    keep_last_turns: int = Field(default=6, ge=1)
    # Cap on each tool result as stored in the history (head and tail kept).
    max_tool_result_chars: int = Field(default=8_000, ge=200)


class ReviewConfig(_Strict):
    # block: a blocking reviewer stops the run. fix: findings go back to the coder,
    # tests and every reviewer run again, up to max_fix_rounds times.
    mode: Literal["block", "fix"] = "fix"
    max_fix_rounds: int = Field(default=2, ge=0)
    # Polish: after approval, non-blocking findings at or above this severity go back to
    # the coder once more (mode=fix only). Best effort: if the polish breaks the tests or
    # a reviewer then blocks, the approved version is restored and shipped instead.
    polish: Literal["none", "warning", "note"] = "note"
    max_polish_rounds: int = Field(default=1, ge=0)


_SECRET_HINTS = ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "APIKEY", "CREDENTIAL", "PRIVATE_KEY")


class SandboxConfig(_Strict):
    """Where agent commands and test commands run."""

    mode: Literal["host", "docker"] = "host"
    image: str = "python:3.12-slim"
    network: str = "none"  # docker --network value; "none" = no network at all
    cpus: float = Field(default=2.0, gt=0)
    memory: str = "2g"
    pids_limit: int = Field(default=512, ge=16)
    docker_binary: str = "docker"
    # Fixed, non-secret env vars set inside the container. The host env is never forwarded.
    env: dict[str, str] = Field(default_factory=dict)
    extra_args: list[str] = Field(default_factory=list)  # appended to `docker run` before the image

    @model_validator(mode="after")
    def _check(self) -> "SandboxConfig":
        bad = [k for k in self.env if any(h in k.upper() for h in _SECRET_HINTS)]
        if bad:
            raise ValueError(f"sandbox.env must not contain credentials: {bad}")
        return self


# ----------------------------------------------------------------- harness (0.3)
SideEffect = Literal["read", "write", "exec", "network"]
PermissionMode = Literal["auto", "ask", "readonly"]
STAGE_PROFILES = ("planner", "coder", "reviewer")
# Default permission mode per agent profile. Any other profile ("agent", custom names) defaults to "ask".
DEFAULT_PROFILE_MODES = {"planner": "readonly", "coder": "auto", "reviewer": "readonly"}


class HookSpec(_Strict):
    """One hook: a shell command (gets the event as JSON on stdin) or a Python callable."""

    command: str | None = None  # argv, split like a shell would, run without a shell
    python: str | None = None  # "package.module:function"
    tools: list[str] = Field(default_factory=list)  # pre_tool/post_tool: only for these tools (empty = all)
    timeout: int = Field(default=30, ge=1)
    pass_env: list[str] = Field(default_factory=list)  # credential-like env vars are scrubbed otherwise

    @model_validator(mode="after")
    def _check(self) -> "HookSpec":
        if bool(self.command) == bool(self.python):
            raise ValueError("a hook needs exactly one of 'command' or 'python'")
        if self.python and ":" not in self.python:
            raise ValueError("python hooks are written 'module:function'")
        return self


class HooksConfig(_Strict):
    pre_tool: list[HookSpec] = Field(default_factory=list)  # non-zero exit / False blocks the call
    post_tool: list[HookSpec] = Field(default_factory=list)  # non-zero exit: stderr is appended to the result
    on_stop: list[HookSpec] = Field(default_factory=list)
    on_budget_warning: list[HookSpec] = Field(default_factory=list)


class SubagentsConfig(_Strict):
    max_depth: int = Field(default=1, ge=0)  # 0 disables spawn_agent everywhere
    enabled_for: list[str] = Field(default_factory=lambda: ["agent"])  # profiles that get spawn_agent
    models: list[str] = Field(default_factory=list)  # models a child may use (empty = any)
    default_model: str | None = None  # default: the parent's model
    max_budget_fraction: float = Field(default=0.5, gt=0, le=1)  # of the parent's remaining budget
    max_iterations: int = Field(default=15, ge=1)


class CustomToolSpec(_Strict):
    """A command-backed tool declared in config. ``{arg}`` placeholders are filled per argv item."""

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
    description: str
    command: str
    parameters: dict[str, dict] = Field(default_factory=dict)  # JSON-schema properties
    required: list[str] = Field(default_factory=list)
    side_effect: SideEffect = "exec"
    path_args: list[str] = Field(default_factory=list)  # checked against the workspace path policy
    allow_flags: bool = False  # allow argument values that start with '-'
    timeout: int = Field(default=120, ge=1)


class PermissionConfig(_Strict):
    """Permissions of one agent profile (planner, coder, reviewer, agent, subagent, ...)."""

    mode: PermissionMode | None = None  # None: profile default (planner/reviewer readonly, coder auto, else ask)
    tools: list[str] | None = None  # tools exposed to the model (default: every tool the mode allows)
    deny_tools: list[str] = Field(default_factory=list)
    deny_effects: list[SideEffect] = Field(default_factory=list)
    allow_write: list[str] | None = None  # narrows workspace.allow_write for this profile
    deny_paths: list[str] = Field(default_factory=list)  # added to workspace.deny for this profile
    commands: list[str] | None = None  # narrows workspace.commands for this profile


class AgentDefaults(_Strict):
    """Model settings for `mergemill agent` / `mergemill chat` (the factory stages use `stages:`)."""

    model: str | None = None  # default: models.default
    max_iterations: int = Field(default=25, ge=1)
    max_output_tokens: int = Field(default=4000, ge=1)
    temperature: float | None = None
    params: dict = Field(default_factory=dict)


class HarnessConfig(_Strict):
    instructions: list[str] = Field(default_factory=lambda: ["AGENTS.md", f"{NAME.upper()}.md"])
    max_instructions_chars: int = Field(default=20_000, ge=100)
    skills_dir: str | None = "skills"
    trace: bool = True
    trace_dir: str = f".{NAME}/traces"
    budget_warning_ratio: float = Field(default=0.8, gt=0, le=1)
    empty_response_retries: int = Field(default=1, ge=0)
    text_tool_calls: bool = True  # accept a tool call written as a bare JSON object in the reply text
    hooks: HooksConfig = Field(default_factory=HooksConfig)
    subagents: SubagentsConfig = Field(default_factory=SubagentsConfig)
    tools: list[CustomToolSpec] = Field(default_factory=list)
    permissions: dict[str, PermissionConfig] = Field(default_factory=dict)
    agent: AgentDefaults = Field(default_factory=AgentDefaults)

    def permission(self, profile: str) -> PermissionConfig:
        return self.permissions.get(profile) or PermissionConfig()

    def mode_for(self, profile: str) -> str:
        return self.permission(profile).mode or DEFAULT_PROFILE_MODES.get(profile, "ask")


class GitHubConfig(_Strict):
    repo: str | None = None  # "owner/name"; inferred from git remote if absent
    api_url: str = "https://api.github.com"
    token_env: str = "GITHUB_TOKEN"
    base_branch: str = "main"
    branch_prefix: str = f"{NAME}/"
    remote: str = "origin"
    draft_pr: bool = True
    comment_on_failure: bool = True


class FactoryConfig(_Strict):
    version: int = 1
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    stages: StagesConfig = Field(default_factory=StagesConfig)
    reviewers: list[ReviewerSpec] = Field(default_factory=lambda: [ReviewerSpec(type="llm")])
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    pricing: dict[str, ModelPrice] = Field(default_factory=dict)
    tests: TestsConfig = Field(default_factory=TestsConfig)
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    github: GitHubConfig = Field(default_factory=GitHubConfig)
    harness: HarnessConfig = Field(default_factory=HarnessConfig)

    @model_validator(mode="after")
    def _check(self) -> "FactoryConfig":
        if self.version != 1:
            raise ValueError(f"unsupported config version {self.version}")
        if not self.reviewers:
            raise ValueError("at least one reviewer is required")
        names = [t.name for t in self.harness.tools]
        if len(names) != len(set(names)):
            raise ValueError("harness.tools: tool names must be unique")
        return self

    def model_for(self, stage: str) -> str:
        cfg: StageConfig = getattr(self.stages, stage)
        return cfg.model or self.models.default

    def stage(self, stage: str) -> StageConfig:
        return getattr(self.stages, stage)


def load_config(path: str | Path) -> FactoryConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e
    return parse_config(data, source=str(path))


def parse_config(data: dict, source: str = "<dict>") -> FactoryConfig:
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: top level must be a mapping")
    try:
        return FactoryConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"{source}: {e}") from e


def find_config(repo: str | Path, explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit)
    return Path(repo) / DEFAULT_CONFIG_FILE
