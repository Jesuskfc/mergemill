"""Configuration.

Model tiering is the point of this file. By default every subagent you spawn
inherits the model of the session that started it, which is how review runs
quietly cost 10x what they should. Here it is explicit, per node role.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# Default tiering, in LiteLLM's "provider/model" format. Any LiteLLM model
# string works per node: openai/..., gemini/..., ollama/..., hosted_vllm/...
HAIKU = "anthropic/claude-haiku-5-5"
SONNET = "anthropic/claude-sonnet-5-5"
OPUS = "anthropic/claude-opus-5-5"

NODE_ROLES = ("router", "finder", "falsifier", "synth")


class ModelTiers(BaseModel):
    """Which model runs at which node.

    router:    pure classification on metadata -> cheapest thing that works
               (also used as the finder on the `quick` path)
    finder:    bounded, repetitive, one file at a time -> mid tier
    falsifier: adjudication, the judgment call -> best model
    synth:     needs the complete confirmed set -> best model

    `params` holds optional per-node keyword arguments passed straight to
    `litellm.acompletion`, e.g. ``{"finder": {"api_base": "http://gpu:8000/v1"}}``.
    """

    router: str = HAIKU
    finder: str = SONNET
    falsifier: str = OPUS
    synth: str = OPUS
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def _known_roles(cls, v: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        unknown = set(v) - set(NODE_ROLES)
        if unknown:
            raise ValueError(
                f"unknown node(s) in [models.params]: {sorted(unknown)}; "
                f"expected any of {list(NODE_ROLES)}"
            )
        return v

    def model_for(self, role: str) -> str:
        return getattr(self, role)

    def params_for(self, role: str) -> dict[str, Any]:
        return dict(self.params.get(role, {}))


class Price(BaseModel):
    """Manual price override, USD per million tokens. Wins over LiteLLM's table."""

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)
    # Cache reads default to 10% of the input price when not given.
    cached_input_per_mtok: float | None = Field(default=None, ge=0)


class Budget(BaseModel):
    max_files: int = 60
    max_findings_per_file: int = 8
    # Hard stop. A workflow that can't be capped is a workflow that will
    # surprise you on the invoice.
    max_usd: float = 2.50
    concurrency: int = 8
    request_timeout_s: int = 180
    # A model with no known price would make the cap meaningless. "error"
    # refuses to start; "warn" proceeds and counts that model as $0.
    on_unknown_price: Literal["error", "warn"] = "error"


class GateConfig(BaseModel):
    """Deterministic verifiers. Free, instant, insobornable."""

    enabled: bool = True
    python: list[str] = Field(default_factory=lambda: ["ruff", "mypy"])
    javascript: list[str] = Field(default_factory=lambda: ["eslint", "tsc"])
    # If a gate reports on a line, agent findings on that same line are
    # dropped: the linter already said it, cheaper and more reliably.
    suppress_agent_overlap: bool = True
    overlap_window: int = 2


class VerifyConfig(BaseModel):
    """`mergemill-falsify verify`: the deterministic proof gate. See falsify/verify.py."""

    # Files that state what must hold. Editing them blocks (or warns): an agent
    # that cannot prove a theorem can always weaken it instead.
    spec_globs: list[str] = Field(default_factory=lambda: [
        "**/Spec/**", "**/Spec.lean", "**/*Spec.lean", "**/*.prop.ts", "**/*.props.ts",
        "**/*.prop.js", "**/test_*_props.py",
    ])
    spec_changes: Literal["block", "warn"] = "block"
    # Property-test files: scanned for switched-off properties (.skip, .only...).
    property_globs: list[str] = Field(default_factory=lambda: [
        "**/*.prop.ts", "**/*.props.ts", "**/*.prop.js", "**/test_*_props.py",
    ])
    # Run from `lean_root` when it has a lakefile; otherwise `lean <file>` per changed file.
    lean_root: str = "."
    lean_command: list[str] = Field(default_factory=lambda: ["lake", "build"])
    # Your property-test runner, e.g. ["npx", "vitest", "run", "--dir", "props"]
    # or ["python", "-m", "pytest", "-q", "-k", "props"]. Empty = not run.
    properties_command: list[str] = Field(default_factory=list)
    timeout_s: int = 900


class Config(BaseModel):
    models: ModelTiers = Field(default_factory=ModelTiers)
    budget: Budget = Field(default_factory=Budget)
    gates: GateConfig = Field(default_factory=GateConfig)
    verify: VerifyConfig = Field(default_factory=VerifyConfig)
    # [pricing."provider/model"] input_per_mtok = .. / output_per_mtok = ..
    pricing: dict[str, Price] = Field(default_factory=dict)

    lenses: list[str] = Field(
        default_factory=lambda: ["security", "correctness", "api-contract"]
    )
    # Paths matching these get the full audit regardless of size.
    high_risk_globs: list[str] = Field(
        default_factory=lambda: [
            "**/auth/**", "**/*auth*", "**/crypto/**", "**/*crypt*",
            "**/payments/**", "**/billing/**", "**/migrations/**",
            "**/*.sql", "**/Dockerfile", "**/*.tf",
            "**/requirements*.txt", "**/package.json", "**/pyproject.toml",
            "**/.github/workflows/**",
        ]
    )
    ignore_globs: list[str] = Field(
        default_factory=lambda: [
            "**/node_modules/**", "**/dist/**", "**/build/**", "**/vendor/**",
            "**/*.lock", "**/*.min.js", "**/*.snap", "**/__snapshots__/**",
        ]
    )
    # Only findings at or above this severity, after falsification, are
    # reported. UNCERTAIN never blocks; it lands in a collapsed section.
    report_min_severity: str = "medium"
    fail_on: str = "high"
    # Fail closed: a review that could not fully run (provider error, budget cap,
    # invalid model output) exits non-zero and emits an error-level SARIF result.
    fail_on_incomplete: bool = True

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "Config":
        candidates = [Path(path)] if path else [
            Path("falsify.toml"), Path(".falsify.toml"), Path(".github/falsify.toml")
        ]
        for p in candidates:
            if p.is_file():
                with p.open("rb") as fh:
                    return cls.model_validate(tomllib.load(fh))
        return cls()

    def price_of(self, model: str) -> Price | None:
        """Manual price for `model`, if configured. See `falsify.pricing`."""
        return self.pricing.get(model)
