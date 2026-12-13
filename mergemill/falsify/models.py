"""Contracts that travel along the edges of the graph.

Every node in falsify has a bounded input and a *validated* output shape.
No free text crosses an edge; if a node can't produce a valid object, the
edge doesn't fire.
"""

from __future__ import annotations

import hashlib
from enum import Enum

from pydantic import BaseModel, Field


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

    @property
    def rank(self) -> int:
        return {"critical": 0, "high": 1, "medium": 2, "low": 3}[self.value]


class Verdict(str, Enum):
    CONFIRMED = "confirmed"
    REFUTED = "refuted"
    UNCERTAIN = "uncertain"


class Depth(str, Enum):
    """How hard the router decided to look at this change."""

    SKIP = "skip"
    QUICK = "quick"
    STANDARD = "standard"
    AUDIT = "audit"


class FileUnit(BaseModel):
    """One node's worth of work: a single changed file.

    Small enough that one agent can hold it in a clean context with
    confidence. This is the unit we fan out over.
    """

    path: str
    status: str = "modified"  # added | modified | renamed
    diff: str
    language: str = "unknown"
    added_lines: int = 0
    removed_lines: int = 0

    @property
    def churn(self) -> int:
        return self.added_lines + self.removed_lines


class Finding(BaseModel):
    """A claim made by a finder node. NOT yet trusted."""

    file: str
    line: int = Field(ge=1)
    end_line: int | None = None
    lens: str
    severity: Severity
    title: str
    body: str
    # Forcing a concrete failure path is the single best anti-hallucination
    # lever we have at the finder stage: a vague finding can't fill this in.
    failure_path: str = Field(
        description="Concrete sequence of events that makes this actually break."
    )
    suggested_fix: str = ""

    @property
    def id(self) -> str:
        raw = f"{self.file}:{self.line}:{self.lens}:{self.title}"
        return hashlib.sha1(raw.encode()).hexdigest()[:10]

    @property
    def anchor(self) -> str:
        return f"{self.file}:{self.line}"


class Rebuttal(BaseModel):
    """The falsifier's attempt to destroy a finding."""

    verdict: Verdict
    reasoning: str
    # Every rebuttal must point at real lines. An unevidenced verdict is
    # treated as UNCERTAIN downstream.
    evidence: list[str] = Field(default_factory=list)
    revised_severity: Severity | None = None


class ReviewedFinding(BaseModel):
    finding: Finding
    rebuttal: Rebuttal

    @property
    def severity(self) -> Severity:
        return self.rebuttal.revised_severity or self.finding.severity

    @property
    def survived(self) -> bool:
        return self.rebuttal.verdict is Verdict.CONFIRMED


class ReviewPlan(BaseModel):
    """Output of the router node."""

    depth: Depth
    lenses: list[str]
    reason: str


class GateHit(BaseModel):
    """A deterministic finding from a linter/typechecker. Free and correct."""

    tool: str
    file: str
    line: int
    rule: str
    message: str


class Usage(BaseModel):
    node: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    # Priced at call time (manual price > LiteLLM table > $0 in "warn" mode).
    usd: float = 0.0


class RunResult(BaseModel):
    confirmed: list[ReviewedFinding] = Field(default_factory=list)
    refuted: list[ReviewedFinding] = Field(default_factory=list)
    uncertain: list[ReviewedFinding] = Field(default_factory=list)
    gate_hits: list[GateHit] = Field(default_factory=list)
    summary: str = ""
    usage: list[Usage] = Field(default_factory=list)
    failed_units: list[str] = Field(default_factory=list)
    # Reasons the review did not fully run (failed lens, budget cap, failed falsifier).
    # A review with incidents must never read as a clean bill of health.
    incidents: list[str] = Field(default_factory=list)
    plan: ReviewPlan | None = None
    wall_seconds: float = 0.0

    @property
    def complete(self) -> bool:
        return not self.incidents and not self.failed_units
