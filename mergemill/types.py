"""Small shared data types."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Issue:
    number: int
    title: str
    body: str = ""
    url: str = ""
    labels: list[str] = field(default_factory=list)

    def as_prompt(self) -> str:
        return f"Issue #{self.number}: {self.title}\n\n{self.body or '(no description)'}"


@dataclass
class Finding:
    message: str
    severity: str = "error"  # error | warning | note
    file: str | None = None
    line: int | None = None
    rule: str | None = None

    def as_markdown(self) -> str:
        loc = f"`{self.file}:{self.line}`" if self.file and self.line else (f"`{self.file}`" if self.file else "")
        rule = f" [{self.rule}]" if self.rule else ""
        return f"- **{self.severity}**{rule} {loc} {self.message}".replace("  ", " ")


@dataclass
class ReviewResult:
    reviewer: str
    approved: bool
    findings: list[Finding] = field(default_factory=list)
    summary: str = ""


@dataclass
class TestReport:
    __test__ = False  # not a pytest class
    passed: bool
    attempts: int
    results: list = field(default_factory=list)  # list[CommandResult] of the last attempt
