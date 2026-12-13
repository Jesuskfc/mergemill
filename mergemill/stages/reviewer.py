"""Reviewers: adversarial gate before a PR is opened.

``Reviewer`` is a pluggable interface. Two implementations ship with mergemill:

* ``LLMReviewer``: an adversarial model that tries to find defects in the diff
  (a read-only harness agent, profile ``reviewer``).
* ``ExternalCommandReviewer``: runs any command that writes SARIF 2.1.0 and blocks
  on findings at or above a severity. This is the adapter for external review
  systems such as *falsify* (deterministic linters + asymmetric-context agents,
  SARIF output). Configure it in factory.yaml::

      reviewers:
        - type: command
          name: falsify
          command: "falsify review --base {base} --head WORKTREE --out {sarif_dir} --quiet"
          pass_env: [ANTHROPIC_API_KEY]
          block_on: error

  Placeholders: ``{repo}`` repo root, ``{diff}`` path to a unified diff of the
  change, ``{base}`` base branch, ``{sarif}`` path where the tool must write SARIF
  (``{sarif_dir}`` its directory; the file must be named ``review.sarif`` if you use it).

Every reviewer fails closed: unparsable output or a crash counts as a block.
"""

from __future__ import annotations

import json
import re
import shlex
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..config import FactoryConfig, ReviewerSpec
from ..tools import run_command
from ..types import Finding, Issue, ReviewResult, TestReport
from .base import RunContext, stage_agent

SEVERITY_RANK = {"none": 0, "note": 1, "warning": 2, "error": 3}


@dataclass
class ReviewContext:
    run: RunContext
    plan: str
    diff: str
    tests: TestReport
    round: int = 1
    previous_findings: list[Finding] = field(default_factory=list)  # blocking findings of the last round

    @property
    def issue(self) -> Issue:
        return self.run.issue

    @property
    def config(self) -> FactoryConfig:
        return self.run.config


@runtime_checkable
class Reviewer(Protocol):
    name: str

    def review(self, ctx: ReviewContext) -> ReviewResult: ...


# --------------------------------------------------------------------------- LLM
LLM_SYSTEM = """You are an ADVERSARIAL code reviewer. Your job is to find reasons this change
must NOT be merged: bugs, unhandled edge cases, behaviour that does not match the issue,
missing or weak tests, security problems, changes unrelated to the issue.
Assume the author is wrong until you have checked. You may read files with the tools.
Only report real, specific problems; do not nitpick style.

Finish with a single JSON object (and nothing after it):
{"verdict": "approve" | "block",
 "summary": "one paragraph",
 "findings": [{"severity": "error"|"warning"|"note", "file": "path", "line": 1, "message": "..."}]}
Use "block" if there is any finding of severity "error"."""


VERDICT_REMINDER = """Your review did not end with the required JSON object, so it cannot be used.
Reply with ONLY that object, reflecting the review you just wrote, and nothing else:
{"verdict": "approve" | "block", "summary": "one paragraph",
 "findings": [{"severity": "error"|"warning"|"note", "file": "path", "line": 1, "message": "..."}]}"""


def _no_verdict(findings: list[Finding]) -> bool:
    return len(findings) == 1 and findings[0].rule == "reviewer-output"


def parse_verdict(text: str) -> tuple[bool, list[Finding], str]:
    """Extract the trailing JSON verdict. Fails closed (block) if it cannot be parsed."""
    text = text or ""
    decoder = json.JSONDecoder()
    data = None
    for m in re.finditer(r"\{", text):  # keep the LAST object that has a "verdict" key
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "verdict" in obj:
            data = obj
    if data is None:
        return False, [Finding("reviewer output had no parsable JSON verdict", rule="reviewer-output")], ""
    findings = []
    for f in data.get("findings") or []:
        if isinstance(f, dict):
            line = f.get("line")
            findings.append(Finding(message=str(f.get("message", "")), severity=str(f.get("severity", "error")),
                                    file=f.get("file"), line=int(line) if isinstance(line, int) else None))
    has_error = any(f.severity == "error" for f in findings)
    approved = str(data.get("verdict", "")).lower() == "approve" and not has_error
    return approved, findings, str(data.get("summary", ""))


class LLMReviewer:
    def __init__(self, name: str = "llm-adversarial"):
        self.name = name

    def review(self, ctx: ReviewContext) -> ReviewResult:
        tests = "PASSED" if ctx.tests.passed else "FAILED"
        user = (
            f"{ctx.issue.as_prompt()}\n\n## Plan\n{ctx.plan}\n\n## Tests: {tests}\n\n"
            f"## Diff\n```diff\n{ctx.diff[:60_000]}\n```"
        )
        if ctx.previous_findings:
            user += (f"\n\n## Review round {ctx.round}: findings from the previous round\n"
                     "The coder tried to fix these. Check each one again, and look for new problems too.\n"
                     + "\n".join(f.as_markdown() for f in ctx.previous_findings))
        session = stage_agent(ctx.run, "reviewer", LLM_SYSTEM, read_only=True).session()
        text = session.send(user).text
        approved, findings, summary = parse_verdict(text)
        if _no_verdict(findings):
            # Seen in a real run: the model wrote "Verdict: approve" in prose and skipped the
            # JSON, which failed closed and threw away a good change. Ask once for the
            # object alone, in the same conversation, before giving up.
            text = session.send(VERDICT_REMINDER).text
            approved, findings, summary = parse_verdict(text)
        return ReviewResult(self.name, approved, findings, summary)


def blocking_findings(results: list[ReviewResult]) -> list[tuple[str, Finding]]:
    """(reviewer, finding) pairs from reviewers that blocked. A block with no findings gets a stub."""
    out: list[tuple[str, Finding]] = []
    for r in results:
        if r.approved:
            continue
        fs = [f for f in r.findings if f.severity in ("error", "warning")] or r.findings
        out += [(r.reviewer, f) for f in fs] or [(r.reviewer, Finding(r.summary or "blocked without findings"))]
    return out


def polish_findings(results: list[ReviewResult], min_severity: str) -> list[tuple[str, Finding]]:
    """(reviewer, finding) pairs left over by reviewers that approved, at or above ``min_severity``."""
    floor = SEVERITY_RANK.get(min_severity, 99)
    if min_severity == "none":
        return []
    return [(r.reviewer, f) for r in results if r.approved for f in r.findings
            if SEVERITY_RANK.get(f.severity, 0) >= floor]


def review_feedback(results: list[ReviewResult], pairs: list[tuple[str, Finding]] | None = None) -> str:
    """Findings formatted for the coder: those of blocking reviewers, or the given pairs."""
    lines = []
    for reviewer, f in (pairs if pairs is not None else blocking_findings(results)):
        loc = f"{f.file}:{f.line}" if f.file and f.line else (f.file or "(no location)")
        rule = f" [{f.rule}]" if f.rule else ""
        lines.append(f"- [{f.severity}]{rule} {loc}: {f.message} (reviewer: {reviewer})")
    summaries = [] if pairs is not None else [
        f"- {r.reviewer}: {r.summary}" for r in results if not r.approved and r.summary]
    out = "### Findings\n" + "\n".join(lines)
    if summaries:
        out += "\n\n### Reviewer summaries\n" + "\n".join(summaries)
    return out


# ----------------------------------------------------------------------- command
def parse_sarif(data: dict) -> list[Finding]:
    """Read SARIF 2.1.0 results into Findings. Missing level defaults to 'warning' (SARIF spec)."""
    findings = []
    for run in data.get("runs") or []:
        for r in run.get("results") or []:
            loc = ((r.get("locations") or [{}])[0]).get("physicalLocation") or {}
            region = loc.get("region") or {}
            findings.append(Finding(
                message=((r.get("message") or {}).get("text") or "").strip(),
                severity=r.get("level", "warning"),
                file=(loc.get("artifactLocation") or {}).get("uri"),
                line=region.get("startLine"),
                rule=r.get("ruleId"),
            ))
    return findings


def remaining_usd(ctx: ReviewContext) -> float:
    """What is left of the tightest cap (run / issue / day), in USD."""
    guard = ctx.run.llm.guard
    return max(0.0, min(guard.remaining().values()) / ctx.config.budget.usd_to_currency)


def sarif_cost_usd(data: dict) -> float:
    """Spend an external reviewer reports about itself: ``runs[].properties.costUsd``.

    A convention, not part of SARIF: tools that call models (falsify does) put what they
    spent there so the factory can count it against its caps and show it in the cost table.
    """
    total = 0.0
    for run in data.get("runs") or []:
        try:
            total += float((run.get("properties") or {}).get("costUsd") or 0)
        except (TypeError, ValueError):
            pass
    return max(0.0, total)


# ----------------------------------------------------------------------- falsify
class FalsifyReviewer:
    """The built-in review graph (``mergemill.falsify``), run in-process.

    Deterministic linters first, then one finder per file and lens on the diff, then a
    falsifier that reads the whole file and tries to refute each finding. Only findings
    that survive are reported. Its spend is capped by what is left of this run's budget
    and recorded per model in the run's ledger. An incomplete review (provider error,
    cap reached) blocks: "could not review" is never "clean".
    """

    _LEVEL = {"critical": "error", "high": "error", "medium": "warning", "low": "note"}

    def __init__(self, name: str = "falsify", config_path: str | None = None,
                 block_on: str = "error", max_usd: float | None = None, completion: Any = None):
        self.name, self.config_path, self.block_on, self.max_usd = name, config_path, block_on, max_usd
        self._completion = completion  # test seam: replaces litellm.acompletion

    def _load_config(self, root: Path):
        from ..falsify.config import Config

        if self.config_path:
            path = Path(self.config_path)
            return Config.load(path if path.is_absolute() else root / path)
        local = root / "falsify.toml"
        return Config.load(local if local.is_file() else None)

    def review(self, ctx: ReviewContext) -> ReviewResult:
        import asyncio

        from ..falsify.diff import WORKTREE, collect_units
        from ..falsify.graph import review as run_graph
        from ..falsify.pricing import UnknownPriceError

        root = ctx.run.workspace.root
        guard = ctx.run.llm.guard
        guard.check(0)
        rate = ctx.config.budget.usd_to_currency
        cfg = self._load_config(root)
        caps = [cfg.budget.max_usd, remaining_usd(ctx)] + ([self.max_usd] if self.max_usd else [])
        cfg.budget.max_usd = min(caps)

        try:
            units = collect_units(ctx.config.github.base_branch, WORKTREE, ignore_globs=cfg.ignore_globs,
                                  max_files=cfg.budget.max_files, cwd=str(root))
            if not units:
                return ReviewResult(self.name, True, [], "nothing to review")
            result = asyncio.run(run_graph(units, cfg, cwd=str(root), completion=self._completion))
        except UnknownPriceError as e:
            return ReviewResult(self.name, False, [Finding(str(e), rule="falsify/unknown-price")])
        except Exception as e:  # fail closed: a reviewer that crashed did not approve
            return ReviewResult(self.name, False, [Finding(f"falsify failed: {type(e).__name__}: {e}",
                                                           rule="reviewer-crash")])

        for u in result.usage:
            guard.record(stage=f"reviewer:{self.name}", model=u.model, prompt_tokens=u.input_tokens,
                         completion_tokens=u.output_tokens, cost=u.usd * rate)

        findings = []
        for rf in result.confirmed:
            f = rf.finding
            text = f"{f.title}\n\n{f.failure_path}"
            if f.suggested_fix.strip():
                text += f"\n\nSuggested fix: {f.suggested_fix.strip()}"
            findings.append(Finding(text, self._LEVEL.get(rf.severity.value, "warning"), f.file, f.line,
                                    f"falsify/{f.lens}"))
        if result.incidents and cfg.fail_on_incomplete:
            findings.append(Finding("Review incomplete; unreviewed parts:\n" + "\n".join(result.incidents[:40]),
                                    "error", rule="falsify/incomplete-review"))
        threshold = SEVERITY_RANK[self.block_on]
        blocking = [f for f in findings if SEVERITY_RANK.get(f.severity, 3) >= threshold]
        spent = sum(u.usd for u in result.usage) * rate
        return ReviewResult(
            self.name, not blocking, findings,
            f"{len(result.confirmed)} confirmed, {len(result.refuted)} refuted, "
            f"{len(result.gate_hits)} from linters; {len(blocking)} at or above '{self.block_on}'; "
            f"{spent:.4f} {guard.currency}")


class ExternalCommandReviewer:
    """Run an external reviewer command and gate on its SARIF output."""

    def __init__(self, command: str, name: str = "external", sarif_path: str | None = None,
                 block_on: str = "error", timeout: int = 900, pass_env: list[str] | None = None):
        self.command, self.name, self.sarif_path = command, name, sarif_path
        self.block_on, self.timeout = block_on, timeout
        self.pass_env = list(pass_env or [])

    def review(self, ctx: ReviewContext) -> ReviewResult:
        root = ctx.run.workspace.root
        with tempfile.TemporaryDirectory(prefix="mergemill-review-") as tmp:
            diff_path = Path(tmp) / "change.diff"
            diff_path.write_text(ctx.diff, encoding="utf-8")
            sarif = Path(self.sarif_path) if self.sarif_path else Path(tmp) / "review.sarif"
            if not sarif.is_absolute():
                sarif = root / sarif
            guard = ctx.run.llm.guard
            guard.check(0)  # never start an external reviewer on an exhausted budget
            values = {"repo": str(root), "diff": str(diff_path), "sarif": str(sarif),
                      "sarif_dir": str(sarif.parent), "base": ctx.config.github.base_branch,
                      "budget_usd": f"{remaining_usd(ctx):.4f}"}
            argv = [part.format(**values) for part in shlex.split(self.command)]
            res = run_command(argv, root, self.timeout, 8000, pass_env=self.pass_env)
            if not sarif.is_file():
                return ReviewResult(self.name, False, [Finding(
                    f"reviewer command produced no SARIF (exit={res.returncode}): {res.output[-500:]}",
                    rule="reviewer-crash")])
            try:
                data = json.loads(sarif.read_text(encoding="utf-8"))
                findings = parse_sarif(data)
                cost_usd = sarif_cost_usd(data)
                if cost_usd:
                    guard.record(stage=f"reviewer:{self.name}", model=self.name, prompt_tokens=0,
                                 completion_tokens=0, cost=cost_usd * ctx.config.budget.usd_to_currency)
            except (json.JSONDecodeError, AttributeError) as e:
                return ReviewResult(self.name, False, [Finding(f"invalid SARIF: {e}", rule="reviewer-output")])
        threshold = SEVERITY_RANK[self.block_on]
        blocking = [f for f in findings if SEVERITY_RANK.get(f.severity, 3) >= threshold]
        return ReviewResult(self.name, not blocking, findings,
                            f"{len(findings)} finding(s), {len(blocking)} at or above '{self.block_on}'")


def build_reviewers(specs: list[ReviewerSpec]) -> list[Reviewer]:
    out: list[Reviewer] = []
    for s in specs:
        if s.type == "llm":
            out.append(LLMReviewer(name=s.name or "llm-adversarial"))
        elif s.type == "falsify":
            out.append(FalsifyReviewer(name=s.name or "falsify", config_path=s.config,
                                       block_on=s.block_on, max_usd=s.max_usd))
        else:
            out.append(ExternalCommandReviewer(s.command or "", name=s.name or "external",
                                               sarif_path=s.sarif_path, block_on=s.block_on, timeout=s.timeout,
                                               pass_env=s.pass_env))
    return out
