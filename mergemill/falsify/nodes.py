"""The three agent nodes. Everything else in this package is plumbing."""

from __future__ import annotations

from pydantic import BaseModel, Field

from .config import Config
from .diff import read_full_file, touched_lines
from .gates import gate_context
from .llm import Client
from .lenses import FALSIFIER_SYSTEM, FINDER_SYSTEM, LENSES, SYNTH_SYSTEM
from .models import Finding, FileUnit, GateHit, Rebuttal, ReviewedFinding, Verdict


class _FindingList(BaseModel):
    findings: list[Finding] = Field(default_factory=list)


class SynthOut(BaseModel):
    summary: str = ""
    root_causes: list[str] = Field(default_factory=list)
    merge_recommendation: str = "approve"


async def find(
    client: Client,
    unit: FileUnit,
    lens: str,
    gate_hits: list[GateHit],
    cfg: Config,
) -> list[Finding]:
    """Node: one file, one lens, clean context.

    Nothing from any other file is in this context. That isolation is the
    whole point — a fresh context cannot drift from a goal it was given
    four hundred turns ago.
    """
    instructions = LENSES.get(lens)
    if not instructions:
        return []

    user = f"""FILE: {unit.path}
LANGUAGE: {unit.language}
LENS: {lens}

{instructions}

STATIC ANALYSIS ALREADY REPORTED (do not repeat any of it):
{gate_context(unit.path, gate_hits)}

DIFF:
```diff
{unit.diff}
```

Return at most {cfg.budget.max_findings_per_file} findings, highest severity first."""

    out = await client.json_call(
        node=f"finder:{lens}",
        model=cfg.models.finder,
        system=FINDER_SYSTEM,
        user=user,
        schema=_FindingList,
        max_tokens=4000,
    )

    # Cheap deterministic filters, applied before anything expensive runs.
    valid_lines = touched_lines(unit)
    kept: list[Finding] = []
    for f in out.findings:
        f.file = unit.path
        f.lens = lens
        if not f.failure_path.strip():
            continue  # no concrete failure path -> not a finding
        if valid_lines and f.line not in valid_lines:
            # Nearest touched line, or drop it: findings about untouched
            # code are somebody else's PR.
            near = [l for l in valid_lines if abs(l - f.line) <= 3]
            if not near:
                continue
            f.line = min(near, key=lambda l: abs(l - f.line))
        kept.append(f)

    return kept[: cfg.budget.max_findings_per_file]


async def falsify(
    client: Client,
    finding: Finding,
    unit: FileUnit,
    cfg: Config,
    cwd: str | None = None,
) -> ReviewedFinding:
    """Node: try to destroy one finding. Sits on the edge before the report.

    Asymmetric context is the mechanism: the falsifier reads the whole file,
    the finder only read the diff.
    """
    full = read_full_file(unit.path, cwd=cwd) or "(file unavailable; judge from the diff alone)"

    user = f"""FINDING UNDER EXAMINATION
file: {finding.file}
line: {finding.line}
lens: {finding.lens}
severity claimed: {finding.severity.value}
title: {finding.title}
body: {finding.body}
claimed failure path: {finding.failure_path}

THE DIFF THE FINDER SAW:
```diff
{unit.diff}
```

THE COMPLETE FILE (line-numbered) — the finder did NOT see this:
```
{full}
```

Try to refute the finding. Cite lines."""

    try:
        rebuttal = await client.json_call(
            node="falsifier",
            model=cfg.models.falsifier,
            system=FALSIFIER_SYSTEM,
            user=user,
            schema=Rebuttal,
            max_tokens=2000,
        )
    except Exception as exc:  # a failed falsifier must never auto-confirm
        rebuttal = Rebuttal(
            verdict=Verdict.UNCERTAIN,
            reasoning=f"falsifier node failed: {exc}",
            evidence=[],
        )

    # A verdict with no evidence is downgraded. This closes the obvious
    # degenerate strategy of confirming everything to look thorough.
    if rebuttal.verdict is Verdict.CONFIRMED and not rebuttal.evidence:
        rebuttal = rebuttal.model_copy(
            update={
                "verdict": Verdict.UNCERTAIN,
                "reasoning": rebuttal.reasoning + " [downgraded: no evidence cited]",
            }
        )

    return ReviewedFinding(finding=finding, rebuttal=rebuttal)


async def synthesize(
    client: Client, confirmed: list[ReviewedFinding], cfg: Config
) -> SynthOut:
    """Node: the one place that legitimately needs the complete set."""
    if not confirmed:
        return SynthOut(
            summary="No confirmed findings. Every candidate was refuted by the falsifier or caught deterministically.",
            merge_recommendation="approve",
        )

    lines = []
    for rf in sorted(confirmed, key=lambda r: r.severity.rank):
        lines.append(
            f"- [{rf.severity.value}] {rf.finding.anchor} ({rf.finding.lens}) "
            f"{rf.finding.title} :: {rf.finding.failure_path}"
        )

    return await client.json_call(
        node="synth",
        model=cfg.models.synth,
        system=SYNTH_SYSTEM,
        user="CONFIRMED FINDINGS:\n" + "\n".join(lines),
        schema=SynthOut,
        max_tokens=1500,
    )
