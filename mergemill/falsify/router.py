"""classify-and-act.

A model may *judge*, but the routing itself is ordinary code: the same input
takes the same path every time. No surprise decisions buried inside a model's
head, and no API call needed for a decision that metadata already answers.
"""

from __future__ import annotations

import fnmatch
import re

from .config import Config
from .models import Depth, FileUnit, ReviewPlan

# Substrings in *added* lines that escalate a change regardless of its size.
DANGER_TOKENS = [
    "eval(", "exec(", "pickle.loads", "yaml.load(", "os.system",
    "subprocess", "shell=True", "innerHTML", "dangerouslySetInnerHTML",
    "verify=False", "rejectUnauthorized", "md5", "sha1(",
    "SECRET", "PRIVATE_KEY", "password", "token=", "AWS_",
    "DROP TABLE", "ALTER TABLE", "chmod 777", "--no-verify",
    "CORS", "Access-Control-Allow-Origin", "* as any", "@ts-ignore",
    "# type: ignore", "# noqa", "eslint-disable",
]

LENS_TRIGGERS: dict[str, list[str]] = {
    "concurrency": ["async ", "await ", "Thread", "goroutine", "Promise.all",
                    "asyncio", "mutex", "Lock(", "transaction"],
    "perf": ["for ", "while ", "SELECT ", "JOIN ", "filter(", ".map(",
             "range(", "N+1"],
    "api-contract": ["def ", "class ", "export ", "interface ", "@app.",
                     "@router.", "openapi", "schema"],
    "tests": ["test_", "describe(", "it(", "assert", "expect("],
}


def _matches_any(path: str, globs: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, g) for g in globs)


def _added_text(units: list[FileUnit]) -> str:
    out = []
    for u in units:
        for ln in u.diff.splitlines():
            if ln.startswith("+") and not ln.startswith("+++"):
                out.append(ln[1:])
    return "\n".join(out)


def route(units: list[FileUnit], cfg: Config) -> ReviewPlan:
    if not units:
        return ReviewPlan(depth=Depth.SKIP, lenses=[], reason="no reviewable files")

    churn = sum(u.churn for u in units)
    high_risk = [u.path for u in units if _matches_any(u.path, cfg.high_risk_globs)]
    added = _added_text(units)
    danger = sorted({t for t in DANGER_TOKENS if t.lower() in added.lower()})

    lenses = set(cfg.lenses)
    for lens, triggers in LENS_TRIGGERS.items():
        if any(t in added for t in triggers):
            lenses.add(lens)

    if high_risk or danger:
        reason = "high-risk paths: " + ", ".join(high_risk[:3]) if high_risk else ""
        if danger:
            reason = (reason + "; " if reason else "") + "risky tokens: " + ", ".join(danger[:5])
        return ReviewPlan(
            depth=Depth.AUDIT,
            lenses=sorted(lenses | {"security", "correctness"}),
            reason=reason,
        )

    if churn <= 25 and len(units) <= 2:
        return ReviewPlan(
            depth=Depth.QUICK,
            lenses=["correctness"],
            reason=f"small change ({churn} lines, {len(units)} file(s))",
        )

    return ReviewPlan(
        depth=Depth.STANDARD,
        lenses=sorted(lenses),
        reason=f"{churn} lines across {len(units)} files",
    )


def lenses_for(unit: FileUnit, plan: ReviewPlan) -> list[str]:
    """Not every lens applies to every file. Skipping one is free money."""
    if unit.language in ("json", "yaml", "toml"):
        return [l for l in plan.lenses if l in ("security", "api-contract")] or ["security"]
    if re.search(r"(^|/)(tests?|spec)/|_test\.|\.test\.|\.spec\.", unit.path):
        return [l for l in plan.lenses if l in ("correctness", "tests")] or ["correctness"]
    return plan.lenses
