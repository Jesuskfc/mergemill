"""Tester: run the configured test commands (deterministic, no LLM), on the host or in the sandbox."""

from __future__ import annotations

import shlex

from ..sandbox import execute
from ..tools import CommandResult
from .base import RunContext


def run_tests(ctx: RunContext) -> list[CommandResult]:
    cfg = ctx.config
    results = []
    for cmd in cfg.tests.commands:
        res = execute(shlex.split(cmd), ctx.workspace.root, cfg.tests.timeout,
                      cfg.workspace.max_tool_output_chars, cfg.sandbox)
        results.append(res)
    return results


def failure_report(results: list[CommandResult]) -> str:
    return "\n\n".join(f"$ {r.command}\nexit={r.returncode}\n{r.output}" for r in results if not r.ok)
