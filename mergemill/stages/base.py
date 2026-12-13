"""Shared stage plumbing: the run context and the bridge to the agent harness.

Since 0.3 the tool-calling loop lives in ``mergemill.harness`` (``Agent``). Each
stage is a thin configuration of a harness agent: a profile (``planner``,
``coder``, ``reviewer``) that selects the model, limits, tools and permission
mode, plus the stage's system prompt. The compaction helpers are re-exported
here for backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config import FactoryConfig
from ..harness.agent import Agent
from ..harness.context import (  # noqa: F401  (re-exported for backward compatibility)
    COMPACTED_PREFIX, HEAD_MESSAGES, MAX_ARG_CHARS, MAX_OLD_TEXT_CHARS, _compact_args, cap_text, compact_history,
    summarize_tool_result,
)
from ..harness.context import wire as _wire  # noqa: F401
from ..llm import LLMClient
from ..tools import Workspace
from ..types import Issue


@dataclass
class RunContext:
    config: FactoryConfig
    issue: Issue
    workspace: Workspace
    llm: LLMClient
    harness: Any = None  # mergemill.harness.Runtime; built on first use if not given


def harness_for(ctx: RunContext):
    """The run's harness Runtime (created lazily, without a trace, if the caller did not pass one)."""
    if ctx.harness is None:
        from ..harness.runtime import Runtime

        ctx.harness = Runtime(ctx.config, ctx.workspace, ctx.llm)
    return ctx.harness


def stage_agent(ctx: RunContext, stage: str, system: str, *, read_only: bool | None = None) -> Agent:
    """A harness agent configured for a factory stage."""
    return harness_for(ctx).agent(stage, system=system, read_only=read_only)


def agent_loop(ctx: RunContext, *, stage: str, system: str, user: str, read_only: bool) -> str:
    """Run a stage agent until the model answers without tool calls; return its final text.

    Kept for backward compatibility: equivalent to ``stage_agent(...).run(user).text``.
    Stops after ``stages.<stage>.max_iterations`` turns; BudgetExceeded propagates.
    """
    return stage_agent(ctx, stage, system, read_only=read_only).run(user).text
