"""The agent runtime: one model, one system prompt, a set of tools, limits, and a tool-calling loop.

Works with any model LiteLLM supports. The loop:

1. compacts old tool turns (deterministic, no model call), then calls the model
   through the budget-aware ``LLMClient`` (pre-flight cap check, cost recorded);
2. if the reply has tool calls, each one goes through: availability -> argument
   validation -> permission policy -> pre_tool hooks -> (ask the user) -> the
   tool -> post_tool hooks, and the (capped) result goes back to the model;
3. if the reply has no tool calls, that text is the final answer.

Robustness: malformed or schema-violating arguments, unknown tools, denied calls
and crashing tools all come back to the model as ``ERROR: ...`` tool results so it
can recover. An empty reply gets one nudge (``harness.empty_response_retries``).
Models that write a tool call as a bare JSON object in their text (common with
small local models) are understood too (``harness.text_tool_calls``).
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any

from ..budget import BudgetExceeded
from ..llm import LLMClient, ToolCall, UnknownPriceError
from ..tools import ToolError, Workspace, WorkspaceViolation
from .budget import BudgetSlice, budget_usage, remaining_budget
from .context import cap_text, compact_history, wire
from .hooks import HookEvent, HookOutcome, Hooks
from .instructions import Skill, compose_system_prompt
from .permissions import PermissionPolicy
from .tools import Tool, ToolRegistry, object_schema
from .trace import Tracer

log = logging.getLogger(__name__)

EMPTY_NUDGE = "Your last reply was empty. Continue: call a tool, or reply with your final answer."
SUBAGENT_SYSTEM = """You are a subagent working for another agent. Complete the task below with your tools.
Your final reply (without tool calls) is the only thing the parent agent will see, so make it a complete,
concise answer: findings, file paths and line numbers where relevant. Do not ask questions back."""


@dataclass
class AgentLimits:
    max_iterations: int = 25  # model calls per message
    max_output_tokens: int = 4000
    temperature: float | None = None
    params: dict = field(default_factory=dict)  # extra LiteLLM params (api_base, ...)
    keep_last_turns: int = 6
    max_tool_result_chars: int = 8000
    empty_response_retries: int = 1
    text_tool_calls: bool = True
    budget_warning_ratio: float = 0.8


@dataclass
class SubagentSettings:
    enabled: bool = False
    max_depth: int = 1
    models: list[str] = field(default_factory=list)
    default_model: str | None = None
    max_budget_fraction: float = 0.5
    max_iterations: int = 15


@dataclass
class AgentResult:
    text: str
    reason: str  # done | max_iterations | budget | empty
    iterations: int = 0
    tool_calls: int = 0
    cost: float = 0.0  # this agent and its subagents, in the configured currency
    denials: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.reason == "done"


def parse_text_tool_call(content: str | None, names: list[str]) -> tuple[str, dict] | None:
    """A tool call written as a bare JSON object (optionally fenced) in the reply text, or None."""
    s = (content or "").strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    if m:
        s = m.group(1)
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("tool")
    args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if isinstance(name, str) and name in names and isinstance(args, dict):
        return name, args
    return None


class Agent:
    """A model + system prompt + tools + permissions + hooks + limits. Call ``run(task)``."""

    def __init__(self, *, name: str, model: str, llm: LLMClient, system: str = "",
                 registry: ToolRegistry | None = None, tools: list[str] | None = None,
                 policy: PermissionPolicy | None = None, hooks: Hooks | None = None,
                 limits: AgentLimits | None = None, tracer: Tracer | None = None,
                 workspace: Workspace | None = None, instructions: str = "",
                 skills: dict[str, Skill] | None = None, subagents: SubagentSettings | None = None,
                 depth: int = 0, stage: str | None = None, run_id: str = "",
                 shared: dict | None = None, budget_scope: str | None = None, parent: str | None = None):
        self.name, self.model, self.llm = name, model, llm
        self.stage = stage or name  # accounting label in the ledger
        self.base_system = system
        self.workspace = workspace
        self.policy = policy or PermissionPolicy("auto", workspace=workspace)
        self.hooks = hooks or Hooks()
        self.limits = limits or AgentLimits()
        self.tracer = tracer or Tracer(None)
        self.instructions = instructions
        self.skills = dict(skills or {})
        self.subagents = subagents or SubagentSettings()
        self.depth, self.run_id, self.parent = depth, run_id, parent
        self.shared = shared if shared is not None else {}
        self.shared.setdefault("warned", set())
        self.budget_scope = budget_scope
        self.registry = registry or ToolRegistry()
        self._children = 0
        self._child_cost = 0.0  # spend of the subagents spawned during the current message
        self.tools = self._build_tool_view(tools)
        self.system_prompt = compose_system_prompt(system, instructions, self.skills if "load_skill" in self.tools
                                                   else None)

    # ------------------------------------------------------------ tool view
    def _build_tool_view(self, names: list[str] | None) -> ToolRegistry:
        wanted = self.registry.names() if names is None else list(names)
        view = ToolRegistry()
        for n in wanted:
            t = self.registry.get(n)
            if t is not None and self.policy.exposes(t):
                view.register(t)
        if self.skills and (names is None or "load_skill" in names):
            t = self._load_skill_tool()
            if self.policy.exposes(t):
                view.register(t, replace=True)
        sub = self.subagents
        if sub.enabled and self.depth < sub.max_depth and (names is None or "spawn_agent" in names):
            t = self._spawn_tool()
            if self.policy.exposes(t):
                view.register(t, replace=True)
        return view

    def _load_skill_tool(self) -> Tool:
        def load_skill(name: str) -> str:
            skill = self.skills.get(name)
            if skill is None:
                raise ToolError(f"unknown skill '{name}'. Available: {', '.join(self.skills) or 'none'}")
            return f"# Skill: {skill.name}\n\n{skill.body()}"
        return Tool("load_skill", "Load the full text of one of the project skills listed in the system prompt.",
                    object_schema({"name": {"type": "string", "enum": list(self.skills),
                                            "description": "Skill name"}}, ["name"]),
                    load_skill, "read")

    def _spawn_tool(self) -> Tool:
        sub = self.subagents
        return Tool(
            "spawn_agent",
            "Delegate a self-contained task to a subagent with a fresh context and its own budget slice. "
            "Returns only the subagent's final answer. Use it for broad searches or side investigations "
            "that would otherwise fill your context.",
            object_schema({
                "task": {"type": "string", "description": "Complete instructions; the subagent sees nothing else"},
                "model": {"type": "string", "description": "Model for the subagent (default: "
                          f"{sub.default_model or 'same as yours'})"
                          + (f"; allowed: {sub.models}" if sub.models else "")},
                "tools": {"type": "array", "items": {"type": "string"},
                          "description": "Subset of your tools for the subagent (default: your tools)"},
                "budget": {"type": "number", "description": "Max spend for the subagent, in the run currency"},
                "max_iterations": {"type": "integer", "minimum": 1},
            }, ["task"]),
            self._spawn, "read")

    # ------------------------------------------------------------ public API
    def run(self, task: str) -> AgentResult:
        """Run one task in a fresh context and return the final answer."""
        return Session(self).send(task)

    def session(self) -> "Session":
        """A conversation that keeps its history between ``send`` calls (used by ``mergemill chat``)."""
        return Session(self)

    # ------------------------------------------------------------ internals
    def _event(self, type: str, **data: Any) -> None:
        self.tracer.event(type, agent=self.name, depth=self.depth, **data)

    def _hook(self, event: str, **kw: Any) -> HookOutcome:
        ev = HookEvent(event=event, agent=self.name, depth=self.depth, run_id=self.run_id, **kw)

        def on_result(name: str, out: HookOutcome) -> None:
            self._event("hook", event=event, hook=name, tool=kw.get("tool"), blocked=out.blocked,
                        message=out.message)
        return self.hooks.run(ev, on_result)

    def _check_budget_warning(self) -> None:
        for scope, spent, limit in budget_usage(self.llm.guard):
            if limit <= 0 or scope in self.shared["warned"] or spent / limit < self.limits.budget_warning_ratio:
                continue
            self.shared["warned"].add(scope)
            info = {"scope": scope, "spent": round(spent, 6), "limit": limit, "ratio": round(spent / limit, 4)}
            log.warning("[%s] budget warning: %s at %.0f%% (%.4f of %.4f)", self.name, scope,
                        100 * spent / limit, spent, limit)
            self._event("budget_warning", **info)
            self._hook("on_budget_warning", budget=info)

    def _deny(self, session: "Session", tool: str, reason: str, source: str) -> str:
        msg = f"{tool}: {reason}"
        session.denials.append(msg)
        if self.workspace is not None:
            self.workspace.violations.append(msg)
        log.warning("[%s] denied %s (%s): %s", self.name, tool, source, reason)
        return f"ERROR: {reason}" if source in ("path", "command") else f"ERROR: permission denied: {reason}"

    def _execute(self, session: "Session", tc: ToolCall) -> str:
        name, args = tc.name, tc.arguments
        self._event("tool_call", tool=name, id=tc.id, args=args)
        tool = self.tools.get(name)
        if tool is None:
            hidden = self.registry.get(name) is not None or name in ("load_skill", "spawn_agent")
            self._event("permission", tool=name, allowed=False, source="unavailable",
                        reason="not exposed to this agent" if hidden else "unknown tool")
            return f"ERROR: unknown or unavailable tool '{name}'"
        if not isinstance(args, dict) or "_raw" in args:
            raw = args.get("_raw") if isinstance(args, dict) else args
            return f"ERROR: arguments for {name} are not a valid JSON object: {str(raw)[:200]}"
        err = tool.validate(args)
        if err:
            return f"ERROR: bad arguments for {name}: {err}"

        decision = self.policy.decide(tool, args)
        if not decision.allowed:
            self._event("permission", tool=name, allowed=False, source=decision.source, reason=decision.reason)
            return self._deny(session, name, decision.reason, decision.source)
        pre = self._hook("pre_tool", tool=name, side_effect=tool.side_effect, args=args)
        if pre.blocked:
            self._event("permission", tool=name, allowed=False, source="hook", reason=pre.message)
            return self._deny(session, name, f"blocked by pre_tool hook: {pre.message}", "hook")
        if decision.needs_ask:
            decision = self.policy.confirm(tool, args, self.name)
            if not decision.allowed:
                self._event("permission", tool=name, allowed=False, source="user", reason=decision.reason)
                return self._deny(session, name, decision.reason, "user")
        self._event("permission", tool=name, allowed=True, source=decision.source or "policy",
                    reason=decision.reason)

        t0 = time.monotonic()
        try:
            out = tool.handler(**args)
            out = out if isinstance(out, str) else str(out)
        except WorkspaceViolation as e:
            out = self._deny(session, name, str(e), "path")
        except ToolError as e:
            out = f"ERROR: {e}"
        except TypeError as e:
            out = f"ERROR: bad arguments for {name}: {e}"
        except (BudgetExceeded, KeyboardInterrupt):
            raise
        except Exception as e:  # a crashing tool must not crash the run
            log.exception("[%s] tool %s crashed", self.name, name)
            out = f"ERROR: tool {name} failed: {type(e).__name__}: {e}"
        post = self._hook("post_tool", tool=name, side_effect=tool.side_effect, args=args, result=out)
        if post.message:
            out += f"\n[post_tool hook]\n{post.message}"
        self._event("tool_result", tool=name, id=tc.id, result=out,
                    duration_ms=int((time.monotonic() - t0) * 1000))
        log.debug("[%s] tool %s(%s) -> %s", self.name, name, list(args), out[:200])
        return out

    def _spawn(self, task: str, model: str | None = None, tools: list[str] | None = None,
               budget: float | None = None, max_iterations: int | None = None) -> str:
        sub = self.subagents
        if self.depth >= sub.max_depth:
            raise ToolError(f"subagent depth limit reached (max_depth={sub.max_depth})")
        model = model or sub.default_model or self.model
        if sub.models and model not in sub.models and model != self.model:
            raise ToolError(f"model '{model}' is not allowed for subagents. Allowed: {sub.models}")
        mine = [n for n in self.tools.names() if n != "spawn_agent"]
        if tools is None:
            child_tools = mine
        else:
            unknown = [t for t in tools if t not in self.tools.names()]
            if unknown:
                raise ToolError(f"subagent tools must be a subset of yours; unknown: {unknown}")
            child_tools = list(tools)
        cap = remaining_budget(self.llm.guard) * sub.max_budget_fraction
        limit = cap if budget is None else min(float(budget), cap)
        if limit <= 0:
            raise ToolError("no budget left for a subagent")
        self._children += 1
        child_name = f"{self.name}.sub{self._children}"
        scope = f"agent:{child_name}"
        child_llm = LLMClient(self.llm.config, BudgetSlice(self.llm.guard, limit, scope), self.llm.backend)
        iters = min(max_iterations or sub.max_iterations, sub.max_iterations)
        child = Agent(name=child_name, model=model, llm=child_llm, system=SUBAGENT_SYSTEM,
                      registry=self.registry, tools=child_tools, policy=self.policy.child(),
                      hooks=self.hooks, limits=replace(self.limits, max_iterations=iters),
                      tracer=self.tracer, workspace=self.workspace, instructions=self.instructions,
                      skills=self.skills, subagents=sub, depth=self.depth + 1, stage=f"{self.stage}/sub",
                      run_id=self.run_id, shared=self.shared, budget_scope=scope, parent=self.name)
        try:
            res = child.run(task)
        except UnknownPriceError as e:
            raise ToolError(str(e)) from None
        self._child_cost += res.cost
        return res.text or "(the subagent gave no answer)"


class Session:
    """The message history of one agent conversation."""

    def __init__(self, agent: Agent):
        self.agent = agent
        self.messages: list[dict] = [{"role": "system", "content": agent.system_prompt}]
        self.denials: list[str] = []
        self.cost = 0.0
        self._ids = 0

    def _next_id(self) -> str:
        self._ids += 1
        return f"call_{self.agent.depth}_{self._ids}"

    def send(self, text: str) -> AgentResult:
        a = self.agent
        first = len(self.messages) == 1
        self.messages.append({"role": "user", "content": text})
        if first:
            a._event("agent_start", model=a.model, stage=a.stage, parent=a.parent, mode=a.policy.mode,
                     tools=a.tools.names(), system=a.system_prompt, task=text)
        else:
            a._event("user_message", content=text)
        a._child_cost = 0.0
        try:
            result = self._loop()
        except BudgetExceeded as e:
            a._event("agent_end", reason="budget_exceeded", text=str(e), iterations=None, cost=self.cost)
            a._hook("on_stop", text=str(e), reason="budget_exceeded")
            raise
        result.cost = self.cost + a._child_cost
        result.denials = list(self.denials)
        a._event("agent_end", reason=result.reason, text=result.text, iterations=result.iterations,
                 tool_calls=result.tool_calls, cost=result.cost)
        a._hook("on_stop", text=result.text, reason=result.reason)
        return result

    def _loop(self) -> AgentResult:
        a, lim = self.agent, self.agent.limits
        specs = a.tools.specs() or None
        names = a.tools.names()
        last_text, nudges, n_calls, i = "", 0, 0, 0
        try:
            for i in range(1, lim.max_iterations + 1):
                compact_history(self.messages, lim.keep_last_turns)
                t0 = time.monotonic()
                res = a.llm.chat(stage=a.stage, messages=wire(self.messages), tools=specs, model=a.model,
                                 max_output_tokens=lim.max_output_tokens, temperature=lim.temperature,
                                 params=lim.params)
                self.cost += res.cost or 0.0
                a._event("llm_response", model=a.model, content=res.content,
                         tool_calls=[{"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                                     for tc in res.tool_calls],
                         prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
                         cost=res.cost, billed_usd=res.billed_usd,
                         duration_ms=int((time.monotonic() - t0) * 1000))
                a._check_budget_warning()
                calls = [ToolCall(tc.id or self._next_id(), tc.name, tc.arguments) for tc in res.tool_calls]
                content = res.content
                if not calls and lim.text_tool_calls and names:
                    parsed = parse_text_tool_call(content, names)
                    if parsed:
                        calls, content = [ToolCall(self._next_id(), parsed[0], parsed[1])], ""
                last_text = res.content or last_text
                if not calls:
                    if not (res.content or "").strip() and nudges < lim.empty_response_retries:
                        nudges += 1
                        self.messages.append({"role": "user", "content": EMPTY_NUDGE})
                        continue
                    self.messages.append({"role": "assistant", "content": res.content or ""})
                    reason = "done" if (res.content or "").strip() else "empty"
                    return AgentResult(res.content or "", reason, i, n_calls)
                self.messages.append({
                    "role": "assistant",
                    "content": content or "",
                    "tool_calls": [{"id": tc.id, "type": "function",
                                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                                   for tc in calls],
                })
                for tc in calls:
                    n_calls += 1
                    out = a._execute(self, tc)
                    self.messages.append({"role": "tool", "tool_call_id": tc.id,
                                          "content": cap_text(out, lim.max_tool_result_chars)})
        except BudgetExceeded as e:
            if a.budget_scope and e.scope == a.budget_scope:  # our own slice ran out: stop, keep what we have
                log.warning("[%s] %s", a.name, e)
                return AgentResult(f"{last_text}\n\n[stopped: {e}]".strip(), "budget", i, n_calls)
            raise
        log.warning("[%s] reached max_iterations=%d", a.name, lim.max_iterations)
        return AgentResult(last_text + f"\n\n[stopped after {lim.max_iterations} iterations]", "max_iterations",
                           lim.max_iterations, n_calls)
