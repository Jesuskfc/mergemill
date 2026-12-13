"""Runtime: builds harness Agents from ``factory.yaml`` for one repository and one run.

It owns what agents of the same run share: the workspace, the budget-aware LLM
client, the tool registry, hooks, project instructions, skills and the trace.
``Runtime.agent(profile)`` returns an Agent configured for a profile:

* ``planner`` / ``coder`` / ``reviewer``: the factory stages (model and limits from ``stages:``)
* ``agent``: ``mergemill agent`` / ``mergemill chat`` (model and limits from ``harness.agent``)
* any other name: like ``agent``, with its own ``harness.permissions.<name>``
"""

from __future__ import annotations

import uuid
from pathlib import Path

from ..budget import BudgetGuard, SpendStore
from ..config import STAGE_PROFILES, ConfigError, FactoryConfig, find_config, load_config, parse_config
from ..llm import Backend, LLMClient
from ..tools import Workspace
from .agent import Agent, AgentLimits, SubagentSettings
from .builtins import BUILTIN_TOOLS, default_registry
from .hooks import Hooks
from .instructions import discover_skills, load_instructions
from .permissions import AskFn, PermissionPolicy, console_ask
from .tools import ToolRegistry
from .trace import Tracer, trace_file

RESERVED_TOOLS = set(BUILTIN_TOOLS) | {"load_skill", "spawn_agent"}

DEFAULT_AGENT_SYSTEM = """You are a coding agent working in a local repository through tools.
- Explore before you change anything: use search_code and read_file (with start_line/end_line for big files).
- Make the smallest change that fully does the task. Keep the existing style.
- If you are allowed to run commands, run the tests that cover your change.
- Some tool calls may be denied by the permission policy or the user; adapt instead of retrying the same call.
- When you are done, reply WITHOUT tool calls with a short answer: what you found or changed, and where."""


class Runtime:
    def __init__(self, config: FactoryConfig, workspace: Workspace, llm: LLMClient, *,
                 tracer: Tracer | None = None, registry: ToolRegistry | None = None,
                 hooks: Hooks | None = None, ask: AskFn | None = None, run_id: str = ""):
        hcfg = config.harness
        self.config, self.workspace, self.llm = config, workspace, llm
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.tracer = tracer or Tracer(None)
        self.ask = ask or console_ask
        clash = [t.name for t in hcfg.tools if t.name in RESERVED_TOOLS]
        if clash:
            raise ConfigError(f"harness.tools: these names are reserved for built-in tools: {clash}")
        self.registry = registry or default_registry(workspace, hcfg.tools)
        try:
            self.hooks = hooks or Hooks.from_config(hcfg.hooks, cwd=workspace.root)
        except ValueError as e:
            raise ConfigError(str(e)) from e
        self.instructions = load_instructions(workspace.root, hcfg.instructions, hcfg.max_instructions_chars)
        skills_dir = (workspace.root / hcfg.skills_dir).resolve() if hcfg.skills_dir else None
        if skills_dir is not None and not skills_dir.is_relative_to(workspace.root):
            raise ConfigError(f"harness.skills_dir must be inside the repository: {hcfg.skills_dir}")
        self.skills = discover_skills(skills_dir)
        self.shared: dict = {"warned": set()}

    # ------------------------------------------------------------ construction
    @classmethod
    def for_repo(cls, repo: str | Path, *, config: FactoryConfig | None = None, config_path: str | Path | None = None,
                 backend: Backend | None = None, store: SpendStore | None = None, run_id: str | None = None,
                 issue_key: str | None = None, ask: AskFn | None = None, trace: bool | None = None) -> "Runtime":
        """Everything needed to run agents on ``repo``: config (factory.yaml if present), ledger, trace."""
        root = Path(repo).resolve()
        if config is None:
            path = find_config(root, config_path)
            config = load_config(path) if (config_path or path.is_file()) else parse_config({})
        run_id = run_id or uuid.uuid4().hex[:12]
        store = store or SpendStore(config.budget.db_path)
        guard = BudgetGuard(config.budget, store, issue_key or f"{root.name}#agent-{run_id}", run_id)
        workspace = Workspace(root, config.workspace, sandbox=config.sandbox)
        return cls(config, workspace, LLMClient(config, guard, backend), ask=ask, run_id=run_id,
                   tracer=make_tracer(config, root, run_id, enabled=trace))

    # ------------------------------------------------------------ agents
    def limits_for(self, profile: str) -> tuple[str, AgentLimits]:
        cfg, h = self.config, self.config.harness
        if profile in STAGE_PROFILES:
            s = cfg.stage(profile)
            model, it, out, temp, params = cfg.model_for(profile), s.max_iterations, s.max_output_tokens, \
                s.temperature, dict(s.params)
        else:
            a = h.agent
            model, it, out, temp, params = a.model or cfg.models.default, a.max_iterations, a.max_output_tokens, \
                a.temperature, dict(a.params)
        return model, AgentLimits(max_iterations=it, max_output_tokens=out, temperature=temp, params=params,
                                  keep_last_turns=cfg.context.keep_last_turns,
                                  max_tool_result_chars=cfg.context.max_tool_result_chars,
                                  empty_response_retries=h.empty_response_retries,
                                  text_tool_calls=h.text_tool_calls, budget_warning_ratio=h.budget_warning_ratio)

    def policy_for(self, profile: str, mode: str | None = None) -> PermissionPolicy:
        h = self.config.harness
        return PermissionPolicy.from_config(h.permission(profile), mode or h.mode_for(profile), self.workspace,
                                            self.ask)

    def agent(self, profile: str = "agent", *, system: str | None = None, name: str | None = None,
              model: str | None = None, mode: str | None = None, tools: list[str] | None = None,
              max_iterations: int | None = None, read_only: bool | None = None) -> Agent:
        h = self.config.harness
        default_model, limits = self.limits_for(profile)
        if max_iterations:
            limits.max_iterations = max_iterations
        if read_only:
            mode = "readonly"
            if tools is None:  # only read tools are offered (plus skills/subagents when enabled)
                tools = [t.name for t in self.registry if t.side_effect == "read"] + ["load_skill", "spawn_agent"]
        policy = self.policy_for(profile, mode)
        sub = h.subagents
        subagents = SubagentSettings(enabled=profile in sub.enabled_for and sub.max_depth > 0,
                                     max_depth=sub.max_depth, models=list(sub.models),
                                     default_model=sub.default_model, max_budget_fraction=sub.max_budget_fraction,
                                     max_iterations=sub.max_iterations)
        return Agent(name=name or profile, model=model or default_model, llm=self.llm,
                     system=system if system is not None else DEFAULT_AGENT_SYSTEM,
                     registry=self.registry, tools=tools, policy=policy, hooks=self.hooks, limits=limits,
                     tracer=self.tracer, workspace=self.workspace, instructions=self.instructions,
                     skills=self.skills, subagents=subagents, stage=profile, run_id=self.run_id,
                     shared=self.shared)

    def close(self) -> None:
        self.tracer.close()


def make_tracer(config: FactoryConfig, root: Path, run_id: str, enabled: bool | None = None) -> Tracer:
    on = config.harness.trace if enabled is None else enabled
    return Tracer(trace_file(root, config.harness.trace_dir, run_id), run_id) if on else Tracer(None, run_id)

