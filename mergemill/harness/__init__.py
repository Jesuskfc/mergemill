"""The mergemill agent harness: a model-agnostic agent runtime.

One runtime for any model LiteLLM supports, with a tool registry, a permission
policy, hooks, project instructions and skills, subagents with budget slices,
JSONL traces and deterministic replay. The factory stages (planner, coder,
reviewer) are thin configurations of harness agents; you can also use it directly::

    from mergemill.harness import Runtime

    rt = Runtime.for_repo(".", run_id="demo")
    agent = rt.agent("agent", model="ollama/qwen2.5-coder:32b", mode="readonly")
    result = agent.run("Where is the retry logic for HTTP calls?")
    print(result.text, result.cost)
"""

from .agent import Agent, AgentLimits, AgentResult, Session, SubagentSettings, parse_text_tool_call
from .budget import BudgetSlice
from .builtins import BUILTIN_TOOLS, READ_TOOLS, default_registry, workspace_tools
from .context import cap_text, compact_history
from .hooks import HookBlocked, HookEvent, HookOutcome, Hooks, ShellHook
from .instructions import Skill, discover_skills, load_instructions
from .permissions import Decision, PermissionPolicy, console_ask
from .runtime import DEFAULT_AGENT_SYSTEM, Runtime, make_tracer
from .tools import Tool, ToolRegistry, command_tool, object_schema, schema_from_signature
from .trace import ReplayBackend, ReplayError, Tracer, compare_traces, format_trace, read_trace

__all__ = [
    "Agent", "AgentLimits", "AgentResult", "Session", "SubagentSettings", "parse_text_tool_call",
    "BudgetSlice", "BUILTIN_TOOLS", "READ_TOOLS", "default_registry", "workspace_tools",
    "cap_text", "compact_history",
    "HookBlocked", "HookEvent", "HookOutcome", "Hooks", "ShellHook",
    "Skill", "discover_skills", "load_instructions",
    "Decision", "PermissionPolicy", "console_ask",
    "DEFAULT_AGENT_SYSTEM", "Runtime", "make_tracer",
    "Tool", "ToolRegistry", "command_tool", "object_schema", "schema_from_signature",
    "ReplayBackend", "ReplayError", "Tracer", "compare_traces", "format_trace", "read_trace",
]
