"""Permission policy: who may call which tool, on which paths, with which commands.

Order of checks for every tool call (first failure wins):

1. ``deny_tools`` / ``allow_tools``
2. ``deny_effects`` (read | write | exec | network)
3. mode ``readonly``: anything that is not ``read`` is denied
4. path policy: the workspace jail, ``workspace.deny`` / ``workspace.allow_write``,
   plus the profile's ``deny_paths`` and narrower ``allow_write``
5. command allowlist: ``workspace.commands``, narrowed by the profile's ``commands``
6. mode ``ask``: ``write``/``exec``/``network`` calls need a yes from the user
   (asked *after* the pre_tool hooks, so nobody is asked about a call a hook blocks)

Mode ``auto`` (the factory, unattended) skips step 6. Denials are returned to the
model as tool errors, logged, traced and listed in the run report.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from ..tools import ToolError, Workspace, WorkspaceViolation, glob_match
from .tools import Tool

MODES = ("auto", "ask", "readonly")
AskFn = Callable[[str], str]


@dataclass
class Decision:
    allowed: bool
    reason: str = ""
    source: str = ""  # tool | effect | mode | path | command | user | hook
    needs_ask: bool = False


def console_ask(prompt: str) -> str:
    """Default ask function: read an answer from stdin. EOF (no terminal) counts as 'no'."""
    try:
        return input(prompt)
    except EOFError:
        return "n"


def _short_args(args: dict, n: int = 160) -> str:
    s = json.dumps(args, default=str)
    return s if len(s) <= n else s[: n - 3] + "..."


@dataclass
class PermissionPolicy:
    mode: str = "auto"
    allow_tools: list[str] | None = None
    deny_tools: list[str] = field(default_factory=list)
    deny_effects: list[str] = field(default_factory=list)
    allow_write: list[str] | None = None
    deny_paths: list[str] = field(default_factory=list)
    commands: list[str] | None = None
    workspace: Workspace | None = None
    ask: AskFn = console_ask
    always: set[str] = field(default_factory=set)  # tools approved with "always" in ask mode (shared with children)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"permission mode must be one of {MODES}, not {self.mode!r}")

    @classmethod
    def from_config(cls, pcfg: Any, mode: str, workspace: Workspace | None, ask: AskFn | None = None
                    ) -> "PermissionPolicy":
        return cls(mode=mode, allow_tools=pcfg.tools, deny_tools=list(pcfg.deny_tools),
                   deny_effects=list(pcfg.deny_effects), allow_write=pcfg.allow_write,
                   deny_paths=list(pcfg.deny_paths), commands=pcfg.commands, workspace=workspace,
                   ask=ask or console_ask)

    def exposes(self, tool: Tool) -> bool:
        """Should this tool be offered to the model at all? (static checks only)"""
        if tool.name in self.deny_tools or tool.side_effect in self.deny_effects:
            return False
        if self.allow_tools is not None and tool.name not in self.allow_tools:
            return False
        return not (self.mode == "readonly" and tool.side_effect != "read")

    def decide(self, tool: Tool, args: dict) -> Decision:
        name, effect = tool.name, tool.side_effect
        if name in self.deny_tools:
            return Decision(False, f"tool '{name}' is denied for this agent", "tool")
        if self.allow_tools is not None and name not in self.allow_tools:
            return Decision(False, f"tool '{name}' is not in this agent's allowed tools", "tool")
        if effect in self.deny_effects:
            return Decision(False, f"'{effect}' tools are denied for this agent ({name})", "effect")
        if self.mode == "readonly" and effect != "read":
            return Decision(False, f"{name} is a '{effect}' tool and this agent is read-only", "mode")
        for arg in tool.path_args:
            value = args.get(arg, tool.path_defaults.get(arg))
            if value is None:
                continue
            d = self._check_path(str(value) if not isinstance(value, str) else value, effect)
            if d:
                return d
        if tool.command_arg and isinstance(args.get(tool.command_arg), str):
            d = self._check_command(args[tool.command_arg])
            if d:
                return d
        if self.mode == "ask" and effect != "read" and name not in self.always:
            return Decision(True, "needs approval", "user", needs_ask=True)
        return Decision(True)

    def _check_path(self, value: str, effect: str) -> Decision | None:
        rel = value
        if self.workspace is not None:
            try:
                _, rel = self.workspace.resolve(value)
                if effect == "write":
                    self.workspace._check_write(rel)
                else:
                    self.workspace._check_read(rel)
            except WorkspaceViolation as e:
                return Decision(False, str(e), "path")
            except ToolError:
                return None  # malformed path: the tool itself reports it
        if self.deny_paths and glob_match(rel, self.deny_paths):
            return Decision(False, f"path '{rel}' is denied for this agent", "path")
        if effect == "write" and self.allow_write is not None and not glob_match(rel, self.allow_write):
            return Decision(False, f"path '{rel}' is not writable by this agent", "path")
        return None

    def _check_command(self, command: str) -> Decision | None:
        try:
            if self.workspace is not None:
                self.workspace.check_command(command)
            if self.commands is not None:
                argv = shlex.split(command)
                if not any(argv[: len(p)] == p for p in (shlex.split(c) for c in self.commands)):
                    return Decision(False, f"command not allowed for this agent: {command!r}. "
                                           f"Allowed prefixes: {self.commands}", "command")
        except WorkspaceViolation as e:
            return Decision(False, str(e), "command")
        except (ToolError, ValueError):
            return None
        return None

    def confirm(self, tool: Tool, args: dict, agent: str) -> Decision:
        """Ask the user (mode ``ask``). y = once, a = always for this tool, anything else = no."""
        prompt = (f"[{agent}] allow {tool.name} ({tool.side_effect}) {_short_args(args)}? "
                  "[y]es / [n]o / [a]lways: ")
        answer = (self.ask(prompt) or "").strip().lower()
        if answer in ("a", "always"):
            self.always.add(tool.name)
            return Decision(True, "approved (always)", "user")
        if answer in ("y", "yes"):
            return Decision(True, "approved", "user")
        return Decision(False, f"the user declined {tool.name}", "user")

    def child(self, allow_tools: Iterable[str] | None = None) -> "PermissionPolicy":
        """Policy for a subagent: same rules, optionally fewer tools; never more permissive."""
        allowed = self.allow_tools
        if allow_tools is not None:
            allowed = [t for t in allow_tools if self.allow_tools is None or t in self.allow_tools]
        return PermissionPolicy(self.mode, allowed, list(self.deny_tools), list(self.deny_effects),
                                self.allow_write, list(self.deny_paths), self.commands, self.workspace,
                                self.ask, self.always)
