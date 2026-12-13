"""Hooks: run your own code around the agent loop.

Events
------
``pre_tool``           before a tool runs. Can block the call; the reason goes back to the model.
``post_tool``          after a tool ran. Can append feedback to the result the model sees.
``on_stop``            when an agent finishes (any reason).
``on_budget_warning``  once per budget scope, when spend crosses ``harness.budget_warning_ratio``.

A hook is either a Python callable ``fn(event: HookEvent)`` or a shell command.

* Python: return ``None``/``True`` to continue. In ``pre_tool``, return ``False`` or a
  string (the reason), or raise ``HookBlocked``, to block. In ``post_tool``, a returned
  string is appended to the tool result.
* Shell: the command gets the event as JSON on stdin and runs without a shell, in the
  repo root, with credential-like env vars removed (``pass_env`` re-adds named ones) and
  ``MERGEMILL_HOOK_EVENT`` set. In ``pre_tool``, a non-zero exit blocks the call with its
  stderr as the reason (a crash or timeout also blocks: hooks fail closed). In
  ``post_tool``, a non-zero exit appends its stderr to the tool result.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import shlex
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .. import NAME
from ..tools import scrubbed_env

log = logging.getLogger(__name__)

EVENTS = ("pre_tool", "post_tool", "on_stop", "on_budget_warning")
ENV_EVENT = f"{NAME.upper()}_HOOK_EVENT"


class HookBlocked(Exception):
    """Raise from a pre_tool hook to block the call. The message is shown to the model."""


@dataclass
class HookEvent:
    event: str
    agent: str
    depth: int = 0
    run_id: str = ""
    tool: str | None = None
    side_effect: str | None = None
    args: dict | None = None
    result: str | None = None
    text: str | None = None  # on_stop: final answer
    reason: str | None = None  # on_stop: done | max_iterations | budget | empty | budget_exceeded | error
    budget: dict | None = None  # on_budget_warning: scope, spent, limit, ratio

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class HookOutcome:
    blocked: bool = False
    message: str = ""


@dataclass
class ShellHook:
    command: str
    timeout: int = 30
    cwd: Path | None = None
    pass_env: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.command

    def __call__(self, event: HookEvent) -> HookOutcome:
        env = scrubbed_env()
        for k in self.pass_env:
            if k in os.environ:
                env[k] = os.environ[k]
        env[ENV_EVENT] = event.event
        try:
            p = subprocess.run(shlex.split(self.command), input=json.dumps(event.to_dict(), default=str),
                               capture_output=True, text=True, timeout=self.timeout, cwd=self.cwd, env=env)
        except subprocess.TimeoutExpired:
            return HookOutcome(True, f"hook timed out after {self.timeout}s: {self.command}")
        except OSError as e:
            return HookOutcome(True, f"hook failed to start: {e}")
        if p.returncode != 0:
            return HookOutcome(True, (p.stderr.strip() or p.stdout.strip() or f"exit {p.returncode}")[:2000])
        return HookOutcome(False, p.stdout.strip()[:2000])


@dataclass
class _Registered:
    fn: Callable[[HookEvent], Any]
    tools: list[str]
    name: str


class Hooks:
    def __init__(self) -> None:
        self._hooks: dict[str, list[_Registered]] = {e: [] for e in EVENTS}

    def add(self, event: str, fn: Callable[[HookEvent], Any], *, tools: list[str] | None = None,
            name: str | None = None) -> None:
        if event not in EVENTS:
            raise ValueError(f"unknown hook event {event!r}; expected one of {EVENTS}")
        self._hooks[event].append(_Registered(fn, list(tools or []), name or getattr(fn, "name", None)
                                              or getattr(fn, "__name__", repr(fn))))

    def __len__(self) -> int:
        return sum(len(v) for v in self._hooks.values())

    def count(self, event: str) -> int:
        return len(self._hooks[event])

    @classmethod
    def from_config(cls, hcfg: Any, cwd: Path | None = None) -> "Hooks":
        hooks = cls()
        for event in EVENTS:
            for spec in getattr(hcfg, event):
                if spec.command:
                    fn: Callable = ShellHook(spec.command, spec.timeout, cwd, list(spec.pass_env))
                else:
                    mod, _, attr = spec.python.partition(":")
                    try:
                        fn = getattr(importlib.import_module(mod), attr)
                    except (ImportError, AttributeError) as e:
                        raise ValueError(f"cannot load {event} hook {spec.python!r}: {e}") from e
                hooks.add(event, fn, tools=spec.tools)
        return hooks

    def run(self, event: HookEvent, on_result: Callable[[str, HookOutcome], None] | None = None) -> HookOutcome:
        """Run the hooks of ``event.event``. pre_tool stops at the first block; post_tool collects feedback."""
        feedback: list[str] = []
        for h in self._hooks[event.event]:
            if h.tools and event.tool not in h.tools:
                continue
            try:
                out = h.fn(event)
            except HookBlocked as e:
                out = HookOutcome(True, str(e) or f"blocked by {h.name}")
            except Exception as e:  # a crashing hook must not crash the agent; pre_tool fails closed
                log.warning("%s hook %s raised: %s", event.event, h.name, e)
                out = HookOutcome(event.event == "pre_tool", f"hook {h.name} raised: {e}")
            outcome = _normalize(out, event.event, h.name)
            if on_result:
                on_result(h.name, outcome)
            if event.event == "pre_tool" and outcome.blocked:
                return outcome
            if event.event == "post_tool" and outcome.message and (outcome.blocked or not isinstance(h.fn, ShellHook)):
                feedback.append(outcome.message)
        return HookOutcome(False, "\n".join(feedback))


def _normalize(out: Any, event: str, name: str) -> HookOutcome:
    if isinstance(out, HookOutcome):
        return out
    if out is None or out is True:
        return HookOutcome()
    if out is False:
        return HookOutcome(True, f"blocked by hook {name}")
    if isinstance(out, str):
        return HookOutcome(event == "pre_tool", out)
    return HookOutcome()
