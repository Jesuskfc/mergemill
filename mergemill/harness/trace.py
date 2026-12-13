"""JSONL traces of agent runs, and a replay backend that re-runs a trace without a model.

Every run writes ``<repo>/.mergemill/traces/<run_id>.jsonl`` (``harness.trace_dir``).
One JSON object per line, in order, each with ``seq``, ``ts``, ``run_id`` and ``type``:

``run_start`` / ``run_end``      the run (pipeline or CLI) and its outcome
``agent_start`` / ``agent_end``  one agent: model, mode, tools, system prompt, task / final text, reason, cost
``user_message``                 a follow-up message in a chat session
``llm_response``                 model output: text, tool calls, tokens, cost, duration
``tool_call`` / ``tool_result``  each tool call with its arguments, and its result and duration
``permission``                   each permission decision (allowed or denied, and why)
``hook``                         each hook that ran and what it said
``budget_warning``               a budget scope crossed the warning ratio

``ReplayBackend`` feeds the recorded ``llm_response`` events back, in order, as if a
model produced them. Tools run for real, so replaying against the same repository
state reproduces the run exactly; ``compare_traces`` reports where two runs diverge.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

from ..llm import Completion, ToolCall

VOLATILE_KEYS = {"seq", "ts", "run_id", "duration_ms", "trace"}
COMPARED_TYPES = ("agent_start", "llm_response", "tool_call", "permission", "tool_result", "hook", "agent_end")


class Tracer:
    """Appends events to a JSONL file. ``Tracer(None)`` records nothing."""

    def __init__(self, path: str | Path | None, run_id: str = ""):
        self.path = Path(path) if path else None
        self.run_id = run_id
        self._seq = 0
        self._fh = None

    @property
    def enabled(self) -> bool:
        return self.path is not None

    def event(self, type: str, **data: Any) -> None:
        if self.path is None:
            return
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a", encoding="utf-8")
        self._seq += 1
        rec = {"seq": self._seq, "ts": round(time.time(), 3), "run_id": self.run_id, "type": type, **data}
        self._fh.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def trace_file(root: Path, trace_dir: str, run_id: str) -> Path:
    """Path of a run's trace. A trace dir inside the repo gets a '*' .gitignore so git never sees it."""
    d = Path(trace_dir)
    d = d if d.is_absolute() else Path(root) / d
    d.mkdir(parents=True, exist_ok=True)
    ignore = d / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n", encoding="utf-8")
    return d / f"{run_id}.jsonl"


def resolve_trace(root: Path, trace_dir: str, ref: str) -> Path:
    """A trace from a run id (looked up in the trace dir) or a path to a .jsonl file."""
    p = Path(ref)
    if p.suffix == ".jsonl" and p.is_file():
        return p
    d = Path(trace_dir)
    d = d if d.is_absolute() else Path(root) / d
    cand = d / f"{ref}.jsonl"
    if cand.is_file():
        return cand
    matches = sorted(d.glob(f"{ref}*.jsonl")) if d.is_dir() else []
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"no trace for '{ref}' in {d}" + (f" (ambiguous: {len(matches)} matches)" if matches else ""))


def read_trace(path: str | Path) -> list[dict]:
    out = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: invalid JSON: {e}") from e
    return out


def list_traces(root: Path, trace_dir: str) -> list[Path]:
    d = Path(trace_dir)
    d = d if d.is_absolute() else Path(root) / d
    return sorted(d.glob("*.jsonl"), key=lambda p: p.stat().st_mtime) if d.is_dir() else []


# ------------------------------------------------------------------- replay
class ReplayError(Exception):
    """The replayed run asked for a model call the trace does not have (or for another model)."""


class ReplayBackend:
    """A Backend that returns recorded completions in order. Makes no network call."""

    def __init__(self, events: Iterable[dict], *, strict_model: bool = True):
        self.responses = [e for e in events if e.get("type") == "llm_response"]
        self.strict_model = strict_model
        self.index = 0
        self.calls: list[dict] = []

    @classmethod
    def from_file(cls, path: str | Path, **kw: Any) -> "ReplayBackend":
        return cls(read_trace(path), **kw)

    @property
    def remaining(self) -> int:
        return len(self.responses) - self.index

    def complete(self, *, model, messages, tools, max_tokens, temperature, params) -> Completion:
        if self.index >= len(self.responses):
            raise ReplayError(f"trace exhausted after {len(self.responses)} model calls")
        rec = self.responses[self.index]
        if self.strict_model and rec.get("model") and rec["model"] != model:
            raise ReplayError(f"model call #{self.index + 1}: trace has {rec['model']!r}, run asked for {model!r}")
        self.index += 1
        self.calls.append({"model": model, "messages": messages, "tools": tools})
        return Completion(
            content=rec.get("content"),
            tool_calls=[ToolCall(id=tc["id"], name=tc["name"], arguments=tc.get("arguments") or {})
                        for tc in rec.get("tool_calls") or []],
            prompt_tokens=int(rec.get("prompt_tokens") or 0),
            completion_tokens=int(rec.get("completion_tokens") or 0),
            cost_usd=rec.get("billed_usd"),
        )


def _comparable(e: dict) -> dict:
    return {k: v for k, v in e.items() if k not in VOLATILE_KEYS}


def compare_traces(a: list[dict], b: list[dict], types: Iterable[str] = COMPARED_TYPES) -> list[str]:
    """Differences between two traces, ignoring timestamps, durations and run ids. Empty = same run."""
    types = set(types)
    ea = [_comparable(e) for e in a if e.get("type") in types]
    eb = [_comparable(e) for e in b if e.get("type") in types]
    diffs = []
    for i, (x, y) in enumerate(zip(ea, eb)):
        if x != y:
            keys = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
            diffs.append(f"event {i + 1} ({x.get('type')}/{y.get('type')}): differs in {', '.join(keys)}")
    if len(ea) != len(eb):
        diffs.append(f"event count differs: {len(ea)} vs {len(eb)}")
    return diffs


# ------------------------------------------------------------------- display
def _clip(s: Any, n: int = 100) -> str:
    s = s if isinstance(s, str) else json.dumps(s, default=str, ensure_ascii=False)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


def format_trace(events: list[dict], *, full: bool = False) -> str:
    """Human-readable timeline of a trace."""
    n = 10_000 if full else 100
    if not events:
        return "(empty trace)"
    lines = [f"run {events[0].get('run_id', '?')}  ({len(events)} events)"]
    calls = tin = tout = 0
    cost = 0.0
    for e in events:
        t, who = e.get("type"), e.get("agent", "")
        pre = f"#{e.get('seq', '?'):<4} {t:<14} " + (f"[{who}] " if who else "")
        if t == "run_start":
            lines.append(pre + _clip({k: v for k, v in e.items() if k not in VOLATILE_KEYS | {"type"}}, n))
        elif t == "agent_start":
            lines.append(pre + f"model={e.get('model')} mode={e.get('mode')} depth={e.get('depth')} "
                         f"tools={','.join(e.get('tools') or [])}\n{'':20}task: {_clip(e.get('task', ''), n)}")
        elif t == "user_message":
            lines.append(pre + _clip(e.get("content", ""), n))
        elif t == "llm_response":
            calls += 1
            tin += e.get("prompt_tokens") or 0
            tout += e.get("completion_tokens") or 0
            cost += e.get("cost") or 0.0
            tcs = ", ".join(tc["name"] for tc in e.get("tool_calls") or []) or "-"
            lines.append(pre + f"{e.get('model')} in={e.get('prompt_tokens')} out={e.get('completion_tokens')} "
                         f"cost={(e.get('cost') or 0):.5f} {e.get('duration_ms', 0)}ms tool_calls={tcs}"
                         + (f"\n{'':20}text: {_clip(e['content'], n)}" if e.get("content") else ""))
        elif t == "tool_call":
            lines.append(pre + f"{e.get('tool')} {_clip(e.get('args', {}), n)}")
        elif t == "permission":
            verdict = "allowed" if e.get("allowed") else "DENIED"
            lines.append(pre + f"{e.get('tool')} {verdict}" + (f" ({e.get('source')}: {e.get('reason')})"
                                                               if e.get("reason") else ""))
        elif t == "tool_result":
            lines.append(pre + f"{e.get('tool')} {e.get('duration_ms', 0)}ms -> {_clip(e.get('result', ''), n)}")
        elif t == "hook":
            lines.append(pre + f"{e.get('event')} {e.get('hook')} " + ("BLOCKED " if e.get("blocked") else "")
                         + _clip(e.get("message", ""), n))
        elif t == "agent_end":
            lines.append(pre + f"reason={e.get('reason')} iterations={e.get('iterations')} "
                         f"cost={(e.get('cost') or 0):.5f}\n{'':20}answer: {_clip(e.get('text', ''), n)}")
        else:
            lines.append(pre + _clip({k: v for k, v in e.items() if k not in VOLATILE_KEYS | {"type"}}, n))
    lines.append(f"total: {calls} model call(s), in={tin} out={tout} tokens, cost={cost:.5f}")
    return "\n".join(lines)
