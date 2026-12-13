"""Context control for agent loops (moved here from ``stages/base.py`` in 0.3).

The loop keeps the system prompt, the first task message and the last
``keep_last_turns`` tool turns verbatim. Older turns keep their structure (so
tool-call ids still pair up) but each tool result becomes a one-line,
deterministic summary such as ``read_file app.py -> 120 lines (omitted)`` and
long tool-call arguments (e.g. the content of a ``write_file``) are elided.
No model call is made to summarise. Each tool result is also capped at
``max_tool_result_chars`` before it enters the history.
"""

from __future__ import annotations

import json
from typing import Any

COMPACTED_PREFIX = "[compacted] "
MAX_ARG_CHARS = 120  # string arguments longer than this are elided in compacted turns
MAX_OLD_TEXT_CHARS = 300  # assistant text kept from compacted turns
HEAD_MESSAGES = 2  # system + task/plan


def cap_text(text: str, max_chars: int) -> str:
    """Keep the head and the tail of ``text`` within ``max_chars``."""
    if len(text) <= max_chars:
        return text
    head = max_chars * 2 // 3
    tail = max_chars - head
    return f"{text[:head]}\n[... {len(text) - max_chars} chars omitted ...]\n{text[-tail:]}"


def _short(v: Any, n: int = 60) -> str:
    s = v if isinstance(v, str) else json.dumps(v)
    return s if len(s) <= n else s[: n - 3] + "..."


def summarize_tool_result(name: str, args: dict, result: str) -> str:
    """One deterministic line that replaces an old tool result in the history."""
    if result.startswith("ERROR:"):
        return f"{COMPACTED_PREFIX}{name} {_short(args.get('path') or args.get('command') or '')} -> " \
               f"{_short(result, 160)}"
    if name == "read_file":
        rng = ""
        if args.get("start_line") or args.get("end_line"):
            rng = f"[{args.get('start_line') or 1}-{args.get('end_line') or 'end'}]"
        n = result.count("\n") + (0 if result.endswith("\n") else 1)
        return f"{COMPACTED_PREFIX}read_file {_short(args.get('path', ''))}{rng} -> {n} lines (omitted)"
    if name == "list_files":
        return f"{COMPACTED_PREFIX}list_files {_short(args.get('path', '.'))} -> " \
               f"{len(result.splitlines())} entries (omitted)"
    if name == "search_code":
        n = 0 if result == "(no matches)" else sum(1 for ln in result.splitlines() if not ln.startswith("[..."))
        return f"{COMPACTED_PREFIX}search_code {_short(args.get('pattern', ''))!r} -> {n} matches (omitted)"
    if name == "run_command":
        lines = result.splitlines()
        exit_line = lines[1] if len(lines) > 1 and lines[1].startswith("exit=") else ""
        return f"{COMPACTED_PREFIX}run_command {_short(args.get('command', ''))!r} -> {exit_line or 'done'} " \
               "(output omitted)"
    if name == "load_skill":
        return f"{COMPACTED_PREFIX}load_skill {_short(args.get('name', ''))} -> skill text (omitted; load again if needed)"
    return f"{COMPACTED_PREFIX}{name} -> {_short(result.splitlines()[0] if result else '', 160)}"


def _compact_args(arguments: str) -> str:
    try:
        args = json.loads(arguments)
    except (json.JSONDecodeError, TypeError):
        return _short(arguments or "", MAX_ARG_CHARS)
    if not isinstance(args, dict):
        return arguments
    out = {k: (f"<{len(v)} chars omitted>" if isinstance(v, str) and len(v) > MAX_ARG_CHARS else v)
           for k, v in args.items()}
    return json.dumps(out)


def compact_history(messages: list[dict], keep_last_turns: int) -> int:
    """Compact, in place, every tool turn older than the last ``keep_last_turns``.

    A turn is one assistant message with tool calls plus the tool messages that
    answer it. Returns how many turns are compacted in total. Idempotent.
    """
    turn_starts = [i for i, m in enumerate(messages)
                   if i >= HEAD_MESSAGES and m.get("role") == "assistant" and m.get("tool_calls")]
    old = turn_starts[: max(0, len(turn_starts) - keep_last_turns)]
    if not old:
        return 0
    end = turn_starts[len(old)] if len(old) < len(turn_starts) else len(messages)
    calls: dict[str, tuple[str, dict]] = {}
    for i in range(old[0], end):
        m = messages[i]
        if m.get("role") == "assistant":
            if m.get("_compacted"):
                continue
            new_calls = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                calls[tc["id"]] = (fn.get("name", "?"), args if isinstance(args, dict) else {})
                # new dicts: never mutate objects that may already have been handed to a backend
                new_calls.append({**tc, "function": {**fn, "arguments": _compact_args(fn.get("arguments") or "")}})
            m["tool_calls"] = new_calls
            if m.get("content") and len(m["content"]) > MAX_OLD_TEXT_CHARS:
                m["content"] = m["content"][:MAX_OLD_TEXT_CHARS] + " [...]"
            m["_compacted"] = True
        elif m.get("role") == "tool" and not str(m.get("content", "")).startswith(COMPACTED_PREFIX):
            name, args = calls.get(m.get("tool_call_id"), ("tool", {}))
            m["content"] = summarize_tool_result(name, args, str(m.get("content", "")))
    return len(old)


def wire(messages: list[dict]) -> list[dict]:
    """Messages as sent to the model (internal bookkeeping keys removed)."""
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
