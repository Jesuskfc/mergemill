"""Deterministic gates.

The cheapest verifier is the one that isn't a model. ruff, mypy, eslint and
tsc are free, instant, and cannot be argued with. They run first, and their
output does two jobs:

  1. It's reported directly, at zero token cost.
  2. It *suppresses* agent findings on the same lines. If ruff already said
     it, paying an Opus call to say it again is renting your own plumbing.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from .models import GateHit


def _have(binary: str) -> bool:
    return shutil.which(binary) is not None


def _run(cmd: list[str], cwd: str | None, timeout: int = 120) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return proc.returncode, proc.stdout, proc.stderr
    except (subprocess.TimeoutExpired, OSError):
        return -1, "", "gate timed out or failed to launch"


def _ruff(paths: list[str], cwd: str | None) -> list[GateHit]:
    if not _have("ruff") or not paths:
        return []
    _, out, _ = _run(["ruff", "check", "--output-format", "json", *paths], cwd)
    try:
        rows = json.loads(out or "[]")
    except json.JSONDecodeError:
        return []
    return [
        GateHit(
            tool="ruff",
            file=r.get("filename", ""),
            line=(r.get("location") or {}).get("row", 1),
            rule=r.get("code") or "",
            message=r.get("message", ""),
        )
        for r in rows
    ]


def _mypy(paths: list[str], cwd: str | None) -> list[GateHit]:
    if not _have("mypy") or not paths:
        return []
    _, out, _ = _run(
        ["mypy", "--no-error-summary", "--no-color-output", "--show-error-codes", *paths],
        cwd,
    )
    hits: list[GateHit] = []
    for line in out.splitlines():
        parts = line.split(":", 3)
        if len(parts) < 4 or "error" not in parts[2]:
            continue
        try:
            lineno = int(parts[1])
        except ValueError:
            continue
        msg = parts[3].strip()
        rule = ""
        if msg.endswith("]") and "[" in msg:
            rule = msg[msg.rfind("[") + 1 : -1]
        hits.append(GateHit(tool="mypy", file=parts[0], line=lineno, rule=rule, message=msg))
    return hits


def _eslint(paths: list[str], cwd: str | None) -> list[GateHit]:
    if not _have("eslint") or not paths:
        return []
    _, out, _ = _run(["eslint", "-f", "json", *paths], cwd)
    try:
        rows = json.loads(out or "[]")
    except json.JSONDecodeError:
        return []
    hits: list[GateHit] = []
    for f in rows:
        for m in f.get("messages", []):
            hits.append(
                GateHit(
                    tool="eslint",
                    file=f.get("filePath", ""),
                    line=m.get("line", 1),
                    rule=m.get("ruleId") or "",
                    message=m.get("message", ""),
                )
            )
    return hits


def _tsc(cwd: str | None) -> list[GateHit]:
    if not _have("tsc") or not (Path(cwd or ".") / "tsconfig.json").is_file():
        return []
    _, out, _ = _run(["tsc", "--noEmit", "--pretty", "false"], cwd, timeout=300)
    hits: list[GateHit] = []
    for line in out.splitlines():
        if "error TS" not in line or "(" not in line:
            continue
        path, _, rest = line.partition("(")
        pos, _, msg = rest.partition(")")
        try:
            lineno = int(pos.split(",")[0])
        except ValueError:
            continue
        hits.append(
            GateHit(tool="tsc", file=path, line=lineno, rule="TS", message=msg.strip(": "))
        )
    return hits


def run_gates(units, cfg, cwd: str | None = None) -> list[GateHit]:
    """Run every gate that's actually installed. Missing tools are skipped."""
    if not cfg.gates.enabled:
        return []

    py = [u.path for u in units if u.language == "python" and Path(cwd or ".", u.path).is_file()]
    js = [
        u.path for u in units
        if u.language in ("javascript", "typescript")
        and Path(cwd or ".", u.path).is_file()
    ]

    hits: list[GateHit] = []
    if "ruff" in cfg.gates.python:
        hits += _ruff(py, cwd)
    if "mypy" in cfg.gates.python:
        hits += _mypy(py, cwd)
    if "eslint" in cfg.gates.javascript:
        hits += _eslint(js, cwd)
    if "tsc" in cfg.gates.javascript:
        hits += _tsc(cwd)

    changed = {u.path for u in units}
    out: list[GateHit] = []
    for h in hits:
        rel = h.file
        for c in changed:
            if rel.endswith(c):
                out.append(h.model_copy(update={"file": c}))
                break
    return out


_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "be", "with",
    "without", "not", "no", "this", "that", "use", "used", "call", "argument", "value",
}


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z_][a-z0-9_]{2,}", text.lower()) if w not in _STOPWORDS}


def suppressed_by_gates(finding, gate_hits: list[GateHit], window: int) -> GateHit | None:
    """Did a linter already report *this same issue*? Then don't pay an agent for it.

    Being on a nearby line is not enough: a style lint (e.g. "subprocess.run without
    check") must never swallow a command-injection finding on the same line. A finding
    is suppressed only when it is near a gate hit AND talks about the same thing
    (rule id mentioned, or real term overlap with the lint message). Security findings
    and anything high/critical are never suppressed.
    """
    severity = str(getattr(getattr(finding, "severity", ""), "value", getattr(finding, "severity", "")))
    if getattr(finding, "lens", "") == "security" or severity in ("high", "critical"):
        return None
    text = f"{getattr(finding, 'title', '')} {getattr(finding, 'body', '')}"
    finding_terms = _terms(text)
    for h in gate_hits:
        if h.file != finding.file or abs(h.line - finding.line) > window:
            continue
        if h.rule and h.rule.lower() in text.lower():
            return h
        if len(_terms(h.message) & finding_terms) >= 2:
            return h
    return None


def gate_context(path: str, gate_hits: list[GateHit], limit: int = 25) -> str:
    """What the finder is told the linters already caught, so it looks elsewhere."""
    rows = [h for h in gate_hits if h.file == path][:limit]
    if not rows:
        return "(no static-analysis findings on this file)"
    return "\n".join(f"- line {h.line} [{h.tool} {h.rule}] {h.message}" for h in rows)
