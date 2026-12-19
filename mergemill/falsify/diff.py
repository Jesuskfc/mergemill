"""Turn a git range into FileUnits: the atoms we fan out over."""

from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import Path

from .models import FileUnit

LANG_BY_EXT = {
    ".py": "python", ".pyi": "python",
    ".ts": "typescript", ".tsx": "typescript",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".go": "go", ".rs": "rust", ".rb": "ruby", ".java": "java",
    ".kt": "kotlin", ".php": "php", ".cs": "csharp", ".swift": "swift",
    ".sql": "sql", ".lean": "lean", ".sh": "shell", ".tf": "terraform",
    ".yml": "yaml", ".yaml": "yaml", ".toml": "toml", ".json": "json",
}

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _git(*args: str, cwd: str | None = None) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


WORKTREE = "WORKTREE"
"""Pseudo-head: review uncommitted changes in the working tree (incl. untracked files)."""


def _untracked(cwd: str | None) -> list[str]:
    out = _git("ls-files", "--others", "--exclude-standard", cwd=cwd)
    return [line for line in out.splitlines() if line.strip()]


def changed_files(base: str, head: str = "HEAD", cwd: str | None = None) -> list[str]:
    if head == WORKTREE:
        out = _git("diff", "--name-only", base, cwd=cwd)
        files = [line for line in out.splitlines() if line.strip()]
        return files + [p for p in _untracked(cwd) if p not in files]
    out = _git("diff", "--name-only", f"{base}...{head}", cwd=cwd)
    return [line for line in out.splitlines() if line.strip()]


def _patch(base: str, head: str, path: str, cwd: str | None) -> str:
    if head != WORKTREE:
        return _git("diff", f"{base}...{head}", "--", path, cwd=cwd)
    if path in _untracked(cwd):
        # `git diff --no-index` exits 1 when files differ, which is the normal case.
        proc = subprocess.run(["git", "diff", "--no-index", "--", "/dev/null", path],
                              cwd=cwd, capture_output=True, text=True, check=False)
        if proc.returncode not in (0, 1):
            raise RuntimeError(proc.stderr.strip())
        return proc.stdout
    return _git("diff", base, "--", path, cwd=cwd)


def _is_ignored(path: str, ignore_globs: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, g) for g in ignore_globs)


def collect_units(
    base: str,
    head: str = "HEAD",
    *,
    ignore_globs: list[str] | None = None,
    max_files: int = 60,
    cwd: str | None = None,
) -> list[FileUnit]:
    ignore_globs = ignore_globs or []
    units: list[FileUnit] = []

    for path in changed_files(base, head, cwd=cwd):
        if _is_ignored(path, ignore_globs):
            continue
        try:
            patch = _patch(base, head, path, cwd)
        except RuntimeError:
            continue
        if not patch.strip():
            continue

        added = sum(
            1 for ln in patch.splitlines()
            if ln.startswith("+") and not ln.startswith("+++")
        )
        removed = sum(
            1 for ln in patch.splitlines()
            if ln.startswith("-") and not ln.startswith("---")
        )
        status = "added" if f"new file mode" in patch else "modified"

        units.append(
            FileUnit(
                path=path,
                status=status,
                diff=patch,
                language=LANG_BY_EXT.get(Path(path).suffix.lower(), "unknown"),
                added_lines=added,
                removed_lines=removed,
            )
        )

    # Biggest churn first: the slow units start earliest, so nothing sits
    # behind them at the end of the run.
    units.sort(key=lambda u: u.churn, reverse=True)
    return units[:max_files]


def touched_lines(unit: FileUnit) -> set[int]:
    """Line numbers in the *new* file that this diff actually adds.

    Findings outside this set are, by definition, not about the change.
    """
    lines: set[int] = set()
    cursor = 0
    for raw in unit.diff.splitlines():
        m = _HUNK.match(raw)
        if m:
            cursor = int(m.group(1))
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            lines.add(cursor)
            cursor += 1
        elif raw.startswith("-") and not raw.startswith("---"):
            continue
        elif raw.startswith(" "):
            cursor += 1
    return lines


def read_full_file(path: str, cwd: str | None = None, max_chars: int = 60_000) -> str:
    """Full post-change file, for the falsifier only.

    This asymmetry is deliberate and is the core of the design: the finder
    sees a narrow diff and is therefore prone to shouting about things the
    surrounding code already handles. The falsifier sees everything and can
    prove it wrong.
    """
    p = Path(cwd or ".") / path
    if not p.is_file():
        return ""
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if len(text) > max_chars:
        return text[:max_chars] + "\n... [truncated]"
    return "\n".join(f"{i:>5}| {ln}" for i, ln in enumerate(text.splitlines(), 1))
