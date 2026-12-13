"""Agent tools confined to the repository workspace.

Every path is resolved against the repo root and rejected if it escapes it
(including via symlinks). Writes must match ``workspace.allow_write`` and not
match ``workspace.deny``; reads must not match ``deny``. Commands run without a
shell, only if their argv starts with an entry of ``workspace.commands``, with a
timeout and with credentials stripped from the environment.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from . import NAME
from .config import SandboxConfig, WorkspaceConfig

STATE_DIR = f".{NAME}"  # traces and other internal state: never readable or writable by agents
SKIP_DIRS = {"__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".pytest_cache", STATE_DIR}
INTERNAL_DENY = [f"{STATE_DIR}/**"]
MAX_PATTERN_CHARS = 300
MAX_MATCH_LINE_CHARS = 200


class ToolError(Exception):
    """A tool call was rejected or failed. The message is shown to the model."""


class WorkspaceViolation(ToolError):
    """A tool tried to touch something outside its permissions."""


@lru_cache(maxsize=512)
def _glob_to_regex(pattern: str) -> re.Pattern:
    out, i = "", 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif c == "*":
            out += "[^/]*"
            i += 1
        elif c == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(c)
            i += 1
    return re.compile(out + r"\Z")


def glob_match(rel_path: str, patterns: list[str]) -> bool:
    return any(_glob_to_regex(p).match(rel_path) for p in patterns)


SECRET_ENV_HINTS = ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "APIKEY", "CREDENTIAL", "PRIVATE_KEY")


def scrubbed_env() -> dict[str, str]:
    """Environment for subprocesses without credentials the agent's code could exfiltrate."""
    env = {k: v for k, v in os.environ.items() if not any(h in k.upper() for h in SECRET_ENV_HINTS)}
    # Agents edit files faster than mtime resolution; stale .pyc files would hide their edits.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@dataclass
class CommandResult:
    command: str
    returncode: int
    output: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def run_command(argv: list[str], cwd: Path, timeout: int, max_chars: int,
                pass_env: list[str] | None = None) -> CommandResult:
    """Run a command with a scrubbed environment.

    ``pass_env`` re-adds named variables (e.g. a reviewer's own API key). It is only
    used for operator-configured reviewer commands, never for commands the agent picks.
    """
    cmd = shlex.join(argv)
    env = scrubbed_env()
    for name in pass_env or []:
        if name in os.environ:
            env[name] = os.environ[name]
    try:
        p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") + (e.stderr or "") if isinstance(e.stdout, str) else ""
        return CommandResult(cmd, -1, _tail(out + f"\n[timed out after {timeout}s]", max_chars), timed_out=True)
    except FileNotFoundError:
        return CommandResult(cmd, 127, f"command not found: {argv[0]}")
    return CommandResult(cmd, p.returncode, _tail(p.stdout + p.stderr, max_chars))


def _tail(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"[... {len(text) - max_chars} chars truncated ...]\n" + text[-max_chars:]


@dataclass
class Workspace:
    root: Path
    config: WorkspaceConfig
    changed: set[str] = field(default_factory=set)
    violations: list[str] = field(default_factory=list)
    sandbox: SandboxConfig | None = None  # None/host: commands run on the host
    write_log: list[str] = field(default_factory=list)  # every successful write, in order

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"workspace root is not a directory: {self.root}")

    # ---- path policy -------------------------------------------------
    def resolve(self, path: str) -> tuple[Path, str]:
        if not isinstance(path, str) or not path.strip():
            raise ToolError("path must be a non-empty string")
        p = Path(path)
        full = (p if p.is_absolute() else self.root / p).resolve()
        if full != self.root and not full.is_relative_to(self.root):
            raise WorkspaceViolation(f"path '{path}' is outside the workspace")
        rel = full.relative_to(self.root).as_posix() if full != self.root else "."
        return full, rel

    def _check_read(self, rel: str) -> None:
        if rel == ".":
            return
        deny = self.config.deny + INTERNAL_DENY
        # a directory is denied if everything inside it is (e.g. '.git' under '.git/**')
        if glob_match(rel, deny) or ((self.root / rel).is_dir() and glob_match(rel + "/x", deny)):
            raise WorkspaceViolation(f"path '{rel}' is denied by workspace.deny")

    def _check_write(self, rel: str) -> None:
        if rel == ".":
            raise WorkspaceViolation("cannot write the workspace root")
        if glob_match(rel, self.config.deny + INTERNAL_DENY):
            raise WorkspaceViolation(f"path '{rel}' is denied by workspace.deny")
        if not glob_match(rel, self.config.allow_write):
            raise WorkspaceViolation(f"path '{rel}' is not in workspace.allow_write")

    # ---- tools ---------------------------------------------------------
    def _walk(self, full: Path):
        """Yield (path, rel) for files under ``full`` that are not denied, in sorted order."""
        for dirpath, dirnames, filenames in os.walk(full):
            d = Path(dirpath)
            dirnames[:] = sorted(
                n for n in dirnames
                if not glob_match((d / n).relative_to(self.root).as_posix() + "/x", self.config.deny)
                and n not in SKIP_DIRS
            )
            for n in sorted(filenames):
                r = (d / n).relative_to(self.root).as_posix()
                if not glob_match(r, self.config.deny):
                    yield d / n, r

    def list_files(self, path: str = ".", max_entries: int = 500) -> str:
        full, rel = self.resolve(path)
        self._check_read(rel)
        if not full.is_dir():
            raise ToolError(f"not a directory: {rel}")
        out: list[str] = []
        for _, r in self._walk(full):
            out.append(r)
            if len(out) >= max_entries:
                return "\n".join(out) + f"\n[... truncated at {max_entries} entries]"
        return "\n".join(out) or "(empty)"

    def read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        """Read a file, or only lines ``start_line``..``end_line`` (1-based, inclusive)."""
        full, rel = self.resolve(path)
        self._check_read(rel)
        if not full.is_file():
            raise ToolError(f"file not found: {rel}")
        data = full.read_bytes()[: self.config.max_read_bytes]
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise ToolError(f"{rel} is not a UTF-8 text file") from None
        if start_line is None and end_line is None:
            return text
        for v in (start_line, end_line):
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
                raise ToolError("start_line and end_line must be positive integers")
        lines = text.splitlines(keepends=True)
        a = start_line or 1
        b = min(end_line or len(lines), len(lines))
        if a > len(lines):
            raise ToolError(f"{rel} has only {len(lines)} lines")
        if b < a:
            raise ToolError("end_line must be >= start_line")
        return f"[{rel} lines {a}-{b} of {len(lines)}]\n" + "".join(lines[a - 1:b])

    def search_code(self, pattern: str, path: str = ".", glob: str | None = None,
                    ignore_case: bool = False, max_results: int | None = None) -> str:
        """Regex search over text files in the workspace (denied paths are never read)."""
        if not isinstance(pattern, str) or not pattern:
            raise ToolError("pattern must be a non-empty string")
        if len(pattern) > MAX_PATTERN_CHARS:
            raise ToolError(f"pattern longer than {MAX_PATTERN_CHARS} chars")
        try:
            rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as e:
            raise ToolError(f"invalid regex: {e}") from None
        limit = self.config.search_max_results
        if isinstance(max_results, int) and not isinstance(max_results, bool) and max_results > 0:
            limit = min(limit, max_results)
        full, rel = self.resolve(path)
        self._check_read(rel)
        files = [(full, rel)] if full.is_file() else (self._walk(full) if full.is_dir() else None)
        if files is None:
            raise ToolError(f"path not found: {rel}")
        out: list[str] = []
        for f, r in files:
            if glob and not glob_match(r, [glob]) and not glob_match(Path(r).name, [glob]):
                continue
            real = f.resolve()  # symlinks must not lead outside the workspace or into denied files
            if not real.is_relative_to(self.root) or glob_match(real.relative_to(self.root).as_posix(),
                                                                  self.config.deny):
                continue
            try:
                if real.stat().st_size > self.config.max_read_bytes:
                    continue
                text = real.read_bytes().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    out.append(f"{r}:{i}: {line.strip()[:MAX_MATCH_LINE_CHARS]}")
                    if len(out) >= limit:
                        return "\n".join(out) + f"\n[... stopped at {limit} matches; narrow the search]"
        return "\n".join(out) if out else "(no matches)"

    def write_file(self, path: str, content: str) -> str:
        full, rel = self.resolve(path)
        self._check_write(rel)
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
        self.changed.add(rel)
        self.write_log.append(rel)
        return f"wrote {rel} ({len(content)} chars)"

    def replace_in_file(self, path: str, old: str, new: str) -> str:
        full, rel = self.resolve(path)
        self._check_write(rel)
        if not full.is_file():
            raise ToolError(f"file not found: {rel}")
        text = full.read_text(encoding="utf-8")
        n = text.count(old) if old else 0
        if n != 1:
            raise ToolError(f"'old' must occur exactly once in {rel}; found {n} occurrences")
        full.write_text(text.replace(old, new, 1), encoding="utf-8")
        self.changed.add(rel)
        self.write_log.append(rel)
        return f"patched {rel}"

    def check_command(self, command: str, allowed: list[str] | None = None) -> list[str]:
        """Parse ``command`` and check it against an argv-prefix allowlist (default: workspace.commands)."""
        if not isinstance(command, str):
            raise ToolError("command must be a string")
        try:
            argv = shlex.split(command)
        except ValueError as e:
            raise ToolError(f"cannot parse command: {e}") from None
        if not argv:
            raise ToolError("empty command")
        prefixes = self.config.commands if allowed is None else allowed
        if not any(argv[: len(a)] == a for a in (shlex.split(c) for c in prefixes)):
            raise WorkspaceViolation(f"command not allowed: {command!r}. Allowed prefixes: {prefixes}")
        return argv

    def run(self, command: str) -> str:
        argv = self.check_command(command)
        from .sandbox import execute

        res = execute(argv, self.root, self.config.command_timeout, self.config.max_tool_output_chars, self.sandbox)
        return f"$ {res.command}\nexit={res.returncode}\n{res.output}"

    # ---- LLM tool-calling glue ------------------------------------------
    def tool_specs(self, read_only: bool = False) -> list[dict]:
        specs = [
            _spec("list_files", "List files under a directory of the repository (recursive).",
                  {"path": {"type": "string", "description": "Directory relative to repo root", "default": "."}}, []),
            _spec("read_file", "Read a UTF-8 text file of the repository. Pass start_line/end_line "
                  "(1-based, inclusive) to read only part of a large file.",
                  {"path": {"type": "string"},
                   "start_line": {"type": "integer", "minimum": 1},
                   "end_line": {"type": "integer", "minimum": 1}}, ["path"]),
            _spec("search_code", "Search the repository with a regular expression. Returns 'path:line: text' "
                  f"matches (at most {self.config.search_max_results}). Use it to find code before reading files.",
                  {"pattern": {"type": "string", "description": "Python regular expression"},
                   "path": {"type": "string", "description": "File or directory to search", "default": "."},
                   "glob": {"type": "string", "description": "Only files matching this glob, e.g. '*.py'"},
                   "ignore_case": {"type": "boolean", "default": False},
                   "max_results": {"type": "integer", "minimum": 1}}, ["pattern"]),
        ]
        if not read_only:
            specs += [
                _spec("write_file", "Create or overwrite a file with the given content.",
                      {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
                _spec("replace_in_file", "Replace one exact, unique occurrence of 'old' with 'new' in a file.",
                      {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                      ["path", "old", "new"]),
                _spec("run_command", f"Run an allowed command in the repo root. Allowed prefixes: {self.config.commands}",
                      {"command": {"type": "string"}}, ["command"]),
            ]
        return specs

    def dispatch(self, name: str, args: dict[str, Any], read_only: bool = False) -> str:
        """Execute a tool call. Errors are returned as text so the model can recover."""
        table: dict[str, Callable[..., str]] = {"list_files": self.list_files, "read_file": self.read_file,
                                                "search_code": self.search_code}
        if not read_only:
            table |= {"write_file": self.write_file, "replace_in_file": self.replace_in_file, "run_command": self.run}
        fn = table.get(name)
        if fn is None:
            return f"ERROR: unknown or unavailable tool '{name}'"
        try:
            out = fn(**args)
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"
        except WorkspaceViolation as e:
            self.violations.append(f"{name}: {e}")
            return f"ERROR: {e}"
        except ToolError as e:
            return f"ERROR: {e}"
        return _tail(out, self.config.max_tool_output_chars)


def _spec(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}
