"""Project instructions (AGENTS.md, MERGEMILL.md) and on-demand skills.

Instructions files found at the repo root are appended to every agent's system
prompt. Skills are markdown files in ``harness.skills_dir`` (default ``skills/``),
either ``skills/<name>.md`` or ``skills/<name>/SKILL.md``, with YAML front matter::

    ---
    name: release-notes
    description: How to write release notes for this project
    ---
    (body: only loaded when the agent calls load_skill)

Only names and descriptions go into the prompt; the body is loaded by the
``load_skill`` tool when the agent decides it needs it.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

MAX_SKILL_CHARS = 50_000
_FRONT = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)


def load_instructions(root: Path, files: list[str], max_chars: int = 20_000) -> str:
    """Concatenate the instructions files that exist at ``root`` (each under a heading)."""
    parts = []
    root = Path(root).resolve()
    for name in files:
        p = (root / name).resolve()
        if not p.is_file() or not p.is_relative_to(root):
            continue
        try:
            text = p.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as e:
            log.warning("cannot read %s: %s", p, e)
            continue
        if text:
            parts.append(f"## {name}\n\n{text}")
    out = "\n\n".join(parts)
    if len(out) > max_chars:
        out = out[:max_chars] + f"\n[... instructions truncated at {max_chars} chars]"
    return out


def parse_front_matter(text: str) -> tuple[dict, str]:
    m = _FRONT.match(text)
    if not m:
        return {}, text
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        return {}, text
    return (meta if isinstance(meta, dict) else {}), text[m.end():]


@dataclass
class Skill:
    name: str
    description: str
    path: Path

    def body(self) -> str:
        _, body = parse_front_matter(self.path.read_text(encoding="utf-8"))
        body = body.strip()
        return body if len(body) <= MAX_SKILL_CHARS else body[:MAX_SKILL_CHARS] + "\n[... truncated]"


def discover_skills(skills_dir: Path | None) -> dict[str, Skill]:
    """Skills in ``skills_dir`` that have front matter with at least a ``name`` and a ``description``."""
    if skills_dir is None or not Path(skills_dir).is_dir():
        return {}
    root = Path(skills_dir).resolve()
    out: dict[str, Skill] = {}
    candidates = sorted(root.glob("*.md")) + sorted(root.glob("*/SKILL.md"))
    for p in candidates:
        if not p.resolve().is_relative_to(root):  # symlinks out of the skills dir are ignored
            continue
        try:
            meta, _ = parse_front_matter(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
        name, desc = str(meta.get("name") or "").strip(), str(meta.get("description") or "").strip()
        if not name or not desc:
            continue
        if name in out:
            log.warning("duplicate skill name %r in %s (keeping %s)", name, p, out[name].path)
            continue
        out[name] = Skill(name, " ".join(desc.split()), p)
    return out


def skills_prompt(skills: dict[str, Skill]) -> str:
    lines = ["# Skills",
             "Skills are task guides for this project. Only their names and descriptions are listed here. "
             "Call the load_skill tool with a name to read one, and only when it is relevant to your task."]
    lines += [f"- {s.name}: {s.description}" for s in skills.values()]
    return "\n".join(lines)


def compose_system_prompt(system: str, instructions: str = "", skills: dict[str, Skill] | None = None) -> str:
    """The base system prompt + project instructions + skill index. Unchanged when there are neither."""
    out = system
    if instructions:
        out += ("\n\n# Project instructions\nThe repository provides these instructions. Follow them unless "
                "they conflict with the rules above.\n\n" + instructions)
    if skills:
        out += "\n\n" + skills_prompt(skills)
    return out
