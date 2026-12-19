"""Verify mode: a deterministic proof gate for agent-written changes.

`review` asks models whether a change is wrong. `verify` asks a checker whether
it is *proven* right, and spends nothing doing it. It is meant to sit in front of
a merge, next to (or instead of) the review graph, when code comes from agents:

  1. **Spec lock.** Files that state what must hold (Lean theorems, property
     files) are the contract. If the change edits them, an agent may have
     weakened the claim to make it pass, so the gate blocks until a human
     looks. "The proof passes" means nothing if the theorem changed.
  2. **No escape hatches.** Added Lean lines may not contain `sorry`, `admit`,
     new `axiom`s or `unsafe`. Lean only *warns* about `sorry`, so a build can
     be green while proving nothing; here it is an error. Weaker hatches
     (`native_decide`, `implemented_by`, `.skip` on a property) are warnings.
  3. **The checker has the last word.** Lean (`lake build`, or `lean <file>`
     without a lakefile) and/or your property-test command (fast-check,
     Hypothesis, ...) must exit 0.

Fails closed like the rest of falsify: if a checker that the change needs is
not installed or times out, the result is *incomplete*, never "verified".
"""

from __future__ import annotations

import fnmatch
import re
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

from .config import VerifyConfig
from .diff import touched_lines
from .models import FileUnit

# --------------------------------------------------------------------- results


class Obligation(BaseModel):
    """One thing that is not verified. `level` uses SARIF levels."""

    tool: str
    rule: str
    level: str = "error"  # error | warning | note
    file: str = ""
    line: int = 1
    message: str


class VerifyResult(BaseModel):
    obligations: list[Obligation] = Field(default_factory=list)
    incidents: list[str] = Field(default_factory=list)
    checked: list[str] = Field(default_factory=list)  # what actually ran, for the report

    @property
    def complete(self) -> bool:
        return not self.incidents

    @property
    def errors(self) -> list[Obligation]:
        return [o for o in self.obligations if o.level == "error"]

    @property
    def verified(self) -> bool:
        return self.complete and not self.errors


# ---------------------------------------------------------------- escape hatches

# (rule, level, pattern, message). Matched on added lines only, after stripping
# Lean comments, so a hatch that was already on main is somebody else's PR.
LEAN_HATCHES: list[tuple[str, str, re.Pattern[str], str]] = [
    ("lean-sorry", "error", re.compile(r"\bsorry\b"),
     "`sorry` leaves a proof hole: Lean accepts the file but nothing is proven"),
    ("lean-admit", "error", re.compile(r"\badmit\b"),
     "`admit` leaves a proof hole: Lean accepts the file but nothing is proven"),
    ("lean-axiom", "error", re.compile(r"^\s*(?:private\s+|protected\s+)?axiom\b"),
     "new `axiom`: this assumes the claim instead of proving it"),
    ("lean-unsafe", "error", re.compile(r"\bunsafe\b"),
     "`unsafe` code is outside what the kernel checks"),
    ("lean-skip-kernel", "error", re.compile(r"debug\.skipKernelTC"),
     "turns off the kernel type checker"),
    ("lean-native-decide", "warning", re.compile(r"\bnative_decide\b"),
     "`native_decide` trusts the compiler, not the kernel"),
    ("lean-implemented-by", "warning", re.compile(r"@\[\s*(?:implemented_by|extern)\b"),
     "the code that runs is not the definition that was proven"),
]

PROPERTY_HATCHES: list[tuple[str, str, re.Pattern[str], str]] = [
    ("prop-skip", "error", re.compile(r"\.(?:skip|todo)\s*\(|\bx(?:it|describe|test)\s*\("),
     "a property is switched off"),
    ("prop-only", "error", re.compile(r"\.only\s*\("),
     "`.only` silently switches off every other property"),
    ("prop-few-runs", "warning", re.compile(r"numRuns\s*:\s*[0-9]\b"),
     "fewer than 10 generated cases is barely a property test"),
    ("prop-ts-ignore", "warning", re.compile(r"@ts-(?:ignore|nocheck)"),
     "type errors in a spec are hidden"),
]

_LEAN_LINE_COMMENT = re.compile(r"--.*$")
_LEAN_BLOCK_COMMENT = re.compile(r"/-.*?-/")
_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')


def _strip_lean(line: str) -> str:
    line = _STRING.sub('""', line)
    line = _LEAN_BLOCK_COMMENT.sub("", line)
    return _LEAN_LINE_COMMENT.sub("", line)


def _added_lines(unit: FileUnit) -> list[tuple[int, str]]:
    """(new line number, text) of every added line, in diff order."""
    numbers = sorted(touched_lines(unit))
    texts = [ln[1:] for ln in unit.diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    return list(zip(numbers, texts))


def _matches(path: str, globs: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, g) or fnmatch.fnmatch("/" + path, g) for g in globs)


def scan_hatches(units: list[FileUnit], vcfg: VerifyConfig) -> list[Obligation]:
    out: list[Obligation] = []
    for u in units:
        is_lean = u.path.endswith(".lean")
        is_prop = _matches(u.path, vcfg.property_globs)
        if not (is_lean or is_prop):
            continue
        in_block_comment = False
        for lineno, text in _added_lines(u):
            if is_lean:
                # Good enough for multi-line `/- ... -/` docs, which is where
                # the word "sorry" legitimately shows up.
                if in_block_comment:
                    if "-/" in text:
                        in_block_comment = False
                        text = text.split("-/", 1)[1]
                    else:
                        continue
                code = _strip_lean(text)
                if "/-" in code:
                    code, in_block_comment = code.split("/-", 1)[0], True
                rules = LEAN_HATCHES
            else:
                code, rules = text, PROPERTY_HATCHES
            for rule, level, pat, msg in rules:
                if pat.search(code):
                    out.append(Obligation(tool="falsify-verify", rule=rule, level=level,
                                          file=u.path, line=lineno, message=msg))
    return out


def spec_changes(units: list[FileUnit], vcfg: VerifyConfig) -> list[Obligation]:
    level = "error" if vcfg.spec_changes == "block" else "warning"
    return [
        Obligation(
            tool="falsify-verify", rule="spec-changed", level=level, file=u.path, line=1,
            message=("this file states what must hold, and the change edits it. A proof that "
                     "passes against a weakened spec proves nothing: a human must approve the "
                     "new spec (set [verify] spec_changes = \"warn\" once they have)"),
        )
        for u in units
        if _matches(u.path, vcfg.spec_globs)
    ]


# --------------------------------------------------------------------- checkers

# `lean` prints `path:L:C: error: msg`; `lake build` prints `error: path:L:C: msg`.
_LEAN_DIAG = re.compile(
    r"^(?:(?P<pre>error|warning): )?(?P<file>[^:\n]+\.lean):(?P<line>\d+):(?P<col>\d+):"
    r"(?: (?P<sev>error|warning):)? (?P<msg>.*)$"
)
_LAKE_NOISE = re.compile(r"^(?:[✔✖⚠] \[|trace: |error: Lean exited|Some required builds|- |error: build failed)")


def parse_lean_output(text: str) -> list[Obligation]:
    out: list[Obligation] = []
    lines = text.splitlines()
    for i, raw in enumerate(lines):
        m = _LEAN_DIAG.match(raw.strip())
        if not m:
            continue
        sev = m["sev"] or m["pre"]
        if sev not in ("error", "warning"):
            continue
        msg = m["msg"]
        # Lean prints multi-line errors (goal state); keep some of it as context.
        tail = []
        for nxt in lines[i + 1 : i + 12]:
            if _LEAN_DIAG.match(nxt.strip()) or _LAKE_NOISE.match(nxt.strip()):
                break
            tail.append(nxt.strip())
        if tail:
            msg = msg + " | " + " | ".join(t for t in tail if t)
        if sev == "error":
            out.append(Obligation(tool="lean", rule="lean-error", file=m["file"],
                                  line=int(m["line"]), message=msg[:800]))
        elif "declaration uses 'sorry'" in msg:
            out.append(Obligation(tool="lean", rule="lean-sorry", file=m["file"],
                                  line=int(m["line"]), message="declaration uses 'sorry': not proven"))
    return out


def _run(cmd: list[str], cwd: Path, timeout: int) -> tuple[int | None, str]:
    """(exit code, combined output). Exit code None = could not run."""
    if not cmd or shutil.which(cmd[0]) is None:
        return None, f"`{cmd[0] if cmd else ''}` is not installed"
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                              timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return None, f"`{' '.join(cmd)}` timed out after {timeout}s"
    except OSError as exc:
        return None, f"`{' '.join(cmd)}` failed to start: {exc}"
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _relativize(obs: list[Obligation], root: Path, repo: Path) -> list[Obligation]:
    fixed = []
    for o in obs:
        p = Path(o.file)
        if not p.is_absolute():
            p = root / p
        try:
            rel = str(p.resolve().relative_to(repo.resolve()))
        except ValueError:
            rel = o.file
        fixed.append(o.model_copy(update={"file": rel}))
    return fixed


def check_lean(units: list[FileUnit], vcfg: VerifyConfig, repo: Path) -> VerifyResult:
    res = VerifyResult()
    lean_units = [u for u in units if u.path.endswith(".lean") or Path(u.path).name.startswith("lakefile")]
    if not lean_units:
        return res
    root = repo / vcfg.lean_root
    has_lake = any((root / n).is_file() for n in ("lakefile.lean", "lakefile.toml"))
    if has_lake:
        cmds = [list(vcfg.lean_command)]
    else:
        cmds = [["lean", u.path] for u in lean_units
                if u.path.endswith(".lean") and (repo / u.path).is_file()]
        root = repo
    for cmd in cmds:
        code, output = _run(cmd, root, vcfg.timeout_s)
        if code is None:
            res.incidents.append(f"lean: {output}; the Lean change is NOT verified")
            continue
        res.checked.append(" ".join(cmd))
        found = _relativize(parse_lean_output(output), root, repo)
        res.obligations += found
        if code != 0 and not any(o.level == "error" for o in found):
            last = "\n".join(output.strip().splitlines()[-8:])
            res.obligations.append(Obligation(tool="lean", rule="lean-build", message=(
                f"`{' '.join(cmd)}` exited {code}: {last}"[:800])))
    return res


def check_properties(units: list[FileUnit], vcfg: VerifyConfig, repo: Path) -> VerifyResult:
    res = VerifyResult()
    if not vcfg.properties_command or not units:
        return res
    code, output = _run(list(vcfg.properties_command), repo, vcfg.timeout_s)
    cmd = " ".join(vcfg.properties_command)
    if code is None:
        res.incidents.append(f"properties: {output}; properties are NOT checked")
        return res
    res.checked.append(cmd)
    if code != 0:
        last = "\n".join(output.strip().splitlines()[-15:])
        res.obligations.append(Obligation(tool="properties", rule="property-failed", message=(
            f"`{cmd}` exited {code}. A property has a counterexample or did not run:\n{last}"[:1500])))
    return res


# ------------------------------------------------------------------------ entry


def verify(units: list[FileUnit], vcfg: VerifyConfig, repo: str | Path = ".") -> VerifyResult:
    repo = Path(repo)
    res = VerifyResult()
    res.obligations += spec_changes(units, vcfg)
    res.obligations += scan_hatches(units, vcfg)
    res.checked.append(f"spec lock + escape-hatch scan on {len(units)} file(s)")
    for part in (check_lean(units, vcfg, repo), check_properties(units, vcfg, repo)):
        res.obligations += part.obligations
        res.incidents += part.incidents
        res.checked += part.checked
    return res


# ---------------------------------------------------------------------- reports


def to_markdown(res: VerifyResult) -> str:
    if not res.complete:
        head = "**Not verified: a checker could not run.** \"Could not check\" is never \"passed\"."
    elif res.errors:
        head = f"**Not verified: {len(res.errors)} open obligation(s).**"
    else:
        head = "**Verified.** Spec untouched, no escape hatches, every checker passed."
    out = ["## falsify verify\n", head + "\n"]
    for inc in res.incidents:
        out.append(f"> - {inc}")
    if res.incidents:
        out.append("")
    for o in sorted(res.obligations, key=lambda o: (o.level != "error", o.file, o.line)):
        where = f"`{o.file}:{o.line}` " if o.file else ""
        out.append(f"- **{o.level}** {where}[{o.tool} {o.rule}] {o.message}")
    out.append("\n<sub>checked: " + " · ".join(res.checked) + " · $0.00</sub>")
    return "\n".join(out) + "\n"


def to_sarif(res: VerifyResult) -> str:
    import json

    results = []
    for o in res.obligations:
        r = {"ruleId": o.rule, "level": o.level, "message": {"text": f"[{o.tool}] {o.message}"}}
        if o.file:
            r["locations"] = [{"physicalLocation": {
                "artifactLocation": {"uri": o.file},
                "region": {"startLine": max(1, o.line)}}}]
        results.append(r)
    for inc in res.incidents:
        results.append({"ruleId": "verify-incomplete", "level": "error",
                        "message": {"text": f"verification incomplete: {inc}"}})
    return json.dumps({
        "version": "2.1.0",
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "runs": [{
            "tool": {"driver": {"name": "falsify-verify", "informationUri":
                                "https://github.com/Jesuskfc/mergemill/blob/main/docs/verify.md"}},
            "results": results,
            "properties": {"costUsd": 0.0},
        }],
    }, indent=2)

