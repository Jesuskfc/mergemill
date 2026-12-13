"""Reporting. Markdown for humans, SARIF for GitHub code scanning."""

from __future__ import annotations

import json

from .config import Config
from .models import RunResult, Severity

_SARIF_LEVEL = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.LOW: "note",
}


def _min_rank(name: str) -> int:
    try:
        return Severity(name).rank
    except ValueError:
        return Severity.MEDIUM.rank


def to_markdown(result: RunResult, cfg: Config) -> str:
    floor = _min_rank(cfg.report_min_severity)
    shown = [r for r in result.confirmed if r.severity.rank <= floor]

    out: list[str] = ["## falsify review\n"]
    out.append(result.summary.strip() + "\n")

    if result.incidents:
        out.append(f"> **Incomplete review** — {len(result.incidents)} part(s) of the graph did not run. "
                   "Treat this change as unreviewed where listed.\n")
        for line in result.incidents[:40]:
            out.append(f"> - {line}")
        out.append("")

    if shown:
        out.append(f"### {len(shown)} confirmed finding(s)\n")
        for rf in sorted(shown, key=lambda r: r.severity.rank):
            f = rf.finding
            out.append(f"#### `{f.anchor}` — {f.title}")
            out.append(f"**{rf.severity.value}** · lens: `{f.lens}`\n")
            out.append(f.body.strip() + "\n")
            out.append(f"**How it breaks:** {f.failure_path.strip()}\n")
            if f.suggested_fix.strip():
                out.append(f"**Fix:** {f.suggested_fix.strip()}\n")
            out.append(
                "<details><summary>Falsifier could not refute this</summary>\n\n"
                + rf.rebuttal.reasoning.strip()
                + "\n\n"
                + "\n".join(f"- `{e}`" for e in rf.rebuttal.evidence)
                + "\n</details>\n"
            )

    if result.gate_hits:
        out.append(
            f"<details><summary>{len(result.gate_hits)} static-analysis finding(s) "
            "(deterministic, $0.00)</summary>\n"
        )
        for h in result.gate_hits[:60]:
            out.append(f"- `{h.file}:{h.line}` **{h.tool}** `{h.rule}` — {h.message}")
        out.append("\n</details>\n")

    if result.uncertain:
        out.append(
            f"<details><summary>{len(result.uncertain)} needs human context</summary>\n"
        )
        for rf in result.uncertain:
            out.append(
                f"- `{rf.finding.anchor}` {rf.finding.title} — {rf.rebuttal.reasoning}"
            )
        out.append("\n</details>\n")

    if result.refuted:
        out.append(
            f"<details><summary>{len(result.refuted)} candidate(s) refuted before "
            "reaching you</summary>\n"
        )
        for rf in result.refuted:
            out.append(f"- ~~`{rf.finding.anchor}` {rf.finding.title}~~ — {rf.rebuttal.reasoning}")
        out.append("\n</details>\n")

    if result.failed_units:
        out.append(f"> ⚠️ {len(result.failed_units)} file(s) failed to review: "
                   + ", ".join(f"`{p}`" for p in result.failed_units))

    tokens_in = sum(u.input_tokens for u in result.usage)
    tokens_out = sum(u.output_tokens for u in result.usage)
    usd = sum(u.usd for u in result.usage)

    plan = result.plan
    out.append("\n---")
    out.append(
        f"<sub>depth `{plan.depth.value if plan else '-'}` · "
        f"{len(result.confirmed)} confirmed / {len(result.refuted)} refuted · "
        f"{tokens_in:,} in + {tokens_out:,} out tokens · "
        f"~${usd:.3f} · {result.wall_seconds:.1f}s</sub>"
    )
    return "\n".join(out)


def to_sarif(result: RunResult, cfg: Config) -> str:
    rules, results = [], []
    seen_rules: set[str] = set()

    for rf in result.confirmed:
        rule_id = f"falsify/{rf.finding.lens}"
        if rule_id not in seen_rules:
            seen_rules.add(rule_id)
            rules.append({
                "id": rule_id,
                "name": rf.finding.lens,
                "shortDescription": {"text": f"{rf.finding.lens} defect"},
                "defaultConfiguration": {"level": _SARIF_LEVEL[rf.severity]},
            })
        results.append({
            "ruleId": rule_id,
            "level": _SARIF_LEVEL[rf.severity],
            "message": {"text": f"{rf.finding.title}\n\n{rf.finding.failure_path}"},
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": {"uri": rf.finding.file},
                    "region": {
                        "startLine": rf.finding.line,
                        "endLine": rf.finding.end_line or rf.finding.line,
                    },
                }
            }],
        })

    if result.incidents and cfg.fail_on_incomplete:
        # Fail closed for anything that gates on SARIF (code scanning, mergemill).
        rules.append({
            "id": "falsify/incomplete-review",
            "name": "incomplete-review",
            "shortDescription": {"text": "The review did not fully run"},
            "defaultConfiguration": {"level": "error"},
        })
        results.append({
            "ruleId": "falsify/incomplete-review",
            "level": "error",
            "message": {"text": "Review incomplete; unreviewed parts:\n" + "\n".join(result.incidents[:40])},
        })

    return json.dumps({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {
                "name": "falsify",
                "informationUri": "https://github.com/Jesuskfc/mergemill/blob/main/docs/falsify.md",
                "rules": rules,
            }},
            "results": results,
            # Convention read by mergemill: what this review spent, so the factory can
            # count it against its own caps.
            "properties": {"costUsd": round(sum(u.usd for u in result.usage), 6)},
        }],
    }, indent=2)


def should_fail(result: RunResult, cfg: Config) -> bool:
    if cfg.fail_on_incomplete and not result.complete:
        return True
    floor = _min_rank(cfg.fail_on)
    return any(r.severity.rank <= floor for r in result.confirmed)
