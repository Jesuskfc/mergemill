"""0.4: polish round for non-blocking findings, built-in falsify reviewer, reviewer spend in the budget."""

from __future__ import annotations

import json
import sys
from unittest.mock import MagicMock

import litellm

from conftest import SUB_IMPL, FakeBackend, call, git, happy_scripts, say
from mergemill.budget import BudgetGuard, SpendStore
from mergemill.falsify.lenses import FALSIFIER_SYSTEM, FINDER_SYSTEM, SYNTH_SYSTEM
from mergemill.llm import LLMClient
from mergemill.pipeline import Pipeline
from mergemill.stages.base import RunContext
from mergemill.stages.reviewer import ExternalCommandReviewer, FalsifyReviewer, ReviewContext
from mergemill.tools import Workspace
from mergemill.types import Finding, Issue, ReviewResult, TestReport

NOTE = Finding("sub() has no test for negative numbers", "note", "tests/test_sub.py", 4, "tests")
ISSUE = Issue(number=7, title="Add a subtract function", body="calc.py needs sub(a, b).")
POLISHED = "    # negatives are fine too\n    return a - b"


class Scripted:
    """A reviewer that returns queued results and records what it was shown."""

    name = "stub"

    def __init__(self, *results: ReviewResult):
        self.results, self.diffs = list(results), []

    def review(self, ctx: ReviewContext) -> ReviewResult:
        self.diffs.append(ctx.diff)
        return self.results.pop(0)


def approve(*findings):
    return ReviewResult("stub", True, list(findings), "ok")


def run(config, repo, coder_extra, reviewer):
    scripts = happy_scripts()
    scripts["fake/coder"] = scripts["fake/coder"] + coder_extra
    backend = FakeBackend(scripts)
    p = Pipeline(config, repo, backend=backend, store=SpendStore(config.budget.db_path),
                 reviewers=[reviewer], run_id="polish-run")
    return p.run(ISSUE, publish=False), backend


def polish_edit(new=POLISHED):
    return [call("replace_in_file", path="calc.py", old="    return a - b", new=new), say("Polished.")]


def test_approved_with_notes_is_polished_and_re_reviewed(config, repo):
    reviewer = Scripted(approve(NOTE), approve())
    report, _ = run(config, repo, polish_edit(), reviewer)

    assert report.status == "approved" and len(report.review_rounds) == 2
    assert "negatives are fine too" in (repo / "calc.py").read_text()
    assert "negatives are fine too" in reviewer.diffs[1], "the polished change is what gets re-reviewed"
    md = report.to_markdown()
    assert "Polish:" in md and "1 non-blocking finding(s)" in md
    assert "negatives are fine too" in git(repo, "show", "HEAD:calc.py")


def test_polish_that_breaks_tests_restores_the_approved_change(config, repo):
    config.stages.tester.max_retries = 0
    reviewer = Scripted(approve(NOTE))
    report, _ = run(config, repo, polish_edit("    return a + b"), reviewer)

    assert report.status == "approved" and len(report.review_rounds) == 1
    assert (repo / "calc.py").read_text() == SUB_IMPL
    assert report.tests.passed
    assert "restored" in report.review_rounds[0].polish
    assert git(repo, "show", "HEAD:calc.py").strip() == SUB_IMPL.strip()


def test_polish_blocked_by_reviewer_ships_the_approved_version(config, repo):
    first = approve(NOTE)
    reviewer = Scripted(first, ReviewResult("stub", False, [Finding("polish introduced a bug")], "bad"))
    report, _ = run(config, repo, polish_edit(), reviewer)

    assert report.status == "approved"
    assert (repo / "calc.py").read_text() == SUB_IMPL
    assert report.reviews == [first]
    assert report.review_rounds[-1].outcome == "polish_reverted"
    assert "Reverted" in report.review_rounds[0].polish


def test_polish_none_and_block_mode_skip_the_extra_round(config, repo):
    config.review.polish = "none"
    report, backend = run(config, repo, [], Scripted(approve(NOTE)))
    assert report.status == "approved" and len(report.review_rounds) == 1
    assert report.review_rounds[0].polish == ""


def test_polish_threshold_ignores_notes_when_set_to_warning(config, repo):
    config.review.polish = "warning"
    report, _ = run(config, repo, [], Scripted(approve(NOTE)))
    assert len(report.review_rounds) == 1 and report.review_rounds[0].polish == ""


# ------------------------------------------------------------------ reviewer spend
def _review_ctx(config, repo):
    store = SpendStore(config.budget.db_path)
    guard = BudgetGuard(config.budget, store, "acme/widgets#7", "r1")
    ws = Workspace(repo, config.workspace)
    run_ctx = RunContext(config, ISSUE, ws, LLMClient(config, guard, FakeBackend({})))
    return ReviewContext(run_ctx, "plan", "diff", TestReport(True, 1)), guard


def _resp(content):
    return litellm.ModelResponse(
        model="fake", choices=[{"index": 0, "finish_reason": "stop",
                                "message": {"role": "assistant", "content": content}}],
        usage={"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200})


async def fake_graph_llm(*, model, messages, max_tokens, **kw):
    system, user = messages[0]["content"], messages[1]["content"]
    if system == FINDER_SYSTEM:
        if "LENS: security" not in user:
            return _resp('{"findings": []}')
        return _resp(json.dumps({"findings": [{
            "file": "run.py", "line": 3, "lens": "security", "severity": "high",
            "title": "Command injection via shell=True", "body": "b",
            "failure_path": "attacker controls cmd", "suggested_fix": "pass a list"}]}))
    if system == FALSIFIER_SYSTEM:
        return _resp(json.dumps({"verdict": "confirmed", "reasoning": "unvalidated",
                                 "evidence": ["run.py:3 shell=True"]}))
    assert system == SYNTH_SYSTEM
    return _resp(json.dumps({"summary": "Shell injection.", "root_causes": [], "merge_recommendation": "block"}))


FALSIFY_TOML = """
[models]
router = "ollama/x"
finder = "ollama/x"
falsifier = "ollama/x"
synth = "ollama/x"
[gates]
enabled = false
[pricing."ollama/x"]
input_per_mtok = 1.0
output_per_mtok = 1.0
"""


def test_builtin_falsify_reviewer_blocks_and_charges_the_run_budget(config, repo, tmp_path):
    (repo / "run.py").write_text("import subprocess\ndef run(cmd):\n    subprocess.run(cmd, shell=True)\n")
    toml = tmp_path / "fz.toml"
    toml.write_text(FALSIFY_TOML)
    ctx, guard = _review_ctx(config, repo)

    result = FalsifyReviewer(config_path=str(toml), completion=fake_graph_llm).review(ctx)

    assert not result.approved
    assert result.findings[0].rule == "falsify/security" and result.findings[0].severity == "error"
    assert result.findings[0].file == "run.py" and "Suggested fix" in result.findings[0].message
    spend = guard.by_stage["reviewer:falsify"]
    assert spend.calls >= 3 and spend.cost > 0
    assert guard.run_spent == spend.cost, "reviewer spend counts against the run cap"


def test_builtin_falsify_reviewer_fails_closed_when_provider_is_down(config, repo, tmp_path):
    (repo / "run.py").write_text("x = 1\n")
    toml = tmp_path / "fz.toml"
    toml.write_text(FALSIFY_TOML)
    ctx, _ = _review_ctx(config, repo)

    async def down(**kw):
        raise RuntimeError("503 overloaded")

    result = FalsifyReviewer(config_path=str(toml), completion=down).review(ctx)
    assert not result.approved and result.findings[-1].rule == "falsify/incomplete-review"


def test_command_reviewer_cost_property_is_charged_and_budget_is_passed(config, repo, tmp_path):
    script = tmp_path / "rev.py"
    script.write_text(
        "import json, sys\n"
        "json.dump({'runs': [{'results': [], 'properties': {'costUsd': 0.25}}], 'seen': sys.argv[2]},\n"
        "          open(sys.argv[1], 'w'))\n")
    ctx, guard = _review_ctx(config, repo)
    left = min(guard.remaining().values()) / config.budget.usd_to_currency

    result = ExternalCommandReviewer(f"{sys.executable} {script} {{sarif}} {{budget_usd}}", name="ext",
                                     sarif_path=str(tmp_path / "out.sarif")).review(ctx)

    assert result.approved
    assert json.loads((tmp_path / "out.sarif").read_text())["seen"] == f"{left:.4f}"
    assert abs(guard.by_stage["reviewer:ext"].cost - 0.25 * config.budget.usd_to_currency) < 1e-9
