"""0.2: review.mode=fix — blocking findings go back to the coder, then tests and reviewers run again."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from conftest import APPROVE, BLOCK, CALC, SUB_IMPL, TEST_SUB, FakeBackend, call, git, happy_scripts, say
from mergemill.budget import SpendStore
from mergemill.config import parse_config
from mergemill.pipeline import Pipeline

INITIAL_CODER = [call("replace_in_file", path="calc.py", old=CALC, new=SUB_IMPL),
                 call("write_file", path="tests/test_sub.py", content=TEST_SUB),
                 say("Added sub() and a test.")]


def run(config, repo, scripts, store=None, gh=None):
    store = store or SpendStore(config.budget.db_path)
    p = Pipeline(config, repo, backend=FakeBackend(scripts), store=store, github=gh, run_id="fix-run")
    p.git.push = MagicMock()
    return p, p.run(p_issue(), publish=gh is not None)


def p_issue():
    from mergemill.types import Issue

    return Issue(number=7, title="Add a subtract function", body="calc.py needs sub(a, b).")


def fake_github():
    gh = MagicMock()
    gh.create_pull.return_value = {"html_url": "https://github.com/acme/widgets/pull/9", "number": 9}
    return gh


def edit(tag_old: str, tag_new: str, summary: str):
    """A coder fix round: one real edit, then a summary."""
    return [call("replace_in_file", path="calc.py", old=tag_old, new=tag_new), say(summary)]


def test_block_then_approve_opens_pr_with_rounds_listed(config, repo):
    assert config.review.mode == "fix"  # the 0.2 default
    seen = {}

    def fix(messages):
        seen["coder"] = messages[1]["content"]
        return call("replace_in_file", path="calc.py", old="    return a - b",
                    new="    # works for negatives too\n    return a - b")

    def second_review(messages):
        seen["reviewer"] = messages[1]["content"]
        return APPROVE

    scripts = happy_scripts(reviewer=[BLOCK, second_review])
    scripts["fake/coder"] = INITIAL_CODER + [fix, say("Handled negative numbers in sub().")]
    gh = fake_github()
    p, report = run(config, repo, scripts, gh=gh)

    assert report.status == "approved", report.to_markdown()
    # the coder got the finding with location and severity
    assert "REVIEW blocked" in seen["coder"]
    assert "[error] calc.py:4: sub is wrong for negatives (reviewer: llm-adversarial)" in seen["coder"]
    # the second review knows what was flagged before
    assert "previous round" in seen["reviewer"] and "sub is wrong for negatives" in seen["reviewer"]
    assert [r.outcome for r in report.review_rounds] == ["fixed", "approved"]
    assert report.review_rounds[0].fixed_files == ["calc.py"]
    assert report.review_rounds[0].fix_tests.passed
    assert "# works for negatives too" in (repo / "calc.py").read_text()
    # every round is billed
    assert {s: v.calls for s, v in report.spend.items()} == {"planner": 2, "coder": 5, "reviewer": 2}
    body = gh.create_pull.call_args.kwargs["body"]
    assert "### Review rounds" in body
    assert "**Round 1:** blocked by llm-adversarial" in body and "sub is wrong for negatives" in body
    assert "Fix: coder edited `calc.py`; tests PASSED" in body and "Handled negative numbers" in body
    assert "**Round 2:** approved by all reviewers" in body
    assert "works for negatives" in git(repo, "show", "HEAD")  # the fix is in the commit


def test_reviewer_that_always_blocks_ends_blocked_after_max_fix_rounds(config, repo):
    assert config.review.max_fix_rounds == 2
    scripts = happy_scripts(reviewer=[BLOCK, BLOCK, BLOCK, APPROVE])  # APPROVE must never be reached
    scripts["fake/coder"] = (INITIAL_CODER
                             + edit("    return a - b", "    return a - b  # r1", "round 1 fix")
                             + edit("  # r1", "  # r2", "round 2 fix"))
    gh = fake_github()
    head = git(repo, "rev-parse", "HEAD")
    p, report = run(config, repo, scripts, gh=gh)

    assert report.status == "blocked"
    assert len(report.review_rounds) == 3
    assert [r.outcome for r in report.review_rounds] == ["fixed", "fixed", "blocked"]
    assert report.spend["reviewer"].calls == 3 and report.spend["coder"].calls == 7
    gh.create_pull.assert_not_called()
    p.git.push.assert_not_called()
    assert git(repo, "rev-parse", "HEAD") == head
    comment = gh.comment_issue.call_args.args[1]
    assert "Blocked by review" in comment and "**Round 3:**" in comment and "max_fix_rounds reached" in comment


def test_coder_that_changes_nothing_stops_the_fix_loop_early(config, repo):
    scripts = happy_scripts(reviewer=[BLOCK, APPROVE])
    scripts["fake/coder"] = INITIAL_CODER + [say("I think the reviewer is wrong.")]
    _, report = run(config, repo, scripts)
    assert report.status == "blocked"
    assert [r.outcome for r in report.review_rounds] == ["fix_no_changes"]
    assert report.spend["reviewer"].calls == 1  # no point re-reviewing an identical diff


def test_block_mode_never_calls_the_coder_again(config_dict, repo):
    config_dict["review"] = {"mode": "block", "max_fix_rounds": 5}
    config = parse_config(config_dict)
    _, report = run(config, repo, happy_scripts(reviewer=[BLOCK]))
    assert report.status == "blocked" and report.spend["coder"].calls == 3
    assert "### Review rounds" not in report.to_markdown()


def test_budget_runs_out_in_the_middle_of_a_fix_round(config, repo):
    expensive = call("replace_in_file", path="calc.py", old="    return a - b", new="    return a - b  # fix")
    expensive.prompt_tokens = 300_000  # ~0.9 of the 1.0 run cap: the next pre-flight check must fail
    scripts = happy_scripts(reviewer=[BLOCK, APPROVE])
    scripts["fake/coder"] = INITIAL_CODER + [expensive, say("never reached")]
    gh = fake_github()
    head = git(repo, "rev-parse", "HEAD")
    p, report = run(config, repo, scripts, gh=gh)

    assert report.status == "budget_exceeded"
    assert "budget cap reached (run)" in report.errors[0]
    assert report.total_cost <= config.budget.max_per_run
    assert report.spend["coder"].calls == 4 and report.spend["reviewer"].calls == 1
    assert [r.outcome for r in report.review_rounds] == ["interrupted"]
    gh.create_pull.assert_not_called()
    p.git.push.assert_not_called()
    assert git(repo, "rev-parse", "HEAD") == head
    comment = gh.comment_issue.call_args.args[1]
    assert "budget cap reached" in comment and "Fix interrupted" in comment


def test_review_config_validation():
    from mergemill.config import ConfigError

    with pytest.raises(ConfigError):
        parse_config({"review": {"mode": "maybe"}})
    with pytest.raises(ConfigError):
        parse_config({"review": {"max_fix_rounds": -1}})
