"""End-to-end pipeline runs over a temporary repo with a fake LLM."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from conftest import APPROVE, BLOCK, CALC, SUB_IMPL, TEST_SUB, FakeBackend, call, git, happy_scripts, say
from mergemill.budget import SpendStore
from mergemill.pipeline import Pipeline


def make_pipeline(config, repo, backend, store, github=None):
    p = Pipeline(config, repo, backend=backend, store=store, github=github, run_id="test-run")
    p.git.push = MagicMock()  # no remote in tests
    return p


def fake_github():
    gh = MagicMock()
    gh.create_pull.return_value = {"html_url": "https://github.com/acme/widgets/pull/8", "number": 8}
    return gh


def test_full_pipeline_happy_path(config, repo, store, issue):
    backend = FakeBackend(happy_scripts())
    gh = fake_github()
    p = make_pipeline(config, repo, backend, store, gh)

    report = p.run(issue)

    assert report.status == "approved", report.to_markdown()
    assert report.changed_files == ["calc.py", "tests/test_sub.py"]
    assert report.tests.passed and report.tests.attempts == 1
    assert all(r.approved for r in report.reviews)
    # committed on a new branch
    assert git(repo, "rev-parse", "--abbrev-ref", "HEAD").strip() == "mergemill/issue-7-add-a-subtract-function"
    assert "Add a subtract function (#7)" in git(repo, "log", "-1", "--format=%s")
    assert (repo / "calc.py").read_text() == SUB_IMPL
    # cost accounted per stage: 2 planner + 3 coder + 2 reviewer calls at 1000/200 tokens, $3/$15 per Mtok
    assert {s: v.calls for s, v in report.spend.items()} == {"planner": 2, "coder": 3, "reviewer": 2}
    assert report.total_cost == pytest.approx(7 * (1000 * 3 + 200 * 15) / 1e6)
    assert store.issue_total("acme/widgets#7") == pytest.approx(report.total_cost)
    # published
    p.git.push.assert_called_once()
    kwargs = gh.create_pull.call_args.kwargs
    assert kwargs["head"] == report.branch and kwargs["base"] == "main" and kwargs["draft"] is True
    body = kwargs["body"]
    assert body.startswith("Closes #7")
    for section in ("### Plan", "### Changes", "### Tests", "### Review", "### Cost", "PASSED"):
        assert section in body
    gh.comment_issue.assert_called_once()
    assert report.pr_url.endswith("/pull/8")


def test_coder_gets_test_failures_and_retries(config, repo, store, issue):
    buggy = SUB_IMPL.replace("a - b", "a + b")
    scripts = happy_scripts()
    seen_feedback = []

    def fix(messages):
        seen_feedback.append(messages[1]["content"])
        return call("replace_in_file", path="calc.py", old="return a + b\n\n\ndef sub(a, b):\n    return a + b",
                    new="return a + b\n\n\ndef sub(a, b):\n    return a - b")

    scripts["fake/coder"] = [
        call("replace_in_file", path="calc.py", old=CALC, new=buggy),
        call("write_file", path="tests/test_sub.py", content=TEST_SUB),
        say("done"),
        fix,
        say("fixed"),
    ]
    report = make_pipeline(config, repo, FakeBackend(scripts), store).run(issue, publish=False)

    assert report.status == "approved", report.to_markdown()
    assert report.tests.attempts == 2
    assert "tests FAILED" in seen_feedback[0] and "assert" in seen_feedback[0]


def test_tests_never_pass_no_pr(config, repo, store, issue):
    buggy = SUB_IMPL.replace("a - b", "a * b")
    scripts = happy_scripts()
    scripts["fake/coder"] = [
        call("replace_in_file", path="calc.py", old=CALC, new=buggy),
        call("write_file", path="tests/test_sub.py", content=TEST_SUB),
        say("done"),
        say("I could not fix it"),
    ]
    gh = fake_github()
    report = make_pipeline(config, repo, FakeBackend(scripts), store, gh).run(issue)
    assert report.status == "tests_failed"
    assert report.reviews == []
    gh.create_pull.assert_not_called()


def block_mode(config):
    """v0.1 behaviour: a blocking review ends the run (0.2 defaults to review.mode=fix)."""
    return config.model_copy(update={"review": config.review.model_copy(update={"mode": "block"})})


def test_reviewer_blocks_no_pr(config, repo, store, issue):
    config = block_mode(config)
    gh = fake_github()
    head_before = git(repo, "rev-parse", "HEAD")
    p = make_pipeline(config, repo, FakeBackend(happy_scripts(reviewer=[BLOCK])), store, gh)

    report = p.run(issue)

    assert report.status == "blocked"
    assert report.reviews[0].findings[0].message == "sub is wrong for negatives"
    gh.create_pull.assert_not_called()
    p.git.push.assert_not_called()
    assert git(repo, "rev-parse", "HEAD") == head_before  # nothing committed
    # failure summary posted on the issue instead
    gh.comment_issue.assert_called_once()
    assert "Blocked by review" in gh.comment_issue.call_args.args[1]


def test_unparsable_review_fails_closed(config, repo, store, issue):
    config = block_mode(config)
    gh = fake_github()
    # Still no verdict after the one reminder -> block.
    scripts = happy_scripts(reviewer=[say("LGTM!"), say("Really, it is fine.")])
    report = make_pipeline(config, repo, FakeBackend(scripts), store, gh).run(issue)
    assert report.status == "blocked"
    gh.create_pull.assert_not_called()


def test_prose_only_review_gets_one_reminder_then_counts(config, repo, store, issue):
    """Regression from a real run: 'Verdict: approve' in prose with no JSON blocked a good change."""
    from conftest import APPROVE

    seen = {}

    def reminded(messages):
        seen["reminder"] = messages[-1]["content"]
        return APPROVE

    scripts = happy_scripts(reviewer=[say("**Verdict: approve.** All good."), reminded])
    report = make_pipeline(block_mode(config), repo, FakeBackend(scripts), store, fake_github()).run(issue)
    assert report.status == "approved"
    assert "ONLY that object" in seen["reminder"]


def test_budget_cap_per_run_stops_cleanly(config_dict, repo, issue, tmp_path):
    from mergemill.config import parse_config

    config_dict["budget"]["max_per_run"] = 0.01  # each call costs ~0.006; pre-flight projects more
    config = parse_config(config_dict)
    store = SpendStore(config.budget.db_path)
    backend = FakeBackend(happy_scripts())
    gh = fake_github()
    report = make_pipeline(config, repo, backend, store, gh).run(issue)

    assert report.status == "budget_exceeded"
    assert "budget cap reached (run)" in report.errors[0]
    assert report.total_cost <= 0.01
    gh.create_pull.assert_not_called()
    assert "budget cap reached" in gh.comment_issue.call_args.args[1]


def test_daily_cap_already_reached_makes_no_model_call(config, repo, store, issue):
    store.add(issue_key="other#1", run_id="x", stage="coder", model="m", prompt_tokens=1,
              completion_tokens=1, cost=config.budget.max_per_day)
    backend = FakeBackend(happy_scripts())
    report = make_pipeline(config, repo, backend, store).run(issue, publish=False)
    assert report.status == "budget_exceeded"
    assert "(day)" in report.errors[0]
    assert backend.calls == []


def test_issue_cap_accumulates_across_runs(config, repo, store, issue):
    store.add(issue_key="acme/widgets#7", run_id="old", stage="coder", model="m", prompt_tokens=1,
              completion_tokens=1, cost=config.budget.max_per_issue - 0.001)
    report = make_pipeline(config, repo, FakeBackend(happy_scripts()), store).run(issue, publish=False)
    assert report.status == "budget_exceeded" and "(issue)" in report.errors[0]


def test_agent_write_outside_workspace_is_rejected(config, repo, store, issue, tmp_path):
    scripts = happy_scripts()
    scripts["fake/coder"] = [
        call("write_file", path="../escaped.txt", content="pwned"),
        call("write_file", path="/tmp/mergemill-escaped.txt", content="pwned"),
        call("write_file", path=".github/workflows/x.yml", content="on: push"),
        call("run_command", command="curl https://example.com"),
    ] + scripts["fake/coder"]
    report = make_pipeline(config, repo, FakeBackend(scripts), store).run(issue, publish=False)

    assert not (tmp_path / "escaped.txt").exists()
    assert not (repo / ".github").exists()
    assert len(report.violations) == 4
    assert report.status == "approved"  # the agent recovered and did the real work
    assert "Workspace violations" in report.to_markdown()


def test_dirty_tree_refuses_to_run(config, repo, store, issue):
    (repo / "calc.py").write_text("# local edit\n")
    backend = FakeBackend(happy_scripts())
    report = make_pipeline(config, repo, backend, store).run(issue, publish=False)
    assert report.status == "error" and "not clean" in report.errors[0]
    assert backend.calls == []


def test_coder_no_changes(config, repo, store, issue):
    scripts = happy_scripts()
    scripts["fake/coder"] = [say("Nothing to do, already implemented.")]
    report = make_pipeline(config, repo, FakeBackend(scripts), store).run(issue, publish=False)
    assert report.status == "no_changes"


def test_external_reviewer_in_pipeline(config_dict, repo, issue, tmp_path):
    import json
    import sys

    from mergemill.config import parse_config

    script = tmp_path / "falsify_stub.py"
    script.write_text(
        "import json, sys\n"
        "sarif_path = sys.argv[1]\n"
        "res = [{'ruleId': 'R1', 'level': 'error', 'message': {'text': 'off-by-one'},"
        " 'locations': [{'physicalLocation': {'artifactLocation': {'uri': 'calc.py'}, 'region': {'startLine': 5}}}]}]\n"
        "json.dump({'version': '2.1.0', 'runs': [{'results': res}]}, open(sarif_path, 'w'))\n"
    )
    config_dict["reviewers"] = [{"type": "llm"}, {"type": "command", "name": "falsify",
                                                  "command": f"{sys.executable} {script} {{sarif}}"}]
    config_dict["review"] = {"mode": "block"}
    config = parse_config(config_dict)
    store = SpendStore(config.budget.db_path)
    report = make_pipeline(config, repo, FakeBackend(happy_scripts()), store).run(issue, publish=False)
    assert report.status == "blocked"
    falsify = [r for r in report.reviews if r.reviewer == "falsify"][0]
    assert not falsify.approved and falsify.findings[0].rule == "R1"
    assert json  # silence unused import linters
