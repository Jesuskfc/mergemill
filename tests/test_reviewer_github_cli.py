from __future__ import annotations

import json
import sys
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from conftest import git
from mergemill.cli import app
from mergemill.github import GitHubClient, GitHubError, GitRepo
from mergemill.stages.reviewer import ExternalCommandReviewer, ReviewContext, parse_sarif, parse_verdict
from mergemill.types import TestReport


# ------------------------------------------------------------------ reviewer
def test_parse_verdict():
    ok, findings, summary = parse_verdict('thinking {"x": 1} ... {"verdict": "approve", "summary": "s", "findings": []}')
    assert ok and summary == "s" and findings == []
    ok, findings, _ = parse_verdict('{"verdict": "approve", "findings": [{"severity": "error", "message": "m"}]}')
    assert not ok  # approve with an error finding is still a block
    ok, findings, _ = parse_verdict("no json here")
    assert not ok and findings[0].rule == "reviewer-output"


def test_parse_sarif_default_level():
    f = parse_sarif({"runs": [{"results": [{"message": {"text": "m"}}]}]})
    assert f[0].severity == "warning"


def _ctx(tmp_path):
    run = MagicMock()
    run.workspace.root = tmp_path
    run.config.github.base_branch = "main"
    run.config.budget.usd_to_currency = 1.0
    run.llm.guard.remaining.return_value = {"run": 1.0, "issue": 2.0, "day": 5.0}
    return ReviewContext(run=run, plan="p", diff="--- a\n+++ b\n", tests=TestReport(True, 1))


def _sarif_script(tmp_path, level):
    s = tmp_path / "rev.py"
    s.write_text(
        "import json, sys\n"
        f"json.dump({{'runs': [{{'results': [{{'level': '{level}', 'message': {{'text': 'x'}}}}]}}]}}, open(sys.argv[1], 'w'))\n"
        "assert open(sys.argv[2]).read().startswith('---')\n"
    )
    return f"{sys.executable} {s} {{sarif}} {{diff}}"


def test_external_reviewer_blocks_and_approves(tmp_path):
    assert not ExternalCommandReviewer(_sarif_script(tmp_path, "error")).review(_ctx(tmp_path)).approved
    assert ExternalCommandReviewer(_sarif_script(tmp_path, "note")).review(_ctx(tmp_path)).approved
    assert not ExternalCommandReviewer(_sarif_script(tmp_path, "note"), block_on="note").review(_ctx(tmp_path)).approved


def test_external_reviewer_without_sarif_fails_closed(tmp_path):
    r = ExternalCommandReviewer(f"{sys.executable} -c pass").review(_ctx(tmp_path))
    assert not r.approved and r.findings[0].rule == "reviewer-crash"


# -------------------------------------------------------------------- github
def _resp(status, payload):
    r = MagicMock()
    r.status_code = status
    r.content = json.dumps(payload).encode()
    r.json.return_value = payload
    r.text = json.dumps(payload)
    return r


def test_github_client_with_mocked_session():
    session = MagicMock()
    session.request.side_effect = [
        _resp(200, {"number": 7, "title": "T", "body": None, "html_url": "u", "labels": [{"name": "mergemill"}]}),
        _resp(201, {"html_url": "https://github.com/o/r/pull/8"}),
        _resp(201, {"id": 1}),
    ]
    gh = GitHubClient("o/r", "fake-token", session=session)
    issue = gh.get_issue(7)
    assert (issue.title, issue.body, issue.labels) == ("T", "", ["mergemill"])
    pr = gh.create_pull(head="b", base="main", title="t", body="x", draft=True)
    assert pr["html_url"].endswith("/8")
    gh.comment_issue(7, "hi")

    method, url = session.request.call_args_list[1].args
    assert method == "POST" and url == "https://api.github.com/repos/o/r/pulls"
    assert session.request.call_args_list[1].kwargs["json"]["draft"] is True
    assert session.request.call_args_list[0].kwargs["headers"]["Authorization"] == "Bearer fake-token"
    assert session.request.call_args_list[2].args[1].endswith("/issues/7/comments")


def test_github_client_errors():
    session = MagicMock()
    session.request.return_value = _resp(404, {"message": "Not Found"})
    with pytest.raises(GitHubError, match="404"):
        GitHubClient("o/r", "t", session=session).get_issue(1)
    session.request.return_value = _resp(200, {"number": 1, "title": "x", "pull_request": {}})
    with pytest.raises(GitHubError, match="pull request"):
        GitHubClient("o/r", "t", session=session).get_issue(1)
    with pytest.raises(GitHubError):
        GitHubClient("not a slug", "t")
    with pytest.raises(GitHubError):
        GitHubClient("o/r", "")


def test_git_repo_commit_and_push_to_local_bare_remote(repo, tmp_path):
    bare = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", str(bare))
    git(repo, "remote", "add", "origin", str(bare))
    g = GitRepo(repo)
    g.create_branch("mergemill/issue-1")
    (repo / "calc.py").write_text("def add(a, b):\n    return b + a\n")
    assert "+    return b + a" in g.diff(["calc.py"])
    sha = g.commit("msg", ["calc.py"])
    g.push("origin", "mergemill/issue-1")
    assert git(bare, "rev-parse", "mergemill/issue-1").strip() == sha
    git(repo, "remote", "set-url", "origin", "git@github.com:acme/widgets.git")
    assert g.remote_slug() == "acme/widgets"


def test_failed_push_never_leaks_the_token(repo):
    """Regression (real run, 0.5.0): a push rejected by GitHub (GH007) put the whole git
    command, with the base64 AUTHORIZATION header, into the error and the run report."""
    import base64

    from mergemill.github import GitError

    token = "ghp_SECRETsecretSECRET123"
    encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    git(repo, "remote", "add", "origin", "https://127.0.0.1:9/nobody/nothing.git")
    g = GitRepo(repo)
    with pytest.raises(GitError) as exc:
        g.push("origin", "mergemill/issue-1", token)
    msg = str(exc.value)
    assert token not in msg and encoded not in msg
    assert "push" in msg


def test_git_errors_redact_auth_headers(repo):
    from mergemill.github import GitError

    g = GitRepo(repo)
    with pytest.raises(GitError) as exc:
        g.git("-c", "http.extraheader=AUTHORIZATION: basic c2VjcmV0", "no-such-command")
    assert "c2VjcmV0" not in str(exc.value)


# ----------------------------------------------------------------------- cli
@pytest.fixture
def cli_repo(repo, config_dict):
    import yaml

    (repo / "factory.yaml").write_text(yaml.safe_dump(config_dict))
    (repo / "issue.md").write_text("# Add sub\nPlease add sub().\n")
    return repo


def test_cli_validate_estimate_spend_dryrun(cli_repo, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    r = CliRunner()
    res = r.invoke(app, ["validate", "--repo", str(cli_repo)])
    assert res.exit_code == 0 and "fake/planner" in res.output
    res = r.invoke(app, ["estimate", "--repo", str(cli_repo)])
    assert res.exit_code == 0 and "coder" in res.output
    res = r.invoke(app, ["spend", "--repo", str(cli_repo)])
    assert res.exit_code == 0 and "Total: 0.0000" in res.output
    res = r.invoke(app, ["run", "--repo", str(cli_repo), "--issue", "3", "--dry-run",
                         "--issue-file", str(cli_repo / "issue.md")])
    assert res.exit_code == 0 and "worst" in res.output and "Spent today" in res.output
    res = r.invoke(app, ["run", "--repo", str(cli_repo), "--issue", "3"])
    assert res.exit_code == 2  # no token and no issue file


def test_cli_bad_config(tmp_path):
    (tmp_path / "factory.yaml").write_text("budget: {max_per_run: -5}\n")
    res = CliRunner().invoke(app, ["validate", "--repo", str(tmp_path)])
    assert res.exit_code == 2


def test_external_reviewer_sarif_dir_and_pass_env(tmp_path, monkeypatch):
    """falsify-style reviewer: writes {sarif_dir}/review.sarif and needs its own API key."""
    monkeypatch.setenv("REVIEWER_API_KEY", "secret")
    script = tmp_path / "rev.py"
    script.write_text(
        "import json, os, sys, pathlib\n"
        "level = 'error' if os.environ.get('REVIEWER_API_KEY') != 'secret' else 'note'\n"
        "out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'review.sarif').write_text(json.dumps({'runs': [{'results': [\n"
        "  {'level': level, 'message': {'text': 'key seen' if level == 'note' else 'no key'}}]}]}))\n")
    cmd = f"{sys.executable} {script} {{sarif_dir}}"
    # Without pass_env the key is scrubbed -> reviewer sees no key -> error -> block.
    assert not ExternalCommandReviewer(cmd).review(_ctx(tmp_path)).approved
    # With pass_env the key reaches the reviewer -> note only -> approve.
    r = ExternalCommandReviewer(cmd, pass_env=["REVIEWER_API_KEY"]).review(_ctx(tmp_path))
    assert r.approved and r.findings[0].message == "key seen"
