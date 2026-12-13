from __future__ import annotations

import os
import sys

import pytest

from mergemill.config import WorkspaceConfig
from mergemill.tools import Workspace, WorkspaceViolation, ToolError, glob_match


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("x = 1\n")
    (root / ".env").write_text("SECRET=1\n")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n")
    cfg = WorkspaceConfig(allow_write=["src/**", "tests/**"], commands=[f"{sys.executable} -c"],
                          command_timeout=5)
    return Workspace(root, cfg)


def test_glob_match():
    assert glob_match("src/a/b.py", ["src/**"])
    assert glob_match("a.py", ["**/*.py"])
    assert glob_match("x/.env", ["**/.env"]) and glob_match(".env", ["**/.env"])
    assert not glob_match("srcx/a.py", ["src/**"])
    assert not glob_match("src/a/b.py", ["src/*.py"])


@pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", "src/../../outside.txt"])
def test_write_outside_workspace_raises(ws, path, tmp_path):
    with pytest.raises(WorkspaceViolation, match="outside the workspace"):
        ws.write_file(path, "nope")
    assert not (tmp_path / "outside.txt").exists()


def test_read_outside_workspace_raises(ws):
    with pytest.raises(WorkspaceViolation):
        ws.read_file("/etc/passwd")


def test_symlink_escape_is_blocked(ws, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    os.symlink(secret, ws.root / "src" / "link.txt")
    with pytest.raises(WorkspaceViolation):
        ws.read_file("src/link.txt")
    with pytest.raises(WorkspaceViolation):
        ws.write_file("src/link.txt", "overwrite")
    assert secret.read_text() == "top secret"


def test_denylist_and_allowlist(ws):
    with pytest.raises(WorkspaceViolation, match="deny"):
        ws.read_file(".env")
    with pytest.raises(WorkspaceViolation, match="deny"):
        ws.write_file(".git/config", "evil")
    with pytest.raises(WorkspaceViolation, match="allow_write"):
        ws.write_file("setup.py", "evil")
    assert ".env" not in ws.list_files() and ".git/config" not in ws.list_files()


def test_write_read_replace(ws):
    assert "wrote" in ws.write_file("src/new/b.py", "y = 2\n")
    assert ws.read_file("src/new/b.py") == "y = 2\n"
    ws.replace_in_file("src/a.py", "x = 1", "x = 42")
    assert ws.read_file("src/a.py") == "x = 42\n"
    with pytest.raises(ToolError, match="exactly once"):
        ws.replace_in_file("src/a.py", "missing", "z")
    assert ws.changed == {"src/new/b.py", "src/a.py"}


def test_dispatch_returns_errors_as_text_and_records_violations(ws):
    out = ws.dispatch("write_file", {"path": "../x", "content": "1"})
    assert out.startswith("ERROR:") and ws.violations
    assert ws.dispatch("write_file", {"path": "src/a.py", "content": "1"}, read_only=True).startswith("ERROR: unknown")
    assert ws.dispatch("read_file", {"wrong": 1}).startswith("ERROR: bad arguments")


def test_commands_allowlist_timeout_and_env(ws, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_should_not_leak")
    out = ws.run(f"{sys.executable} -c \"import os; print(os.environ.get('GITHUB_TOKEN'))\"")
    assert "exit=0" in out and "None" in out and "ghp_" not in out
    with pytest.raises(WorkspaceViolation, match="not allowed"):
        ws.run("rm -rf /")
    with pytest.raises(WorkspaceViolation):
        ws.run(f"{sys.executable} evil.py")  # prefix must match '<python> -c'
    out = ws.run(f"{sys.executable} -c \"import time; time.sleep(10)\"")
    assert "timed out" in out


def test_tool_specs(ws):
    names = [s["function"]["name"] for s in ws.tool_specs()]
    assert names == ["list_files", "read_file", "search_code", "write_file", "replace_in_file", "run_command"]
    assert [s["function"]["name"] for s in ws.tool_specs(read_only=True)] == ["list_files", "read_file",
                                                                              "search_code"]
