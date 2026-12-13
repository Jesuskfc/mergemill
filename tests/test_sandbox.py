"""0.2: optional Docker sandbox. docker itself is never executed here: subprocess is mocked."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from conftest import FakeBackend, happy_scripts
from mergemill import sandbox as sb
from mergemill.config import ConfigError, SandboxConfig, WorkspaceConfig, parse_config
from mergemill.pipeline import Pipeline
from mergemill.tools import Workspace


def docker_cfg(**kw) -> SandboxConfig:
    return SandboxConfig(mode="docker", **kw)


def test_build_docker_argv(tmp_path):
    cfg = docker_cfg(image="python:3.12-slim", cpus=1.5, memory="1g", env={"PIP_NO_INPUT": "1"},
                     extra_args=["--tmpfs", "/tmp"])
    argv = sb.build_docker_argv(cfg, tmp_path, ["pytest", "-q"], "mergemill-test")
    assert argv[:4] == ["docker", "run", "--rm", "--name"]
    assert "--network=none" in argv
    assert argv[argv.index("-v") + 1] == f"{tmp_path.resolve()}:/work"
    assert argv[argv.index("-w") + 1] == "/work"
    assert argv[argv.index("--cpus") + 1] == "1.5" and argv[argv.index("--memory") + 1] == "1g"
    assert "--cap-drop" in argv and "no-new-privileges" in argv and "--pids-limit" in argv
    assert "PIP_NO_INPUT=1" in argv and "PYTHONDONTWRITEBYTECODE=1" in argv
    # image, then the command, at the very end; extra args just before the image
    assert argv[-3:] == ["python:3.12-slim", "pytest", "-q"]
    assert argv[-5:-3] == ["--tmpfs", "/tmp"]
    assert "--network=bridge" in sb.build_docker_argv(docker_cfg(network="bridge"), tmp_path, ["x"], "n")


def test_run_in_docker_never_forwards_host_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_should_not_leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    run = MagicMock(return_value=subprocess.CompletedProcess([], 0, "1 passed\n", ""))
    monkeypatch.setattr(sb.subprocess, "run", run)

    res = sb.run_in_docker(docker_cfg(), ["pytest", "-q"], tmp_path, 60, 1000)

    assert res.ok and "1 passed" in res.output and res.command.startswith("[docker python:3.12-slim]")
    argv, kwargs = run.call_args.args[0], run.call_args.kwargs
    assert kwargs["timeout"] == 60
    assert "GITHUB_TOKEN" not in kwargs["env"] and "ANTHROPIC_API_KEY" not in kwargs["env"]
    assert not any("leak" in a or "TOKEN" in a or "API_KEY" in a for a in argv)


def test_run_in_docker_timeout_kills_the_container(tmp_path, monkeypatch):
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        if argv[1] == "run":
            raise subprocess.TimeoutExpired(argv, kw["timeout"])
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(sb.subprocess, "run", fake_run)
    res = sb.run_in_docker(docker_cfg(), ["pytest"], tmp_path, 5, 1000)
    assert res.timed_out and "container killed" in res.output
    name = calls[0][calls[0].index("--name") + 1]
    assert calls[1] == ["docker", "kill", name]


def test_agent_commands_and_tests_go_through_docker(tmp_path, monkeypatch, config_dict):
    run = MagicMock(return_value=subprocess.CompletedProcess([], 0, "ok\n", ""))
    monkeypatch.setattr(sb.subprocess, "run", run)
    ws = Workspace(tmp_path, WorkspaceConfig(commands=["pytest"]), sandbox=docker_cfg())
    out = ws.run("pytest -q tests")
    assert "[docker python:3.12-slim] pytest -q tests" in out
    assert run.call_args.args[0][-4:] == ["python:3.12-slim", "pytest", "-q", "tests"]

    from mergemill.stages import RunContext, run_tests

    config_dict["sandbox"] = {"mode": "docker", "image": "python:3.11-slim"}
    config_dict["tests"]["commands"] = ["pytest -q"]
    cfg = parse_config(config_dict)
    results = run_tests(RunContext(cfg, None, ws, None))
    assert results[0].ok and run.call_args.args[0][-3:] == ["python:3.11-slim", "pytest", "-q"]


def test_host_mode_does_not_use_docker(tmp_path, monkeypatch):
    called = MagicMock()
    monkeypatch.setattr(sb, "run_in_docker", called)
    ws = Workspace(tmp_path, WorkspaceConfig(commands=[f"{sys.executable} -c"]))
    assert "exit=0" in ws.run(f"{sys.executable} -c \"print(1)\"")
    called.assert_not_called()


def test_check_sandbox_errors(monkeypatch):
    sb.check_sandbox(SandboxConfig())  # host: nothing to check
    monkeypatch.setattr(sb.shutil, "which", lambda name: None)
    with pytest.raises(sb.SandboxUnavailable, match="not found on PATH"):
        sb.check_sandbox(docker_cfg())
    monkeypatch.setattr(sb.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(sb.subprocess, "run",
                        MagicMock(return_value=subprocess.CompletedProcess([], 1, "", "Cannot connect to the Docker daemon")))
    with pytest.raises(sb.SandboxUnavailable, match="daemon is not reachable"):
        sb.check_sandbox(docker_cfg())


def test_pipeline_refuses_docker_mode_without_docker_before_spending(config_dict, repo, issue, store, monkeypatch):
    monkeypatch.setattr(sb.shutil, "which", lambda name: None)
    config_dict["sandbox"] = {"mode": "docker"}
    cfg = parse_config(config_dict)
    backend = FakeBackend(happy_scripts())
    report = Pipeline(cfg, repo, backend=backend, store=store, run_id="x").run(issue, publish=False)
    assert report.status == "error"
    assert "sandbox.mode is 'docker'" in report.errors[0]
    assert backend.calls == [] and report.total_cost == 0
    assert report.branch == ""  # stopped before creating a branch


def test_sandbox_config_rejects_secret_env():
    with pytest.raises(ConfigError, match="credentials"):
        parse_config({"sandbox": {"mode": "docker", "env": {"OPENAI_API_KEY": "x"}}})
    with pytest.raises(ConfigError):
        parse_config({"sandbox": {"mode": "podman"}})
