"""Shared fixtures: a temporary git repo and a fake, offline LLM backend."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Callable

import pytest

from mergemill.budget import SpendStore
from mergemill.config import parse_config
from mergemill.llm import Completion, ToolCall
from mergemill.types import Issue

Step = Completion | Callable[[list[dict]], Completion]


class FakeBackend:
    """Scripted backend: one queue of responses per model name. No network, no keys."""

    def __init__(self, scripts: dict[str, list[Step]], prompt_tokens: int = 1000, completion_tokens: int = 200):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.calls: list[dict] = []
        self.pt, self.ct = prompt_tokens, completion_tokens

    def complete(self, *, model, messages, tools, max_tokens, temperature, params) -> Completion:
        self.calls.append({"model": model, "messages": messages, "tools": tools})
        queue = self.scripts.get(model)
        if not queue:
            raise AssertionError(f"fake backend: no scripted response left for {model}")
        step = queue.pop(0)
        out = step(messages) if callable(step) else step
        if not out.prompt_tokens:
            out.prompt_tokens = self.pt
        if not out.completion_tokens:
            out.completion_tokens = self.ct
        return out


_n = 0


def call(name: str, **args) -> Completion:
    """A completion that requests one tool call."""
    global _n
    _n += 1
    return Completion(content=None, tool_calls=[ToolCall(id=f"call_{_n}", name=name, arguments=args)])


def say(text: str) -> Completion:
    return Completion(content=text)


APPROVE = say('Looks correct.\n{"verdict": "approve", "summary": "ok", "findings": []}')
BLOCK = say('{"verdict": "block", "summary": "bug", "findings": '
            '[{"severity": "error", "file": "calc.py", "line": 4, "message": "sub is wrong for negatives"}]}')

CALC = "def add(a, b):\n    return a + b\n"
TEST_CALC = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    (r / "tests").mkdir(parents=True)
    (r / "calc.py").write_text(CALC)
    (r / "tests" / "test_calc.py").write_text(TEST_CALC)
    (r / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n")
    git(r, "init", "-q", "-b", "main")
    git(r, "config", "user.email", "test@example.com")
    git(r, "config", "user.name", "Test")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "init")
    return r


@pytest.fixture
def config_dict(tmp_path: Path) -> dict:
    return {
        "models": {"default": "fake/coder"},
        "stages": {
            "planner": {"model": "fake/planner", "max_iterations": 4},
            "coder": {"max_iterations": 8},
            "reviewer": {"model": "fake/reviewer", "max_iterations": 3},
            "tester": {"max_retries": 1},
        },
        "pricing": {m: {"input_per_mtok": 3.0, "output_per_mtok": 15.0}
                    for m in ("fake/planner", "fake/coder", "fake/reviewer")},
        "budget": {"max_per_run": 1.0, "max_per_issue": 2.0, "max_per_day": 5.0,
                   "db_path": str(tmp_path / "spend.db")},
        "tests": {"commands": [f"{sys.executable} -m pytest -q -p no:cacheprovider"], "timeout": 120},
        "workspace": {"allow_write": ["*.py", "tests/**"], "commands": [sys.executable]},
        "github": {"repo": "acme/widgets"},
    }


@pytest.fixture
def config(config_dict):
    return parse_config(config_dict)


@pytest.fixture
def store(config):
    s = SpendStore(config.budget.db_path)
    yield s
    s.close()


@pytest.fixture
def issue() -> Issue:
    return Issue(number=7, title="Add a subtract function", body="calc.py needs sub(a, b).",
                 url="https://github.com/acme/widgets/issues/7")


SUB_IMPL = "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n"
TEST_SUB = "from calc import sub\n\n\ndef test_sub():\n    assert sub(5, 3) == 2\n"


def happy_scripts(reviewer: list[Step] | None = None) -> dict[str, list[Step]]:
    return {
        "fake/planner": [call("read_file", path="calc.py"),
                         say("1. Add `sub(a, b)` to calc.py\n2. Add tests/test_sub.py")],
        "fake/coder": [call("replace_in_file", path="calc.py", old=CALC, new=SUB_IMPL),
                       call("write_file", path="tests/test_sub.py", content=TEST_SUB),
                       say("Added sub() and a test.")],
        "fake/reviewer": reviewer or [call("read_file", path="calc.py"), APPROVE],
    }
