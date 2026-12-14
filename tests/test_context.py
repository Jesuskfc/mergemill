"""0.2: history compaction, tool-result caps, search_code, read_file ranges and the estimate."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from conftest import FakeBackend, call, say
from mergemill.budget import BudgetGuard, SpendStore
from mergemill.config import WorkspaceConfig, load_config, parse_config
from mergemill.estimate import estimate_run
from mergemill.llm import LLMClient
from mergemill.stages.base import COMPACTED_PREFIX, RunContext, agent_loop, cap_text, compact_history
from mergemill.tools import ToolError, Workspace, WorkspaceViolation
from mergemill.types import Issue

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- compaction
def _ctx(config, repo, backend):
    store = SpendStore(config.budget.db_path)
    guard = BudgetGuard(config.budget, store, "acme/widgets#1", "r")
    return RunContext(config, Issue(1, "t"), Workspace(repo, config.workspace), LLMClient(config, guard, backend))


def _full_tool_results(messages):
    return [m for m in messages if m["role"] == "tool" and not m["content"].startswith(COMPACTED_PREFIX)]


def test_history_stays_bounded_in_a_long_loop(config_dict, repo):
    keep, cap, turns = 3, 1000, 30
    config_dict["stages"]["coder"]["max_iterations"] = turns + 5
    config_dict["budget"].update(max_per_run=100, max_per_issue=100, max_per_day=100)
    config_dict["context"] = {"keep_last_turns": keep, "max_tool_result_chars": cap}
    config = parse_config(config_dict)
    (repo / "big.py").write_text("".join(f"value_{i} = {i}  # some padding text here\n" for i in range(2000)))

    sizes, full_counts = [], []

    def step(i):
        def f(messages):
            sizes.append(len(json.dumps(messages)))
            full = _full_tool_results(messages)
            full_counts.append(len(full))
            assert all(len(m["content"]) <= cap + 60 for m in full)  # per-result cap
            # system prompt and task are never touched
            assert messages[0]["role"] == "system" and messages[1]["content"].startswith("TASK")
            if i % 2:
                return call("read_file", path="big.py")
            return call("write_file", path="new.py", content="x" * 5000)
        return f

    backend = FakeBackend({"fake/coder": [step(i) for i in range(turns)] + [say("done")]})
    out = agent_loop(_ctx(config, repo, backend), stage="coder", system="SYS", user="TASK: do it", read_only=False)

    assert out == "done"
    assert max(full_counts) == keep  # never more than K verbatim tool results
    # After the first K turns, each extra turn adds only a short compacted turn, not a full result.
    # (compare calls whose verbatim window has the same write/read mix: indices of equal parity)
    growth_per_turn = (sizes[28] - sizes[10]) / 18
    assert growth_per_turn < 400, growth_per_turn
    assert sizes[-1] < keep * (cap + 5500) + turns * 400 + 2000
    # Tool-call / tool-result pairing survives compaction, and old write_file content is elided.
    final = backend.calls[-1]["messages"]
    ids = {tc["id"] for m in final if m["role"] == "assistant" for tc in m.get("tool_calls", [])}
    assert ids == {m["tool_call_id"] for m in final if m["role"] == "tool"}
    first_write = next(m for m in final if m["role"] == "assistant" and m.get("tool_calls"))
    assert "<5000 chars omitted>" in first_write["tool_calls"][0]["function"]["arguments"]
    assert any("read_file big.py -> " in m["content"] and "(omitted)" in m["content"] for m in final)
    assert not any(k.startswith("_") for m in final for k in m)  # bookkeeping never sent to the model


def test_compact_history_is_deterministic_and_idempotent():
    def build():
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        for i in range(5):
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"id": f"c{i}", "type": "function",
                                         "function": {"name": "run_command",
                                                      "arguments": json.dumps({"command": "pytest -q"})}}]})
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"$ pytest -q\nexit=1\n{'E' * 3000}"})
        return msgs

    a, b = build(), build()
    assert compact_history(a, 2) == 3
    compact_history(b, 2)
    assert a == b
    snapshot = json.dumps(a)
    compact_history(a, 2)
    assert json.dumps(a) == snapshot
    assert a[3]["content"] == f"{COMPACTED_PREFIX}run_command 'pytest -q' -> exit=1 (output omitted)"
    assert a[-1]["content"].startswith("$ pytest -q")  # recent turns untouched


def test_cap_text_keeps_head_and_tail():
    text = "HEAD" + "x" * 10_000 + "TAIL"
    out = cap_text(text, 300)
    assert out.startswith("HEAD") and out.endswith("TAIL") and "omitted" in out and len(out) < 400
    assert cap_text("short", 300) == "short"


# --------------------------------------------------------------- search_code
@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("def handler():\n    return 'needle'\n")
    (root / "src" / "b.txt").write_text("needle in text\n")
    (root / ".env").write_text("SECRET_NEEDLE=1\n")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("needle = git\n")
    (root / "keys").mkdir()
    (root / "keys" / "id.pem").write_text("needle private\n")
    cfg = WorkspaceConfig(allow_write=["src/**"], commands=[f"{sys.executable} -c"], search_max_results=50)
    return Workspace(root, cfg)


def test_search_code_finds_matches_with_locations(ws):
    out = ws.search_code("needle")
    assert "src/a.py:2: return 'needle'" in out and "src/b.txt:1: needle in text" in out
    assert ws.search_code("needle", glob="*.py").splitlines() == ["src/a.py:2: return 'needle'"]
    assert ws.search_code("HANDLER", ignore_case=True).startswith("src/a.py:1:")
    assert ws.search_code("nothing-like-this") == "(no matches)"


def test_search_code_never_reads_denied_paths(ws):
    out = ws.search_code("needle|SECRET|private")
    assert ".env" not in out and ".git" not in out and "id.pem" not in out and "SECRET" not in out
    with pytest.raises(WorkspaceViolation, match="deny"):
        ws.search_code("x", path=".env")
    with pytest.raises(WorkspaceViolation, match="deny"):
        ws.search_code("x", path=".git")


@pytest.mark.parametrize("path", ["..", "../", "/etc", "src/../.."])
def test_search_code_stays_in_workspace(ws, path):
    with pytest.raises(WorkspaceViolation, match="outside the workspace"):
        ws.search_code("root", path=path)


def test_search_code_ignores_symlinks_out_of_the_workspace_or_into_denied_files(ws, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("needle outside\n")
    os.symlink(outside, ws.root / "src" / "link_out.txt")
    os.symlink(ws.root / ".env", ws.root / "src" / "link_env.txt")
    out = ws.search_code("needle|SECRET")
    assert "outside" not in out and "SECRET" not in out and "link_" not in out


def test_search_code_result_limit_and_bad_regex(ws):
    (ws.root / "src" / "many.py").write_text("".join(f"hit_{i} = 1\n" for i in range(200)))
    out = ws.search_code("hit_", path="src/many.py")
    assert len([ln for ln in out.splitlines() if ln.startswith("src/")]) == 50 and "stopped at 50" in out
    assert len(ws.search_code("hit_", max_results=5).splitlines()) == 6  # 5 matches + note
    with pytest.raises(ToolError, match="invalid regex"):
        ws.search_code("(unclosed")
    # available to read-only stages, errors come back as text
    assert ws.dispatch("search_code", {"pattern": "needle"}, read_only=True).startswith("src/a.py")
    assert ws.dispatch("search_code", {"pattern": "x", "path": "../"}, read_only=True).startswith("ERROR")


def test_read_file_line_range(ws):
    (ws.root / "src" / "long.py").write_text("".join(f"line {i}\n" for i in range(1, 101)))
    assert ws.read_file("src/long.py", start_line=10, end_line=12) == \
        "[src/long.py lines 10-12 of 100]\nline 10\nline 11\nline 12\n"
    assert ws.read_file("src/long.py", start_line=99).endswith("line 99\nline 100\n")
    assert ws.read_file("src/long.py", end_line=1) == "[src/long.py lines 1-1 of 100]\nline 1\n"
    for bad in ({"start_line": 0}, {"start_line": 200}, {"start_line": 5, "end_line": 2}, {"start_line": "3"}):
        with pytest.raises(ToolError):
            ws.read_file("src/long.py", **bad)
    with pytest.raises(WorkspaceViolation):
        ws.read_file(".env", start_line=1)


# ------------------------------------------------------------------ estimate
def test_estimate_drops_with_compaction_on_example_yaml():
    cfg = load_config(ROOT / "factory.example.yaml")
    new, old = estimate_run(cfg), estimate_run(cfg, compaction=False)
    assert new.worst < old.worst
    assert new.stages[1].cost_worst < 0.6 * old.stages[1].cost_worst  # coder: no longer quadratic
    # Same pipeline shape as 0.1 (no fix rounds or built-in reviewer).
    block = cfg.model_copy(update={
        "review": cfg.review.model_copy(update={"mode": "block"}),
        "reviewers": [r for r in cfg.reviewers if r.type == "llm"],
    })
    v01 = estimate_run(block, compaction=False)
    assert v01.worst == pytest.approx(26.05, abs=0.5)  # the 0.1 figure, reproduced
    assert estimate_run(block).worst < 0.6 * v01.worst
    assert not estimate_run(block).fix_rounds


def test_estimate_fix_rounds_and_compaction_formula(config):
    est = estimate_run(config)
    names = [s.stage for s in est.fix_rounds]
    assert names == ["coder-fix", "reviewer-fix"]
    coder, coder_fix = est.stages[1], est.fix_rounds[0]
    assert coder_fix.cost_worst == pytest.approx(coder.cost_worst * config.review.max_fix_rounds)
    assert coder_fix.cost_expected == 0
    assert "coder-fix" in est.to_text()
    # keep_last_turns >= max_iterations: nothing is ever compacted, so both models agree
    big = config.model_copy(update={"context": config.context.model_copy(update={"keep_last_turns": 100})})
    assert estimate_run(big).stages[1].cost_worst == pytest.approx(estimate_run(big, compaction=False).stages[1].cost_worst)
