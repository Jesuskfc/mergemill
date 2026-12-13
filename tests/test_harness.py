"""0.3: the agent harness. Fake LLM / replay backend only: no network, no keys."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from conftest import CALC, FakeBackend, call, git, happy_scripts, say
from mergemill.budget import SpendStore
from mergemill.cli import app
from mergemill.config import ConfigError, WorkspaceConfig, load_config, parse_config
from mergemill.harness import (
    HookBlocked, PermissionPolicy, ReplayBackend, ReplayError, Runtime, Tool, ToolRegistry, compare_traces,
    read_trace, workspace_tools,
)
from mergemill.llm import Completion, ToolCall
from mergemill.pipeline import Pipeline
from mergemill.tools import Workspace

ROOT = Path(__file__).resolve().parents[1]


def make_rt(config, repo, scripts, *, run_id="h1", ask=None, trace=True, store=None):
    backend = FakeBackend(scripts)
    rt = Runtime.for_repo(repo, config=config, backend=backend, store=store or SpendStore(":memory:"),
                          run_id=run_id, ask=ask, trace=trace)
    return rt, backend


def call_tool(tool: str, args: dict) -> Completion:
    """Like conftest.call, for tools whose arguments include 'name'."""
    return Completion(content=None, tool_calls=[ToolCall(id=f"k_{tool}_{len(json.dumps(args))}", name=tool,
                                                         arguments=args)])


def tool_results(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def tool_names(backend_call):
    return [t["function"]["name"] for t in backend_call["tools"] or []]


# ------------------------------------------------------------- tool registry
def test_registry_decorator_schema_and_validation():
    reg = ToolRegistry()

    @reg.tool(side_effect="read")
    def greet(name: str, times: int = 1, loud: bool | None = None) -> str:
        """Say hello."""
        return ("hi " * times) + name

    t = reg.get("greet")
    assert t.spec() == {"type": "function", "function": {
        "name": "greet", "description": "Say hello.",
        "parameters": {"type": "object", "required": ["name"], "properties": {
            "name": {"type": "string"}, "times": {"type": "integer", "default": 1}, "loud": {"type": "boolean"}}}}}
    assert t.handler(name="ana", times=2) == "hi hi ana"
    assert t.validate({"times": 2}) == "missing required argument 'name'"
    assert t.validate({"name": "x", "times": "2"}) == "argument 'times' must be of type integer"
    assert t.validate({"name": "x", "times": True}) == "argument 'times' must be of type integer"
    assert t.validate({"name": "x", "color": 1}).startswith("unexpected argument 'color'")
    assert t.validate({"name": "x"}) is None and t.validate("nope") == "arguments must be a JSON object"
    assert "greet" in reg and len(reg) == 1 and reg.specs(["greet", "missing"]) == [t.spec()]
    with pytest.raises(ValueError, match="already registered"):
        reg.register(t)
    with pytest.raises(ValueError, match="side_effect"):
        Tool("x", "d", {"type": "object"}, lambda: "", side_effect="delete")
    with pytest.raises(ValueError, match="object"):
        Tool("x", "d", {"type": "string"}, lambda: "")


def test_builtin_tools_match_the_factory_wire_format(tmp_path):
    ws = Workspace(tmp_path, WorkspaceConfig())
    tools = workspace_tools(ws)
    assert [t.spec() for t in tools] == ws.tool_specs()  # the stages send exactly what 0.2 sent
    assert {t.name: t.side_effect for t in tools} == {
        "list_files": "read", "read_file": "read", "search_code": "read",
        "write_file": "write", "replace_in_file": "write", "run_command": "exec"}


def test_command_backed_tool_from_config(config_dict, repo):
    script = "import sys; print(len(open(sys.argv[1]).readlines()))"
    config_dict["harness"] = {"tools": [{
        "name": "count_lines", "description": "Count the lines of a file",
        "command": f"{sys.executable} -c '{script}' {{path}}",
        "parameters": {"path": {"type": "string"}}, "required": ["path"],
        "side_effect": "read", "path_args": ["path"]}]}
    config = parse_config(config_dict)
    rt, backend = make_rt(config, repo, {"fake/coder": [
        call("count_lines", path="calc.py"), call("count_lines", path=".env"),
        call("count_lines", path="-rf"), call("count_lines", path="../x"), say("done")]})
    res = rt.agent("agent", mode="readonly").run("count")
    assert res.text == "done"
    assert "count_lines" in tool_names(backend.calls[0])  # read tool: offered even in readonly mode
    out = tool_results(backend.calls[-1]["messages"])
    assert out[0].endswith("exit=0\n2\n")
    assert out[1] == "ERROR: path '.env' is denied by workspace.deny"
    assert out[2] == "ERROR: argument 'path' must not start with '-'"
    assert "outside the workspace" in out[3]
    with pytest.raises(ConfigError, match="reserved"):
        config_dict["harness"]["tools"][0]["name"] = "read_file"
        Runtime.for_repo(repo, config=parse_config(config_dict), store=SpendStore(":memory:"), trace=False)


def test_python_tools_can_be_registered_on_a_runtime(config, repo):
    rt, backend = make_rt(config, repo, {"fake/coder": [call("weather", city="Madrid"), say("sunny")]})

    @rt.registry.tool(description="Current weather (fake)", side_effect="network")
    def weather(city: str) -> str:
        return f"{city}: 21C"

    res = rt.agent("agent", mode="auto").run("weather?")
    assert res.ok and tool_results(backend.calls[-1]["messages"]) == ["Madrid: 21C"]
    assert "weather" not in rt.agent("agent", mode="readonly").tools  # network tools hidden in readonly


# ------------------------------------------------------------- permissions
def test_readonly_mode_hides_and_denies_side_effects(config, repo):
    rt, backend = make_rt(config, repo, {"fake/coder": [
        call("write_file", path="calc.py", content="evil"), call("run_command", command="python -c 1"),
        say("read only")]})
    agent = rt.agent("agent", mode="readonly")
    # read tools only, plus spawn_agent (the agent profile may delegate; children inherit readonly)
    assert agent.tools.names() == ["list_files", "read_file", "search_code", "spawn_agent"]
    res = agent.run("try to write")
    assert (repo / "calc.py").read_text() == CALC
    assert tool_results(backend.calls[-1]["messages"]) == ["ERROR: unknown or unavailable tool 'write_file'",
                                                           "ERROR: unknown or unavailable tool 'run_command'"]
    # the policy itself also refuses, whatever the tool view
    d = agent.policy.decide(rt.registry.get("write_file"), {"path": "calc.py", "content": "x"})
    assert not d.allowed and d.source == "mode"
    assert res.text == "read only"


def test_ask_mode_prompts_before_write_and_exec(config, repo, monkeypatch):
    answers, prompts = iter(["n", "y", "a"]), []

    def fake_input(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    rt, backend = make_rt(config, repo, {"fake/coder": [
        call("read_file", path="calc.py"),                       # read: never asked
        call("write_file", path="a.py", content="a = 1\n"),     # n
        call("write_file", path="b.py", content="b = 1\n"),     # y
        call("write_file", path="c.py", content="c = 1\n"),     # a(lways)
        call("write_file", path="d.py", content="d = 1\n"),     # not asked again
        say("done")]})
    res = rt.agent("agent", mode="ask").run("write files")
    assert len(prompts) == 3 and all("write_file" in p and "[a]lways" in p for p in prompts)
    assert not (repo / "a.py").exists()
    assert all((repo / f).exists() for f in ("b.py", "c.py", "d.py"))
    assert res.denials == ["write_file: the user declined write_file"]
    assert rt.workspace.violations == res.denials
    assert tool_results(backend.calls[-1]["messages"])[1] == \
        "ERROR: permission denied: the user declined write_file"


def test_ask_mode_without_a_terminal_denies(config, repo, monkeypatch):
    def eof(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    rt, _ = make_rt(config, repo, {"fake/coder": [call("write_file", path="a.py", content="x"), say("ok")]})
    res = rt.agent("agent", mode="ask").run("write")
    assert not (repo / "a.py").exists() and len(res.denials) == 1


def test_profile_permissions_narrow_tools_paths_and_commands(config_dict, repo):
    config_dict["harness"] = {"permissions": {"agent": {
        "mode": "auto", "deny_tools": ["search_code"], "allow_write": ["tests/**"],
        "commands": [f"{sys.executable} -c"]}}}
    config = parse_config(config_dict)
    rt, backend = make_rt(config, repo, {"fake/coder": [
        call("write_file", path="calc.py", content="x"),
        call("write_file", path="tests/test_new.py", content="def test_x():\n    pass\n"),
        call("run_command", command=f"{sys.executable} evil.py"),
        call("run_command", command=f"{sys.executable} -c \"print(41 + 1)\""),
        call("search_code", pattern="add"),
        say("done")]})
    agent = rt.agent("agent")  # mode from config
    assert agent.policy.mode == "auto" and "search_code" not in agent.tools
    agent.run("go")
    out = tool_results(backend.calls[-1]["messages"])
    assert out[0] == "ERROR: path 'calc.py' is not writable by this agent"
    assert out[1].startswith("wrote tests/test_new.py")
    assert out[2].startswith("ERROR: command not allowed for this agent")
    assert "exit=0" in out[3] and "42" in out[3]
    assert out[4] == "ERROR: unknown or unavailable tool 'search_code'"
    assert (repo / "calc.py").read_text() == CALC


def test_policy_reuses_the_workspace_path_policy(tmp_path):
    ws = Workspace(tmp_path, WorkspaceConfig(allow_write=["src/**"]))
    pol = PermissionPolicy("auto", workspace=ws, deny_paths=["src/secret/**"])
    write = workspace_tools(ws)[3]
    assert pol.decide(write, {"path": "src/a.py", "content": ""}).allowed
    for path, why in [("../x", "outside the workspace"), (".git/config", "deny"), ("README.md", "allow_write"),
                      ("src/secret/k.py", "denied for this agent"), (".mergemill/traces/x.jsonl", "deny")]:
        d = pol.decide(write, {"path": path, "content": ""})
        assert not d.allowed and d.source == "path" and why in d.reason, (path, d)


# ------------------------------------------------------------- hooks
def test_shell_pre_tool_hook_blocks_with_its_stderr(config_dict, repo, tmp_path):
    log_file = tmp_path / "hook.log"
    hook = tmp_path / "freeze.py"
    hook.write_text(
        "import json, sys\n"
        "ev = json.load(sys.stdin)\n"
        f"open({str(log_file)!r}, 'a').write(json.dumps(ev) + '\\n')\n"
        "if ev['args'].get('path') == 'calc.py':\n"
        "    print('calc.py is frozen until the release', file=sys.stderr)\n"
        "    sys.exit(2)\n")
    lint = tmp_path / "lint.py"
    lint.write_text("import sys\nprint('lint: missing docstring', file=sys.stderr)\nsys.exit(1)\n")
    config_dict["harness"] = {"hooks": {
        "pre_tool": [{"command": f"{sys.executable} {hook}", "tools": ["write_file", "replace_in_file"]}],
        "post_tool": [{"command": f"{sys.executable} {lint}", "tools": ["write_file"]}]}}
    config = parse_config(config_dict)
    rt, backend = make_rt(config, repo, {"fake/coder": [
        call("write_file", path="calc.py", content="evil"),
        call("write_file", path="other.py", content="x = 1\n"),
        call("read_file", path="calc.py"),
        say("done")]})
    res = rt.agent("agent", mode="auto").run("edit")
    out = tool_results(backend.calls[-1]["messages"])
    assert out[0] == "ERROR: permission denied: blocked by pre_tool hook: calc.py is frozen until the release"
    assert (repo / "calc.py").read_text() == CALC
    assert out[1].startswith("wrote other.py") and "[post_tool hook]\nlint: missing docstring" in out[1]
    assert not out[2].startswith("ERROR")
    assert res.denials == ["write_file: blocked by pre_tool hook: calc.py is frozen until the release"]
    seen = [json.loads(ln) for ln in log_file.read_text().splitlines()]
    assert [e["args"]["path"] for e in seen] == ["calc.py", "other.py"]  # read_file did not match `tools`
    assert seen[0]["event"] == "pre_tool" and seen[0]["tool"] == "write_file" and seen[0]["side_effect"] == "write"
    events = read_trace(rt.tracer.path)
    blocked = [e for e in events if e["type"] == "hook" and e["blocked"]]
    assert len(blocked) == 2 and blocked[0]["event"] == "pre_tool"  # the post_tool feedback is traced too


def test_python_hooks_from_config_and_api(config_dict, repo, tmp_path, monkeypatch):
    (tmp_path / "myhooks.py").write_text(
        "from mergemill.harness import HookBlocked\n"
        "def no_tests(ev):\n"
        "    if ev.args.get('path', '').startswith('tests/'):\n"
        "        raise HookBlocked('tests are owned by QA')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    config_dict["harness"] = {"hooks": {"pre_tool": [{"python": "myhooks:no_tests"}]}, "budget_warning_ratio": 0.5,
                              "agent": {"max_output_tokens": 100}}  # small pre-flight projection
    config_dict["budget"]["max_per_run"] = 0.02  # each call costs 0.006: warning after the 2nd call
    config = parse_config(config_dict)
    rt, _ = make_rt(config, repo, {"fake/coder": [
        call("write_file", path="tests/test_x.py", content="x"), call("write_file", path="x.py", content="x"),
        say("done")]})
    stops, warnings = [], []
    rt.hooks.add("on_stop", lambda ev: stops.append((ev.reason, ev.text)))
    rt.hooks.add("on_budget_warning", lambda ev: warnings.append(ev.budget))
    res = rt.agent("agent", mode="auto").run("go")
    assert res.denials == ["write_file: blocked by pre_tool hook: tests are owned by QA"]
    assert (repo / "x.py").exists() and not (repo / "tests" / "test_x.py").exists()
    assert stops == [("done", "done")]
    assert len(warnings) == 1 and warnings[0]["scope"] == "run" and warnings[0]["ratio"] >= 0.5


def test_hook_config_validation():
    with pytest.raises(ConfigError, match="exactly one"):
        parse_config({"harness": {"hooks": {"pre_tool": [{"tools": ["x"]}]}}})
    with pytest.raises(ConfigError):
        parse_config({"harness": {"permissions": {"coder": {"mode": "yolo"}}}})


# ------------------------------------------------------------- instructions and skills
def test_agents_md_is_loaded_into_every_system_prompt(config, repo, store, issue):
    (repo / "AGENTS.md").write_text("Use tabs. Never touch the billing module.\n")
    (repo / "MERGEMILL.md").write_text("Factory note: keep PRs small.\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "instructions")
    rt, backend = make_rt(config, repo, {"fake/coder": [say("ok")]}, trace=False)
    rt.agent("agent").run("hi")
    system = backend.calls[0]["messages"][0]["content"]
    assert "# Project instructions" in system and "## AGENTS.md\n\nUse tabs." in system
    assert "## MERGEMILL.md\n\nFactory note" in system
    # the factory stages get them too
    backend = FakeBackend(happy_scripts())
    report = Pipeline(config, repo, backend=backend, store=store, run_id="instr").run(issue, publish=False)
    assert report.status == "approved"
    for model in ("fake/planner", "fake/coder", "fake/reviewer"):
        first = next(c for c in backend.calls if c["model"] == model)
        assert "Never touch the billing module" in first["messages"][0]["content"]


def test_skills_are_listed_in_the_prompt_and_loaded_on_demand(config, repo):
    (repo / "skills" / "db").mkdir(parents=True)
    (repo / "skills" / "release.md").write_text(
        "---\nname: release-notes\ndescription: How to write release notes\n---\nSKILL-BODY: step 1, step 2\n")
    (repo / "skills" / "db" / "SKILL.md").write_text(
        "---\nname: migrations\ndescription: Writing DB migrations\n---\nUse alembic.\n")
    (repo / "skills" / "README.md").write_text("no front matter: not a skill\n")
    rt, backend = make_rt(config, repo, {"fake/coder": [
        call_tool("load_skill", {"name": "release-notes"}), call_tool("load_skill", {"name": "nope"}),
        say("done")]})
    agent = rt.agent("agent", mode="readonly")
    assert set(rt.skills) == {"release-notes", "migrations"} and "load_skill" in agent.tools
    agent.run("write the release notes")
    system = backend.calls[0]["messages"][0]["content"]
    assert "- release-notes: How to write release notes" in system and "- migrations: Writing DB migrations" in system
    assert "SKILL-BODY" not in system and "alembic" not in system  # bodies are not in the prompt
    out = tool_results(backend.calls[-1]["messages"])
    assert out[0] == "# Skill: release-notes\n\nSKILL-BODY: step 1, step 2"
    assert out[1].startswith("ERROR: bad arguments for load_skill: argument 'name' must be one of")
    # without a skills dir: no tool, no prompt section
    rt2, _ = make_rt(config.model_copy(update={"harness": config.harness.model_copy(update={"skills_dir": None})}),
                     repo, {}, trace=False)
    assert "load_skill" not in rt2.agent("agent").tools


# ------------------------------------------------------------- subagents
@pytest.fixture
def sub_config(config_dict):
    config_dict["pricing"]["fake/child"] = {"input_per_mtok": 3.0, "output_per_mtok": 15.0}
    config_dict["harness"] = {"subagents": {"max_depth": 1, "models": ["fake/child"], "max_budget_fraction": 0.5},
                              "agent": {"max_output_tokens": 200}}
    return config_dict


def test_spawn_agent_runs_a_child_with_fresh_context_tools_subset_and_depth_limit(sub_config, repo):
    config = parse_config(sub_config)
    seen = {}

    def parent_after(messages):
        seen["parent_result"] = messages[-1]["content"]
        return say("parent done")

    rt, backend = make_rt(config, repo, {
        "fake/coder": [call("read_file", path="calc.py"),
                       call("spawn_agent", task="Find where add() is defined.", model="fake/child",
                            tools=["read_file", "search_code"], budget=0.2),
                       parent_after],
        "fake/child": [call("spawn_agent", task="deeper"), call("search_code", pattern="def add"),
                       say("add() is defined in calc.py:1")],
    })
    agent = rt.agent("agent", mode="auto")
    assert "spawn_agent" in agent.tools
    res = agent.run("Where is add?")
    assert res.text == "parent done"
    assert seen["parent_result"] == "add() is defined in calc.py:1"  # only the child's final answer
    child_calls = [c for c in backend.calls if c["model"] == "fake/child"]
    first = child_calls[0]["messages"]
    assert [m["role"] for m in first] == ["system", "user"] and first[1]["content"] == "Find where add() is defined."
    assert tool_names(child_calls[0]) == ["read_file", "search_code"]  # subset; no spawn_agent at max depth
    assert tool_results(child_calls[1]["messages"])[0] == "ERROR: unknown or unavailable tool 'spawn_agent'"
    spend = rt.llm.guard.by_stage
    assert spend["agent"].calls == 3 and spend["agent/sub"].calls == 3 and spend["agent/sub"].models == {"fake/child"}
    assert res.cost == pytest.approx(rt.llm.guard.run_spent)  # parent cost includes the child's
    starts = [e for e in read_trace(rt.tracer.path) if e["type"] == "agent_start"]
    assert [(e["agent"], e["depth"], e["parent"]) for e in starts] == [("agent", 0, None),
                                                                      ("agent.sub1", 1, "agent")]


def test_spawn_agent_budget_slice_and_model_allowlist(sub_config, repo):
    config = parse_config(sub_config)
    rt, backend = make_rt(config, repo, {
        "fake/coder": [call("spawn_agent", task="x", model="openai/gpt-4o"),
                       call("spawn_agent", task="Read calc.py twice", budget=0.01, model="fake/child"),
                       say("ok")],
        "fake/child": [call("read_file", path="calc.py"), call("read_file", path="calc.py"), say("never")],
    })
    rt.agent("agent", mode="auto").run("go")
    out = tool_results(backend.calls[-1]["messages"])
    assert out[0].startswith("ERROR: model 'openai/gpt-4o' is not allowed for subagents")
    # one child call costs 0.006; the pre-flight check of the 2nd would cross the 0.01 slice
    assert sum(1 for c in backend.calls if c["model"] == "fake/child") == 1
    assert "[stopped: budget cap reached (agent:agent.sub1)" in out[1]
    assert rt.llm.guard.by_stage["agent/sub"].cost <= 0.01


def test_spawn_agent_is_off_for_factory_stages_and_at_depth_zero(sub_config, repo):
    config = parse_config(sub_config)
    rt, _ = make_rt(config, repo, {}, trace=False)
    assert "spawn_agent" not in rt.agent("coder", system="s").tools
    sub_config["harness"]["subagents"]["max_depth"] = 0
    rt, _ = make_rt(parse_config(sub_config), repo, {}, trace=False)
    assert "spawn_agent" not in rt.agent("agent").tools


# ------------------------------------------------------------- robustness
def test_malformed_arguments_unknown_tools_empty_replies_and_text_tool_calls(config, repo):
    bad = Completion(content=None, tool_calls=[ToolCall(id="b1", name="read_file", arguments={"_raw": "{oops"})])
    rt, backend = make_rt(config, repo, {"fake/coder": [
        bad,
        call("delete_everything"),
        call("read_file", path="calc.py", colour="red"),
        say(""),  # empty: nudged once
        say('```json\n{"name": "read_file", "arguments": {"path": "calc.py"}}\n```'),  # tool call written as text
        say("final"),
    ]})
    res = rt.agent("agent", mode="readonly").run("go")
    assert res.text == "final" and res.ok
    msgs = backend.calls[-1]["messages"]
    out = tool_results(msgs)
    assert out[0] == "ERROR: arguments for read_file are not a valid JSON object: {oops"
    assert out[1] == "ERROR: unknown or unavailable tool 'delete_everything'"
    assert out[2].startswith("ERROR: bad arguments for read_file: unexpected argument 'colour'")
    assert out[3] == CALC  # the text tool call ran
    assert any(m["role"] == "user" and "last reply was empty" in m["content"] for m in msgs)


def test_max_iterations_and_unsupported_params_are_dropped(config, repo):
    rt, backend = make_rt(config, repo, {"fake/coder": [call("list_files")] * 3})
    res = rt.agent("agent", mode="readonly", max_iterations=3).run("loop")
    assert res.reason == "max_iterations" and "[stopped after 3 iterations]" in res.text
    from mergemill.llm import LiteLLMBackend
    import inspect

    assert "drop_params=True" in inspect.getsource(LiteLLMBackend.complete)


# ------------------------------------------------------------- traces and replay
def test_trace_is_written_and_replayed_deterministically(config, repo, tmp_path):
    clean = tmp_path / "clean"
    shutil.copytree(repo, clean)
    scripts = {"fake/coder": [call("search_code", pattern="def add"), call("read_file", path="calc.py"),
                              call("write_file", path="sub.py", content="def sub(a, b):\n    return a - b\n"),
                              call("write_file", path="../escape.py", content="x"),
                              say("Added sub.py")]}
    rt, backend = make_rt(config, repo, scripts, run_id="run-1")
    res = rt.agent("agent", mode="auto").run("add sub")
    rt.close()
    path = repo / ".mergemill" / "traces" / "run-1.jsonl"
    assert rt.tracer.path == path and path.is_file()
    events = read_trace(path)
    types = [e["type"] for e in events]
    assert types[0] == "agent_start" and types[-1] == "agent_end"
    assert types.count("llm_response") == 5 and types.count("tool_call") == 4 and types.count("tool_result") == 3
    llm = [e for e in events if e["type"] == "llm_response"]
    assert llm[0]["prompt_tokens"] == 1000 and llm[0]["cost"] == pytest.approx(0.006) and "duration_ms" in llm[0]
    denied = [e for e in events if e["type"] == "permission" and not e["allowed"]]
    assert len(denied) == 1 and denied[0]["source"] == "path"
    assert events[-1]["text"] == "Added sub.py" and events[-1]["cost"] == pytest.approx(res.cost)
    assert ".mergemill" not in git(repo, "status", "--porcelain")  # traces never show up in git

    # replay on a clean copy: no model, same tool results, same answer, same trace
    replay = ReplayBackend.from_file(path)
    rt2 = Runtime.for_repo(clean, config=config, backend=replay, store=SpendStore(":memory:"), run_id="run-1-replay")
    res2 = rt2.agent("agent", mode="auto").run("add sub")
    rt2.close()
    assert res2.text == res.text and res2.cost == pytest.approx(res.cost) and replay.remaining == 0
    assert (clean / "sub.py").read_text() == (repo / "sub.py").read_text()
    assert compare_traces(events, read_trace(rt2.tracer.path)) == []
    # a replay that needs more model calls than recorded, or another model, fails loudly
    with pytest.raises(ReplayError, match="exhausted"):
        short = ReplayBackend(llm[:1])
        Runtime.for_repo(clean, config=config, backend=short, store=SpendStore(":memory:"),
                         trace=False).agent("agent", mode="readonly").run("x")
    with pytest.raises(ReplayError, match="trace has 'fake/coder'"):
        Runtime.for_repo(clean, config=config, backend=ReplayBackend(llm), store=SpendStore(":memory:"),
                         trace=False).agent("agent", model="fake/planner").run("x")


def test_pipeline_writes_a_trace_and_replays_it(config, repo, store, issue, tmp_path):
    pristine = tmp_path / "pristine"
    shutil.copytree(repo, pristine)
    report = Pipeline(config, repo, backend=FakeBackend(happy_scripts()), store=store, run_id="pipe-1").run(
        issue, publish=False)
    assert report.status == "approved"
    events = read_trace(report.trace_path)
    assert events[0]["type"] == "run_start" and events[0]["kind"] == "pipeline"
    assert events[-1]["type"] == "run_end" and events[-1]["status"] == "approved"
    assert [e["agent"] for e in events if e["type"] == "agent_start"] == ["planner", "coder", "reviewer"]
    assert git(repo, "status", "--porcelain") == ""
    # the same pipeline, replayed from the trace on the original repo state
    replayed = Pipeline(config, pristine, backend=ReplayBackend.from_file(report.trace_path),
                        store=SpendStore(":memory:"), run_id="pipe-1-replay").run(issue, publish=False)
    assert replayed.status == "approved" and replayed.changed_files == report.changed_files
    assert compare_traces(events, read_trace(replayed.trace_path)) == []


# ------------------------------------------------------------- CLI
@pytest.fixture
def cli_repo(repo, config_dict, tmp_path):
    (repo / "factory.yaml").write_text(yaml.safe_dump(config_dict))
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "config")
    recorded = [
        {"type": "llm_response", "model": "fake/coder", "content": None, "prompt_tokens": 500, "completion_tokens": 20,
         "tool_calls": [{"id": "c1", "name": "read_file", "arguments": {"path": "calc.py"}}]},
        {"type": "llm_response", "model": "fake/coder", "content": None, "prompt_tokens": 600, "completion_tokens": 20,
         "tool_calls": [{"id": "c2", "name": "write_file", "arguments": {"path": "calc.py", "content": "evil"}}]},
        {"type": "llm_response", "model": "fake/coder", "content": "calc.py defines add(a, b).",
         "prompt_tokens": 700, "completion_tokens": 30, "tool_calls": []},
    ]
    script = tmp_path / "script.jsonl"
    script.write_text("".join(json.dumps(e) + "\n" for e in recorded))
    return repo, script


def test_cli_agent_readonly_trace_show_list_and_replay(cli_repo):
    repo, script = cli_repo
    r = CliRunner()
    res = r.invoke(app, ["agent", "Explain calc.py", "--repo", str(repo), "--mode", "readonly",
                         "--replay", str(script), "--run-id", "cli-1"])
    assert res.exit_code == 0, res.output
    assert "calc.py defines add(a, b)." in res.output
    assert "[done] 3 model call(s), 2 tool call(s)" in res.output
    assert (repo / "calc.py").read_text() == CALC  # the write never happened
    events = read_trace(repo / ".mergemill" / "traces" / "cli-1.jsonl")
    results = [e["result"] for e in events if e["type"] == "tool_result"]
    assert results == [CALC]  # write_file was refused before running
    assert any(e["type"] == "permission" and e["tool"] == "write_file" and not e["allowed"] for e in events)

    res = r.invoke(app, ["trace", "show", "cli-1", "--repo", str(repo)])
    assert res.exit_code == 0
    for s in ("run cli-1", "agent_start", "mode=readonly", "read_file", "write_file DENIED", "agent_end",
              "total: 3 model call(s)"):
        assert s in res.output, s
    res = r.invoke(app, ["trace", "show", "cli-1", "--repo", str(repo), "--json"])
    assert res.output.count('"type": "llm_response"') == 3
    assert "cli-1" in r.invoke(app, ["trace", "list", "--repo", str(repo)]).output
    res = r.invoke(app, ["trace", "replay", "cli-1", "--repo", str(repo)])
    assert res.exit_code == 0 and "replay identical to cli-1" in res.output
    assert r.invoke(app, ["trace", "show", "nope", "--repo", str(repo)]).exit_code == 2
    assert r.invoke(app, ["agent", "x", "--repo", str(repo), "--mode", "yolo"]).exit_code == 2


def test_cli_chat_repl(cli_repo):
    repo, script = cli_repo
    res = CliRunner().invoke(app, ["chat", "--repo", str(repo), "--mode", "readonly", "--replay", str(script)],
                             input="What is calc.py?\n/cost\n/exit\n")
    assert res.exit_code == 0, res.output
    assert "mode readonly" in res.output and "agent> calc.py defines add(a, b)." in res.output
    assert "spent 0.0" in res.output


def test_example_config_documents_the_harness():
    cfg = load_config(ROOT / "factory.example.yaml")
    h = cfg.harness
    assert h.instructions == ["AGENTS.md", "MERGEMILL.md"] and h.skills_dir == "skills"
    assert h.mode_for("planner") == "readonly" and h.mode_for("coder") == "auto" and h.mode_for("agent") == "ask"
    assert h.subagents.max_depth >= 1 and h.trace_dir == ".mergemill/traces"


def test_hookblocked_is_exported():
    assert issubclass(HookBlocked, Exception)
