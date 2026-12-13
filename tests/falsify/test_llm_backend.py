"""The model layer, exercised end to end with a fake LiteLLM backend.

No network, no keys: `review(..., completion=fake)` swaps out
`litellm.acompletion`, so these tests run the real graph, the real JSON
extraction and validation, the real pricing and the real budget cap.
"""

from __future__ import annotations

import json

import litellm
import pytest

from mergemill.falsify import pricing
from mergemill.falsify.config import Config, Price
from mergemill.falsify.graph import review
from mergemill.falsify.lenses import FALSIFIER_SYSTEM, FINDER_SYSTEM, SYNTH_SYSTEM
from mergemill.falsify.llm import Client, NoValidOutput, extract_json
from mergemill.falsify.models import FileUnit, Verdict
from mergemill.falsify.nodes import _FindingList
from mergemill.falsify.pricing import UnknownPriceError
from mergemill.falsify.report import should_fail, to_markdown, to_sarif

SOURCE = "import subprocess\ndef run(cmd):\n    subprocess.run(cmd, shell=True)\n"
DIFF = (
    "--- /dev/null\n+++ b/app/run.py\n@@ -0,0 +1,3 @@\n"
    "+import subprocess\n+def run(cmd):\n+    subprocess.run(cmd, shell=True)\n"
)

MIXED_MODELS = {
    "router": "anthropic/claude-haiku-5-5",
    "finder": "ollama/qwen2.5-coder:32b",
    "falsifier": "openai/gpt-5",
    "synth": "gemini/gemini-2.5-pro",
}


def _resp(content: str, prompt_tokens: int = 1000, completion_tokens: int = 200):
    return litellm.ModelResponse(
        model="fake",
        choices=[{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": content},
        }],
        usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    )


def _finding(title: str, line: int, severity: str = "high") -> dict:
    return {
        "file": "app/run.py", "line": line, "end_line": None, "lens": "security",
        "severity": severity, "title": title, "body": "b",
        "failure_path": "attacker controls cmd -> shell executes it",
        "suggested_fix": "pass a list, drop shell=True",
    }


class FakeLLM:
    """Plays every node. Routes on the system prompt, records every call."""

    def __init__(self, *, finder_reply=None, falsifier_reply=None):
        self.calls: list[dict] = []
        self.finder_reply = finder_reply
        self.falsifier_reply = falsifier_reply

    def by_system(self, system: str) -> list[dict]:
        return [c for c in self.calls if c["messages"][0]["content"] == system]

    async def __call__(self, *, model, messages, max_tokens, **kw):
        self.calls.append({"model": model, "messages": messages, "kwargs": kw})
        system, user = messages[0]["content"], messages[1]["content"]

        if system == FINDER_SYSTEM:
            if self.finder_reply is not None:
                return _resp(self.finder_reply(user))
            if "LENS: security" not in user:
                return _resp('{"findings": []}')
            body = {"findings": [
                _finding("Command injection via shell=True", 3, "critical"),
                _finding("Imports subprocess", 1, "medium"),
            ]}
            # Wrapped in prose + fences on purpose: extraction must cope.
            return _resp("Here you go:\n```json\n" + json.dumps(body) + "\n```")

        if system == FALSIFIER_SYSTEM:
            if self.falsifier_reply is not None:
                return _resp(self.falsifier_reply(user))
            if "Command injection" in user:
                verdict = {"verdict": "confirmed", "reasoning": "cmd is unvalidated",
                           "evidence": ["app/run.py:3 subprocess.run(cmd, shell=True)"]}
            else:
                verdict = {"verdict": "refuted", "reasoning": "an import is not a defect",
                           "evidence": ["app/run.py:1 import subprocess"]}
            return _resp("<think>let me check the file</think>" + json.dumps(verdict))

        if system == SYNTH_SYSTEM:
            return _resp(json.dumps({
                "summary": "Shell injection in `run`.",
                "root_causes": ["untrusted input reaches a shell"],
                "merge_recommendation": "block",
            }))
        raise AssertionError(f"unexpected system prompt: {system[:40]}")


def _setup(tmp_path, **models) -> tuple[Config, list[FileUnit], str]:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "run.py").write_text(SOURCE)
    cfg = Config()
    cfg.gates.enabled = False
    for role, model in {**MIXED_MODELS, **models}.items():
        setattr(cfg.models, role, model)
    cfg.models.params = {"finder": {"api_base": "http://localhost:11434"}}
    unit = FileUnit(path="app/run.py", status="added", diff=DIFF, language="python",
                    added_lines=3)
    return cfg, [unit], str(tmp_path)


# --- the whole graph, one provider per node ---------------------------------------

async def test_full_graph_with_a_different_provider_per_node(tmp_path):
    cfg, units, cwd = _setup(tmp_path)
    fake = FakeLLM()

    result = await review(units, cfg, cwd=cwd, completion=fake)

    assert [rf.finding.title for rf in result.confirmed] == ["Command injection via shell=True"]
    assert [rf.finding.title for rf in result.refuted] == ["Imports subprocess"]
    assert result.confirmed[0].rebuttal.verdict is Verdict.CONFIRMED
    assert "Shell injection" in result.summary
    assert not result.failed_units

    # Each node went to the model (and params) configured for it.
    finder_calls = fake.by_system(FINDER_SYSTEM)
    assert finder_calls and {c["model"] for c in finder_calls} == {"ollama/qwen2.5-coder:32b"}
    assert all(c["kwargs"]["api_base"] == "http://localhost:11434" for c in finder_calls)
    assert {c["model"] for c in fake.by_system(FALSIFIER_SYSTEM)} == {"openai/gpt-5"}
    assert all("api_base" not in c["kwargs"] for c in fake.by_system(FALSIFIER_SYSTEM))
    assert {c["model"] for c in fake.by_system(SYNTH_SYSTEM)} == {"gemini/gemini-2.5-pro"}

    # Costs come from LiteLLM's table: the local model is free, the others aren't.
    by_model = {}
    for u in result.usage:
        by_model[u.model] = by_model.get(u.model, 0.0) + u.usd
    assert by_model["ollama/qwen2.5-coder:32b"] == 0.0
    assert by_model["openai/gpt-5"] > 0
    assert by_model["gemini/gemini-2.5-pro"] > 0

    sarif = json.loads(to_sarif(result, cfg))
    assert sarif["version"] == "2.1.0"
    run = sarif["runs"][0]
    assert run["tool"]["driver"]["name"] == "falsify"
    assert len(run["results"]) == 1
    res = run["results"][0]
    assert res["ruleId"] in {r["id"] for r in run["tool"]["driver"]["rules"]}
    assert res["level"] == "error"
    region = res["locations"][0]["physicalLocation"]["region"]
    assert region["startLine"] == 3
    assert res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "app/run.py"

    md = to_markdown(result, cfg)
    assert "1 confirmed finding" in md and "refuted before reaching you" in md


# --- structured output: one corrective retry, then the edge doesn't fire ----------

async def test_invalid_json_gets_exactly_one_retry_with_the_error(tmp_path):
    cfg, _, _ = _setup(tmp_path)
    replies = iter(["sorry, I can't do JSON today", '{"findings": []}'])
    seen: list[list[dict]] = []

    async def fake(*, model, messages, max_tokens, **kw):
        seen.append(messages)
        return _resp(next(replies))

    client = Client(cfg, completion=fake)
    out = await client.json_call(node="finder:security", model=cfg.models.finder,
                                 system="s", user="u", schema=_FindingList)
    assert out.findings == []
    assert len(seen) == 2
    retry = seen[1]
    assert retry[2] == {"role": "assistant", "content": "sorry, I can't do JSON today"}
    assert "did not validate" in retry[3]["content"]
    assert len(client.ledger.entries) == 2  # both attempts are paid for


async def test_still_invalid_after_retry_raises(tmp_path):
    cfg, _, _ = _setup(tmp_path)
    calls = 0

    async def fake(**kw):
        nonlocal calls
        calls += 1
        return _resp('{"findings": [{"line": "not a number"}]}')

    client = Client(cfg, completion=fake)
    with pytest.raises(NoValidOutput):
        await client.json_call(node="finder:x", model=cfg.models.finder,
                               system="s", user="u", schema=_FindingList)
    assert calls == 2


async def test_finder_that_never_validates_fires_no_edge(tmp_path):
    cfg, units, cwd = _setup(tmp_path)
    fake = FakeLLM(finder_reply=lambda user: "not json at all")

    result = await review(units, cfg, cwd=cwd, completion=fake)

    assert result.confirmed == result.refuted == result.uncertain == []
    assert fake.by_system(FALSIFIER_SYSTEM) == []  # nothing reached the falsifier
    n_lenses = len(result.plan.lenses)
    assert len(fake.by_system(FINDER_SYSTEM)) == 2 * n_lenses  # one retry per lens


async def test_falsifier_that_never_validates_never_confirms(tmp_path):
    cfg, units, cwd = _setup(tmp_path)
    fake = FakeLLM(falsifier_reply=lambda user: '{"verdict": "maybe?"}')

    result = await review(units, cfg, cwd=cwd, completion=fake)

    assert result.confirmed == []
    assert len(result.uncertain) == 2
    assert all("falsifier node failed" in rf.rebuttal.reasoning for rf in result.uncertain)


def test_extract_json_handles_common_model_quirks():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here it is: {"a": {"b": [1, 2]}} Hope that helps.') == {
        "a": {"b": [1, 2]}
    }
    assert extract_json('<think>{"draft": true}</think>\n{"a": 2}') == {"a": 2}
    with pytest.raises(ValueError):
        extract_json("no braces here")
    with pytest.raises(ValueError):
        extract_json("")


# --- spend cap ------------------------------------------------------------------

async def test_budget_cap_stops_the_run_mid_flight(tmp_path):
    cfg, units, cwd = _setup(tmp_path)
    cfg.budget.concurrency = 1
    cfg.budget.max_usd = 0.50
    # One finder call (1000 in + 200 out tokens) costs $1.20 > cap.
    cfg.pricing["ollama/qwen2.5-coder:32b"] = Price(input_per_mtok=1000, output_per_mtok=1000)
    fake = FakeLLM()

    result = await review(units, cfg, cwd=cwd, completion=fake)

    assert len(fake.calls) == 1, "no call may go out once the cap is hit"
    assert sum(u.usd for u in result.usage) == pytest.approx(1.20)
    assert result.confirmed == []
    # A capped run must not read as a clean review (it used to say
    # "No confirmed findings" and exit 0: fail-open).
    assert not result.complete
    assert any("budget cap hit" in i for i in result.incidents)
    assert result.summary.startswith("Review incomplete")
    assert should_fail(result, cfg)
    sarif = json.loads(to_sarif(result, cfg))
    assert any(r["ruleId"] == "falsify/incomplete-review" and r["level"] == "error"
               for r in sarif["runs"][0]["results"])


async def test_provider_failure_fails_closed(tmp_path):
    """Bad key / provider down: every lens errors. That is not a clean review."""
    cfg, units, cwd = _setup(tmp_path)

    async def broken(**kwargs):
        raise RuntimeError("401 invalid x-api-key")

    result = await review(units, cfg, cwd=cwd, completion=broken)

    assert result.confirmed == [] and not result.complete
    assert all("did not run" in i for i in result.incidents)
    assert should_fail(result, cfg)
    assert "Incomplete review" in to_markdown(result, cfg)

    cfg.fail_on_incomplete = False  # explicit opt-out keeps the old behaviour
    assert not should_fail(result, cfg)
    assert json.loads(to_sarif(result, cfg))["runs"][0]["results"] == []


async def test_budget_cap_blocks_synthesis_after_findings(tmp_path):
    cfg, units, cwd = _setup(tmp_path)
    cfg.budget.concurrency = 1
    cfg.budget.max_usd = 0.50
    # Finder is free, falsifier calls cost $0.30 each: two of them cross the cap,
    # so synthesis (which would be the next call) must not run.
    cfg.pricing["openai/gpt-5"] = Price(input_per_mtok=200, output_per_mtok=500)
    fake = FakeLLM()

    result = await review(units, cfg, cwd=cwd, completion=fake)

    assert len(fake.by_system(FALSIFIER_SYSTEM)) == 2
    assert fake.by_system(SYNTH_SYSTEM) == []
    assert "budget cap hit" in result.summary


# --- pricing ----------------------------------------------------------------------

def test_manual_price_beats_litellm_table():
    cfg = Config()
    auto = pricing.resolve("openai/gpt-5", cfg)
    assert auto.source == "litellm"

    cfg.pricing["openai/gpt-5"] = Price(input_per_mtok=1.0, output_per_mtok=2.0)
    manual = pricing.resolve("openai/gpt-5", cfg)
    assert manual.source == "manual"
    assert (manual.input_per_mtok, manual.output_per_mtok) == (1.0, 2.0)

    cost = pricing.call_cost("openai/gpt-5", cfg, input_tokens=1_000_000,
                             cached_input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == pytest.approx(1.0 + 0.1 + 2.0)  # cache reads default to 10%


async def test_manual_price_is_what_the_ledger_charges(tmp_path):
    cfg, units, cwd = _setup(tmp_path)
    cfg.pricing["gemini/gemini-2.5-pro"] = Price(input_per_mtok=10, output_per_mtok=100)
    result = await review(units, cfg, cwd=cwd, completion=FakeLLM())
    synth = [u for u in result.usage if u.node == "synth"]
    assert len(synth) == 1
    assert synth[0].usd == pytest.approx(1000 / 1e6 * 10 + 200 / 1e6 * 100)


async def test_unknown_price_errors_before_any_call(tmp_path):
    cfg, units, cwd = _setup(tmp_path, falsifier="openai/definitely-not-a-real-model-xyz")
    fake = FakeLLM()
    with pytest.raises(UnknownPriceError) as exc:
        await review(units, cfg, cwd=cwd, completion=fake)
    assert "openai/definitely-not-a-real-model-xyz" in str(exc.value)
    assert '[pricing."openai/definitely-not-a-real-model-xyz"]' in str(exc.value)
    assert fake.calls == []


async def test_unknown_price_can_be_downgraded_to_a_warning(tmp_path):
    cfg, units, cwd = _setup(tmp_path, falsifier="openai/definitely-not-a-real-model-xyz")
    cfg.budget.on_unknown_price = "warn"
    events: list[str] = []
    result = await review(units, cfg, cwd=cwd, completion=FakeLLM(), on_event=events.append)
    assert any("no known price" in e for e in events)
    assert len(result.confirmed) == 1
    assert all(u.usd == 0.0 for u in result.usage if u.node == "falsifier")


async def test_manual_price_makes_an_unknown_model_usable(tmp_path):
    cfg, units, cwd = _setup(tmp_path, falsifier="hosted_vllm/my-private-model")
    cfg.pricing["hosted_vllm/my-private-model"] = Price(input_per_mtok=0, output_per_mtok=0)
    result = await review(units, cfg, cwd=cwd, completion=FakeLLM())
    assert len(result.confirmed) == 1


def test_shipped_config_parses_and_uses_current_anthropic_defaults():
    from pathlib import Path

    cfg = Config.load(Path(__file__).resolve().parent.parent.parent / "falsify.example.toml")
    assert cfg.models.router == "anthropic/claude-haiku-5-5"
    assert cfg.models.finder == "anthropic/claude-sonnet-5-5"
    assert cfg.models.falsifier == cfg.models.synth == "anthropic/claude-opus-5-5"
    assert cfg.lenses == ["security", "correctness", "api-contract"]
    assert cfg.fail_on == "high"
    assert pricing.unknown_models(cfg) == []


def test_params_for_unknown_node_is_rejected():
    with pytest.raises(ValueError):
        Config.model_validate({"models": {"params": {"fnider": {"api_base": "x"}}}})
