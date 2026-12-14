from __future__ import annotations

from pathlib import Path

import pytest

from conftest import FakeBackend, say
from mergemill.budget import BudgetExceeded, BudgetGuard, SpendStore
from mergemill.config import ConfigError, load_config, parse_config
from mergemill.estimate import estimate_run
from mergemill.llm import Completion, LLMClient, UnknownPriceError
from mergemill.types import Issue

ROOT = Path(__file__).resolve().parents[1]


def test_example_config_is_valid():
    cfg = load_config(ROOT / "factory.example.yaml")
    assert cfg.model_for("planner") == "openai/gpt-4o-mini"
    assert cfg.model_for("coder") == cfg.models.default
    assert cfg.budget.currency == "EUR"


def test_config_rejects_unknown_keys_and_bad_values():
    with pytest.raises(ConfigError):
        parse_config({"budjet": {}})
    with pytest.raises(ConfigError):
        parse_config({"budget": {"max_per_run": -1}})
    with pytest.raises(ConfigError):
        parse_config({"reviewers": [{"type": "command"}]})  # command missing


def test_guard_caps(config, store):
    g = BudgetGuard(config.budget, store, "r#1", "run1")
    g.check(0.5)
    g.record(stage="coder", model="m", prompt_tokens=10, completion_tokens=5, cost=0.9)
    with pytest.raises(BudgetExceeded) as e:
        g.check(0.2)
    assert e.value.scope == "run"
    store.add(issue_key="r#1", run_id="run0", stage="coder", model="m", prompt_tokens=1,
              completion_tokens=1, cost=0.6)  # an earlier run on the same issue
    g2 = BudgetGuard(config.budget, store, "r#1", "run2")  # new run: 1.5 of 2.0 used on the issue
    g2.check(0.4)
    with pytest.raises(BudgetExceeded) as e:
        g2.check(0.6)
    assert e.value.scope == "issue"
    assert store.day_total() == pytest.approx(1.5)


def test_spend_persists_across_store_instances(config):
    s1 = SpendStore(config.budget.db_path)
    s1.add(issue_key="a#1", run_id="r", stage="planner", model="m", prompt_tokens=1, completion_tokens=1, cost=0.25)
    s1.close()
    s2 = SpendStore(config.budget.db_path)
    assert s2.day_total() == pytest.approx(0.25)
    assert s2.day_breakdown()[0][0] == "a#1"
    assert s2.day_total("2000-01-01") == 0


def test_llm_manual_pricing_and_currency(config_dict, tmp_path):
    config_dict["budget"]["usd_to_currency"] = 0.5
    cfg = parse_config(config_dict)
    store = SpendStore(cfg.budget.db_path)
    guard = BudgetGuard(cfg.budget, store, "a#1", "r")
    llm = LLMClient(cfg, guard, FakeBackend({"fake/planner": [say("hi")]}, 1_000_000, 100_000))
    llm.chat(stage="planner", messages=[{"role": "user", "content": "x"}])
    # (1M * $3 + 0.1M * $15) / 1M = $4.5 -> 2.25 in configured currency
    assert guard.run_spent == pytest.approx(2.25)
    assert guard.by_stage["planner"].prompt_tokens == 1_000_000


def test_backend_cost_used_when_no_manual_price(config_dict):
    config_dict["pricing"] = {}
    config_dict["stages"]["planner"]["model"] = "openai/gpt-4o"  # known to LiteLLM
    cfg = parse_config(config_dict)
    guard = BudgetGuard(cfg.budget, SpendStore(cfg.budget.db_path), "a#1", "r")
    backend = FakeBackend({"openai/gpt-4o": [Completion(content="ok", cost_usd=0.0123)]})
    LLMClient(cfg, guard, backend).chat(stage="planner", messages=[{"role": "user", "content": "x"}])
    assert guard.run_spent == pytest.approx(0.0123)


def test_unknown_price_fails_or_warns(config_dict):
    config_dict["pricing"] = {}
    config_dict["stages"]["planner"]["model"] = "madeup-provider/nonexistent-model-xyz"
    cfg = parse_config(config_dict)
    guard = BudgetGuard(cfg.budget, SpendStore(cfg.budget.db_path), "a#1", "r")
    backend = FakeBackend({"madeup-provider/nonexistent-model-xyz": [say("a")]})
    with pytest.raises(UnknownPriceError):
        LLMClient(cfg, guard, backend).chat(stage="planner", messages=[{"role": "user", "content": "x"}])
    assert backend.calls == []

    config_dict["budget"]["on_unknown_price"] = "warn"
    cfg = parse_config(config_dict)
    guard = BudgetGuard(cfg.budget, SpendStore(cfg.budget.db_path), "a#1", "r")
    LLMClient(cfg, guard, backend).chat(stage="planner", messages=[{"role": "user", "content": "x"}])
    assert guard.by_stage["planner"].unpriced_calls == 1 and guard.run_spent == 0


def test_estimate(config):
    est = estimate_run(config, Issue(1, "t", "b" * 4000), "a.py\nb.py")
    assert 0 < est.expected < est.worst
    assert [s.stage for s in est.stages] == ["planner", "coder", "reviewer", "polish"]
    # coder worst case includes every tester retry
    coder = est.stages[1]
    assert coder.calls_worst == config.stages.coder.max_iterations * (config.stages.tester.max_retries + 1)
    assert "total" in est.to_text()


def test_litellm_backend_offline_with_mock_response(config_dict):
    """Exercises the real LiteLLM code path without network via LiteLLM's mock_response."""
    config_dict["pricing"] = {}
    config_dict["stages"]["planner"].update(model="openai/gpt-4o", params={"mock_response": "a plan"})
    cfg = parse_config(config_dict)
    guard = BudgetGuard(cfg.budget, SpendStore(cfg.budget.db_path), "a#1", "r")
    res = LLMClient(cfg, guard).chat(stage="planner", messages=[{"role": "user", "content": "plan this"}])
    assert res.content == "a plan"
    assert guard.by_stage["planner"].calls == 1
    assert guard.by_stage["planner"].unpriced_calls == 0


def test_estimate_prices_optional_polish(config):
    """Regression for estimate omissions observed in real runs (issue #3)."""
    config.review.max_polish_rounds = 2
    config.review.polish = "none"
    plain = estimate_run(config)
    config.review.polish = "note"
    polished = estimate_run(config)
    row = next(s for s in polished.rows if s.stage == "polish")
    metered = [s for s in plain.stages if s.stage in {"coder", "reviewer"}]
    assert row.calls_worst == 2 * sum(s.calls_worst for s in metered)
    assert row.cost_worst == pytest.approx(2 * sum(s.cost_worst for s in metered))
    assert polished.worst == pytest.approx(plain.worst + row.cost_worst)
    assert polished.expected == plain.expected
    config.review.mode = "block"
    assert not any(s.stage == "polish" for s in estimate_run(config).rows)


def test_estimate_budgets_each_capped_reviewer_pass(config):
    from mergemill.config import ReviewerSpec

    config.review.max_fix_rounds = 2
    config.review.max_polish_rounds = 2
    config.review.polish = "warning"
    config.budget.usd_to_currency = 2.0
    config.budget.max_per_run = 1.0
    plain = estimate_run(config)
    config.reviewers.extend([
        ReviewerSpec(type="falsify", max_usd=0.125),
        ReviewerSpec(type="falsify"),
    ])
    capped = estimate_run(config)
    row = next(s for s in capped.rows if s.stage == "reviewer:falsify")
    assert row.cost_worst == pytest.approx(5 * (0.125 * 2 + 1.0))
    assert capped.worst == pytest.approx(plain.worst + row.cost_worst)
    assert "calls vary" in capped.to_text()
    config.review.mode = "block"
    row = next(s for s in estimate_run(config).rows if s.stage == "reviewer:falsify")
    assert row.cost_worst == pytest.approx(0.125 * 2 + 1.0)
