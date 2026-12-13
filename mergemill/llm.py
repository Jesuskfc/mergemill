"""Model-agnostic LLM client with per-call token and cost accounting.

LiteLLM is the default backend, so any provider it supports works
(Anthropic, OpenAI, Gemini, Ollama, vLLM, ...). Each call is checked against
the BudgetGuard before it is sent and recorded after it returns.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from .budget import BudgetGuard
from .config import FactoryConfig

log = logging.getLogger(__name__)


class UnknownPriceError(Exception):
    """No price for a model in LiteLLM nor in ``pricing:``, and on_unknown_price=fail."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Completion:
    """What a backend returns. ``cost_usd`` is None when the backend cannot price the call."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None
    # Filled in by LLMClient after billing (not by backends):
    cost: float | None = None  # billed cost in the configured currency
    billed_usd: float | None = None  # billed cost in USD, before currency conversion


class Backend(Protocol):
    def complete(self, *, model: str, messages: list[dict], tools: list[dict] | None,
                 max_tokens: int, temperature: float | None, params: dict) -> Completion: ...


class LiteLLMBackend:
    """Calls ``litellm.completion`` and prices the result with ``litellm.completion_cost``."""

    def complete(self, *, model, messages, tools, max_tokens, temperature, params) -> Completion:
        import litellm  # imported lazily: slow import, and not needed for tests/estimates

        # Providers disagree on sampling params (e.g. newer Anthropic models only accept
        # temperature=1). Drop what a model doesn't support instead of failing the run;
        # a stage can opt out with params: {drop_params: false}.
        kwargs: dict[str, Any] = dict(model=model, messages=messages, max_tokens=max_tokens,
                                      drop_params=True)
        kwargs.update(params)
        if tools:
            kwargs["tools"] = tools
        if temperature is not None:
            kwargs["temperature"] = temperature
        resp = litellm.completion(**kwargs)
        msg = resp.choices[0].message
        calls = []
        for tc in getattr(msg, "tool_calls", None) or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc.function.arguments}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        usage = getattr(resp, "usage", None)
        try:
            cost = float(litellm.completion_cost(completion_response=resp))
        except Exception:  # model missing from LiteLLM's price table
            cost = None
        return Completion(
            content=msg.content,
            tool_calls=calls,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            cost_usd=cost,
        )


def litellm_price(model: str) -> tuple[float, float] | None:
    """USD per token (input, output) from LiteLLM's table, or None if unknown."""
    try:
        import litellm

        inp, out = litellm.cost_per_token(model=model, prompt_tokens=1_000_000, completion_tokens=1_000_000)
        return inp / 1_000_000, out / 1_000_000
    except Exception:
        return None


def price_per_token(config: FactoryConfig, model: str) -> tuple[float, float] | None:
    """USD per token (input, output). Manual ``pricing:`` wins over LiteLLM."""
    manual = config.pricing.get(model)
    if manual:
        return manual.input_per_mtok / 1_000_000, manual.output_per_mtok / 1_000_000
    return litellm_price(model)


def estimate_tokens(text: str) -> int:
    """Cheap, offline token estimate (~4 chars/token). Good enough for budgeting."""
    return max(1, len(text) // 4)


def messages_tokens(messages: list[dict], tools: list[dict] | None = None) -> int:
    return estimate_tokens(json.dumps(messages, default=str)) + (estimate_tokens(json.dumps(tools)) if tools else 0)


_UNSET: Any = object()
STAGES_WITH_MODELS = ("planner", "coder", "reviewer")


class LLMClient:
    """Budget-aware wrapper around a Backend.

    ``stage`` is the accounting label (ledger and per-stage spend). For the factory
    stages the model and limits come from ``stages.<stage>``; any of them can be
    overridden per call, which is how harness agents with their own model work.
    """

    def __init__(self, config: FactoryConfig, guard: BudgetGuard, backend: Backend | None = None):
        self.config = config
        self.guard = guard
        self.backend = backend or LiteLLMBackend()

    def _to_currency(self, usd: float) -> float:
        return usd * self.config.budget.usd_to_currency

    def _price(self, model: str) -> tuple[float, float] | None:
        price = price_per_token(self.config, model)
        if price is None and self.config.budget.on_unknown_price == "fail":
            raise UnknownPriceError(
                f"no price known for model '{model}'. Add it under 'pricing:' in factory.yaml "
                f"(use 0 for local models) or set budget.on_unknown_price: warn"
            )
        return price

    def chat(self, *, stage: str, messages: list[dict], tools: list[dict] | None = None,
             model: str | None = None, max_output_tokens: int | None = None,
             temperature: float | None = _UNSET, params: dict | None = None) -> Completion:
        cfg = self.config.stage(stage) if stage in STAGES_WITH_MODELS else None
        model = model or (self.config.model_for(stage) if cfg else self.config.models.default)
        max_tokens = max_output_tokens or (cfg.max_output_tokens if cfg else 4000)
        if temperature is _UNSET:
            temperature = cfg.temperature if cfg else None
        call_params = dict(params if params is not None else (cfg.params if cfg else {}))
        price = self._price(model)

        # Pre-flight: worst case for this call = estimated prompt + full output allowance.
        projected = 0.0
        if price:
            projected = self._to_currency(messages_tokens(messages, tools) * price[0] + max_tokens * price[1])
        self.guard.check(projected)

        result = self.backend.complete(model=model, messages=messages, tools=tools,
                                       max_tokens=max_tokens, temperature=temperature, params=call_params)

        priced = True
        manual = self.config.pricing.get(model)
        if manual or result.cost_usd is None:
            if price is None:
                log.warning("model %s has no price; counting this call as 0", model)
                cost_usd, priced = 0.0, False
            else:
                cost_usd = result.prompt_tokens * price[0] + result.completion_tokens * price[1]
        else:
            cost_usd = result.cost_usd
        cost = self._to_currency(cost_usd)
        result.cost, result.billed_usd = cost, cost_usd
        self.guard.record(stage=stage, model=model, prompt_tokens=result.prompt_tokens,
                          completion_tokens=result.completion_tokens, cost=cost, priced=priced)
        log.info("[%s] %s in=%d out=%d cost=%.5f %s", stage, model, result.prompt_tokens,
                 result.completion_tokens, cost, self.guard.currency)
        return result
