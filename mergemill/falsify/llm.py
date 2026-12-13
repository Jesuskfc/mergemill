"""Thin async wrapper over LiteLLM: any provider, one interface.

Two jobs: get validated JSON out of a node, and keep a running tab so the
budget cap can actually stop a run.

Structured output is deliberately provider-agnostic. No tool-calling, no
vendor JSON mode: the prompt asks for a JSON object, we extract it robustly
from whatever comes back (fences, prose, <think> blocks), and validate it with
the node's pydantic contract. One retry with the validation error; after that
the node produces nothing and its edge doesn't fire.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from . import pricing
from .config import Config
from .models import Usage
from .pricing import litellm

T = TypeVar("T", bound=BaseModel)

Completion = Callable[..., Awaitable[Any]]
"""Anything with `litellm.acompletion`'s calling convention. Injectable for tests."""

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)

_TRANSIENT = tuple(
    getattr(litellm, name)
    for name in (
        "RateLimitError",
        "ServiceUnavailableError",
        "InternalServerError",
        "APIConnectionError",
        "Timeout",
    )
    if isinstance(getattr(litellm, name, None), type)
)


class BudgetExceeded(RuntimeError):
    pass


class NoValidOutput(ValueError):
    """A node could not produce an object matching its contract."""


def extract_json(text: str | None) -> Any:
    """Pull the first JSON object out of a model reply.

    Handles: bare JSON, ```json fences, prose before/after, and reasoning
    models that wrap their scratchpad in <think>...</think>.
    """
    if not text or not text.strip():
        raise ValueError("empty reply")
    cleaned = _THINK.sub("", text).strip()

    candidates = [cleaned] + [m.group(1).strip() for m in _FENCE.finditer(cleaned)]
    for c in candidates:
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for i, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError("no JSON object found in reply")


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _reply_text(resp: Any) -> str | None:
    choices = _get(resp, "choices") or []
    if not choices:
        return None
    content = _get(_get(choices[0], "message"), "content")
    if isinstance(content, list):  # some providers return content parts
        content = "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    return content


def _usage_counts(resp: Any) -> tuple[int, int, int]:
    """(uncached input, cached input, output) from an OpenAI-shaped usage block."""
    u = _get(resp, "usage")
    prompt = int(_get(u, "prompt_tokens", 0) or 0)
    output = int(_get(u, "completion_tokens", 0) or 0)
    cached = int(_get(_get(u, "prompt_tokens_details"), "cached_tokens", 0) or 0)
    if not cached:
        cached = int(_get(u, "cache_read_input_tokens", 0) or 0)
    cached = min(cached, prompt)
    return prompt - cached, cached, output


def _is_anthropic(model: str) -> bool:
    return model.startswith(("anthropic/", "claude"))


class Ledger:
    """Running cost. Checked before every call, so a runaway graph stops."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.entries: list[Usage] = []
        self._lock = asyncio.Lock()

    @property
    def usd(self) -> float:
        return sum(e.usd for e in self.entries)

    async def add(self, entry: Usage) -> None:
        async with self._lock:
            self.entries.append(entry)

    def check(self) -> None:
        if self.usd >= self.cfg.budget.max_usd:
            raise BudgetExceeded(
                f"budget cap hit: ${self.usd:.2f} >= ${self.cfg.budget.max_usd:.2f}"
            )


class Client:
    def __init__(
        self,
        cfg: Config,
        api_key: str | None = None,
        *,
        completion: Completion | None = None,
    ) -> None:
        self.cfg = cfg
        self.ledger = Ledger(cfg)
        self._sem = asyncio.Semaphore(cfg.budget.concurrency)
        self._completion: Completion = completion or litellm.acompletion
        # Back-compat with 0.1.x callers that passed an Anthropic key
        # explicitly: it applies to Anthropic models only. Every other
        # provider reads its usual env var (OPENAI_API_KEY, GEMINI_API_KEY...).
        self._legacy_anthropic_key = api_key

    def _call_kwargs(self, node: str, model: str) -> dict[str, Any]:
        role = node.split(":", 1)[0]
        kw: dict[str, Any] = {
            "timeout": self.cfg.budget.request_timeout_s,
            # Silently drop knobs a provider doesn't support instead of
            # failing the node: portability over strictness.
            "drop_params": True,
        }
        kw.update(self.cfg.models.params_for(role))
        if self._legacy_anthropic_key and _is_anthropic(model) and "api_key" not in kw:
            kw["api_key"] = self._legacy_anthropic_key
        return kw

    async def _complete(self, *, node: str, model: str, messages: list[dict], max_tokens: int,
                        transport_retries: int = 2) -> Any:
        extra = self._call_kwargs(node, model)
        for attempt in range(transport_retries + 1):
            async with self._sem:
                # Checked inside the semaphore: a call that queued while
                # others spent the budget must not go out anyway.
                self.ledger.check()
                try:
                    return await self._completion(
                        model=model, messages=messages, max_tokens=max_tokens, **extra
                    )
                except _TRANSIENT:
                    if attempt >= transport_retries:
                        raise
            await asyncio.sleep(2 ** attempt * 2)
        raise RuntimeError("unreachable")  # pragma: no cover

    async def _record(self, node: str, model: str, resp: Any) -> None:
        inp, cached, out = _usage_counts(resp)
        await self.ledger.add(
            Usage(
                node=node,
                model=model,
                input_tokens=inp,
                cached_input_tokens=cached,
                output_tokens=out,
                usd=pricing.call_cost(
                    model, self.cfg,
                    input_tokens=inp, cached_input_tokens=cached, output_tokens=out,
                ),
            )
        )

    async def json_call(
        self,
        *,
        node: str,
        model: str,
        system: str,
        user: str,
        schema: type[T],
        max_tokens: int = 4000,
        retries: int = 1,
    ) -> T:
        """One node, one call, one validated object out. Or it raises.

        `retries` is the number of corrective re-asks after a reply that
        doesn't parse or validate (default: exactly one).
        """
        messages: list[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            resp = await self._complete(
                node=node, model=model, messages=messages, max_tokens=max_tokens
            )
            await self._record(node, model, resp)

            text = _reply_text(resp)
            try:
                return schema.model_validate(extract_json(text))
            except (ValueError, ValidationError) as exc:
                last_err = exc
                if attempt >= retries:
                    break
                messages = messages[:2] + [
                    {"role": "assistant", "content": text or "(empty reply)"},
                    {
                        "role": "user",
                        "content": (
                            "Your previous reply did not validate against the required "
                            f"schema.\nError: {exc}\nReturn ONLY the corrected JSON object, "
                            "no prose, no markdown fences."
                        ),
                    },
                ]

        raise NoValidOutput(f"node {node!r} produced no valid output: {last_err}")

    async def aclose(self) -> None:
        return None
