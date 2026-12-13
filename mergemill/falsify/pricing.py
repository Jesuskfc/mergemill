"""What a call costs, for any provider.

Resolution order for every model:

1. A manual ``[pricing."provider/model"]`` entry in falsify.toml. Always wins:
   it is how you price a private deployment, a negotiated rate, or a model
   LiteLLM's table doesn't know yet.
2. LiteLLM's bundled price table (``litellm.cost_per_token``).
3. Unknown. The budget cap cannot protect you from a model it can't price,
   so by default the run refuses to start (``on_unknown_price = "error"``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .config import NODE_ROLES, Config, Price

# Use the price table that ships with the installed LiteLLM instead of fetching
# one over the network at import time. Same input, same cost, every run.
# Set LITELLM_LOCAL_MODEL_COST_MAP=False to opt back into the remote table.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm

litellm.suppress_debug_info = True

CACHE_READ_RATIO = 0.10  # cache hits bill at ~10% of input when not priced explicitly


class UnknownPriceError(ValueError):
    """Raised before a run starts when a configured model has no price."""


@dataclass(frozen=True)
class PriceSource:
    model: str
    source: str  # "manual" | "litellm" | "unknown"
    input_per_mtok: float | None = None
    output_per_mtok: float | None = None


def _litellm_price(model: str) -> tuple[float, float] | None:
    try:
        info = litellm.get_model_info(model)
    except Exception:
        return None
    pin = info.get("input_cost_per_token")
    pout = info.get("output_cost_per_token")
    if pin is None or pout is None:
        return None
    return float(pin) * 1e6, float(pout) * 1e6


def resolve(model: str, cfg: Config) -> PriceSource:
    manual = cfg.price_of(model)
    if manual is not None:
        return PriceSource(model, "manual", manual.input_per_mtok, manual.output_per_mtok)
    lp = _litellm_price(model)
    if lp is not None:
        return PriceSource(model, "litellm", *lp)
    return PriceSource(model, "unknown")


def node_models(cfg: Config) -> dict[str, str]:
    return {role: cfg.models.model_for(role) for role in NODE_ROLES}


def unknown_models(cfg: Config) -> list[str]:
    seen: list[str] = []
    for model in node_models(cfg).values():
        if model not in seen and resolve(model, cfg).source == "unknown":
            seen.append(model)
    return seen


def check_prices(cfg: Config, warn=None) -> list[str]:
    """Fail fast, before any token is spent, if a model can't be priced.

    Returns the list of unpriced models (only non-empty in "warn" mode).
    """
    missing = unknown_models(cfg)
    if not missing:
        return []
    hint = "\n".join(
        f'  [pricing."{m}"]\n  input_per_mtok = <usd>\n  output_per_mtok = <usd>' for m in missing
    )
    msg = (
        f"no known price for model(s): {', '.join(missing)}. The budget cap can't "
        f"enforce a limit on a model it can't price. Add a manual price to "
        f"falsify.toml:\n{hint}\nor set `on_unknown_price = \"warn\"` under [budget] "
        f"to run anyway (those calls are counted as $0)."
    )
    if cfg.budget.on_unknown_price == "error":
        raise UnknownPriceError(msg)
    if warn:
        warn(f"warning: {msg}")
    return missing


def _manual_cost(p: Price, input_tokens: int, cached: int, output_tokens: int) -> float:
    cached_rate = (
        p.cached_input_per_mtok
        if p.cached_input_per_mtok is not None
        else p.input_per_mtok * CACHE_READ_RATIO
    )
    return (
        input_tokens / 1e6 * p.input_per_mtok
        + cached / 1e6 * cached_rate
        + output_tokens / 1e6 * p.output_per_mtok
    )


def call_cost(
    model: str, cfg: Config, *, input_tokens: int, cached_input_tokens: int, output_tokens: int
) -> float:
    """USD for one call. `input_tokens` excludes cache reads."""
    manual = cfg.price_of(model)
    if manual is not None:
        return _manual_cost(manual, input_tokens, cached_input_tokens, output_tokens)
    try:
        pin, pout = litellm.cost_per_token(
            model=model,
            prompt_tokens=input_tokens + cached_input_tokens,
            completion_tokens=output_tokens,
            cache_read_input_tokens=cached_input_tokens,
        )
        return float(pin) + float(pout)
    except Exception:
        # Only reachable for unpriced models, which check_prices() already
        # rejected unless the user opted into on_unknown_price = "warn".
        return 0.0
