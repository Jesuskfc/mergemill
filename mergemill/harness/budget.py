"""Budget slices: a sub-budget carved out of a BudgetGuard (or of another slice).

A slice has the same ``check``/``record`` interface as ``BudgetGuard``, so an
``LLMClient`` can use it directly. Every call is checked against the slice
*and* every cap above it (run, issue, day), and recorded all the way up, so a
subagent can never spend more than its slice nor push its parent over a cap.
"""

from __future__ import annotations

from typing import Any

from ..budget import BudgetExceeded, BudgetGuard


class BudgetSlice:
    def __init__(self, parent: Any, limit: float, scope: str):
        self.parent, self.limit, self.scope = parent, max(0.0, limit), scope
        self.spent = 0.0

    @property
    def currency(self) -> str:
        return self.parent.currency

    @property
    def config(self):
        return self.parent.config

    @property
    def by_stage(self):
        return self.parent.by_stage

    @property
    def run_spent(self) -> float:
        return self.parent.run_spent

    def check(self, projected: float = 0.0) -> None:
        if self.spent >= self.limit or self.spent + projected > self.limit:
            raise BudgetExceeded(self.scope, self.limit, self.spent, projected, self.currency)
        self.parent.check(projected)

    def record(self, **kw: Any) -> None:
        self.spent += kw.get("cost", 0.0)
        self.parent.record(**kw)

    def remaining(self) -> dict[str, float]:
        return {**self.parent.remaining(), self.scope: self.limit - self.spent}


def budget_usage(guard: Any) -> list[tuple[str, float, float]]:
    """(scope, spent, limit) for every cap that applies to ``guard``, innermost first."""
    if isinstance(guard, BudgetSlice):
        return [(guard.scope, guard.spent, guard.limit)] + budget_usage(guard.parent)
    if isinstance(guard, BudgetGuard):
        c = guard.config
        return [("run", guard.run_spent, c.max_per_run),
                ("issue", guard.store.issue_total(guard.issue_key), c.max_per_issue),
                ("day", guard.store.day_total(), c.max_per_day)]
    return []


def remaining_budget(guard: Any) -> float:
    rem = guard.remaining() if hasattr(guard, "remaining") else {}
    return max(0.0, min(rem.values())) if rem else float("inf")
