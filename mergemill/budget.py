"""Spend control: per-run, per-issue and per-day caps with a hard stop.

All amounts handled here are already converted to the configured currency.
Daily and per-issue spend persist in a small local SQLite file so caps hold
across runs.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import BudgetConfig


class BudgetExceeded(Exception):
    """Raised to stop the pipeline when a spending cap would be or has been crossed."""

    def __init__(self, scope: str, limit: float, spent: float, projected: float, currency: str):
        self.scope, self.limit, self.spent, self.projected, self.currency = scope, limit, spent, projected, currency
        super().__init__(
            f"budget cap reached ({scope}): spent {spent:.4f} + next call ~{projected:.4f} "
            f"> limit {limit:.4f} {currency}"
        )


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class SpendStore:
    """Append-only ledger of LLM calls in SQLite."""

    def __init__(self, path: str | Path):
        self.path = str(path) if str(path) == ":memory:" else str(Path(path).expanduser())
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS spend (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL, day TEXT NOT NULL,
                issue_key TEXT NOT NULL, run_id TEXT NOT NULL,
                stage TEXT NOT NULL, model TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL,
                cost REAL NOT NULL)"""
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS spend_day ON spend(day)")
        self._conn.execute("CREATE INDEX IF NOT EXISTS spend_issue ON spend(issue_key)")
        self._conn.commit()

    def add(self, *, issue_key: str, run_id: str, stage: str, model: str,
            prompt_tokens: int, completion_tokens: int, cost: float, day: str | None = None) -> None:
        now = datetime.now(timezone.utc)
        with self._lock:
            self._conn.execute(
                "INSERT INTO spend (ts, day, issue_key, run_id, stage, model, prompt_tokens, completion_tokens, cost)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (now.isoformat(), day or now.strftime("%Y-%m-%d"), issue_key, run_id, stage, model,
                 prompt_tokens, completion_tokens, cost),
            )
            self._conn.commit()

    def _sum(self, where: str, args: tuple) -> float:
        with self._lock:
            row = self._conn.execute(f"SELECT COALESCE(SUM(cost),0) FROM spend WHERE {where}", args).fetchone()
        return float(row[0])

    def day_total(self, day: str | None = None) -> float:
        return self._sum("day = ?", (day or _today(),))

    def issue_total(self, issue_key: str) -> float:
        return self._sum("issue_key = ?", (issue_key,))

    def day_breakdown(self, day: str | None = None) -> list[tuple[str, str, int, int, float]]:
        """Rows of (issue_key, stage, prompt_tokens, completion_tokens, cost) for a day."""
        with self._lock:
            return self._conn.execute(
                "SELECT issue_key, stage, SUM(prompt_tokens), SUM(completion_tokens), SUM(cost) FROM spend "
                "WHERE day = ? GROUP BY issue_key, stage ORDER BY issue_key, stage",
                (day or _today(),),
            ).fetchall()

    def close(self) -> None:
        self._conn.close()


@dataclass
class StageSpend:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    models: set[str] = field(default_factory=set)
    unpriced_calls: int = 0


class BudgetGuard:
    """Checks caps before each LLM call and records actual spend after it."""

    def __init__(self, config: BudgetConfig, store: SpendStore, issue_key: str, run_id: str):
        self.config = config
        self.store = store
        self.issue_key = issue_key
        self.run_id = run_id
        self.run_spent = 0.0
        self.by_stage: dict[str, StageSpend] = {}
        self.exceeded: BudgetExceeded | None = None

    @property
    def currency(self) -> str:
        return self.config.currency

    def remaining(self) -> dict[str, float]:
        c = self.config
        return {
            "run": c.max_per_run - self.run_spent,
            "issue": c.max_per_issue - self.store.issue_total(self.issue_key),
            "day": c.max_per_day - self.store.day_total(),
        }

    def check(self, projected: float = 0.0) -> None:
        """Raise BudgetExceeded if spending ``projected`` more would cross any cap.

        A cap that is already reached always stops, even with projected == 0.
        """
        c = self.config
        checks = (
            ("run", c.max_per_run, self.run_spent),
            ("issue", c.max_per_issue, self.store.issue_total(self.issue_key)),
            ("day", c.max_per_day, self.store.day_total()),
        )
        for scope, limit, spent in checks:
            if spent >= limit or spent + projected > limit:
                self.exceeded = BudgetExceeded(scope, limit, spent, projected, c.currency)
                raise self.exceeded

    def record(self, *, stage: str, model: str, prompt_tokens: int, completion_tokens: int,
               cost: float, priced: bool = True) -> None:
        self.run_spent += cost
        s = self.by_stage.setdefault(stage, StageSpend())
        s.calls += 1
        s.prompt_tokens += prompt_tokens
        s.completion_tokens += completion_tokens
        s.cost += cost
        s.models.add(model)
        if not priced:
            s.unpriced_calls += 1
        self.store.add(issue_key=self.issue_key, run_id=self.run_id, stage=stage, model=model,
                       prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cost=cost)
