"""Pre-run cost estimate (``mergemill estimate`` and ``mergemill run --dry-run``).

Heuristic, offline, no model calls. Reports an *expected* figure and a *worst
case* that assumes every stage uses all its iterations, every tester retry
happens, every call uses its full output allowance and, in ``review.mode: fix``,
every review round blocks until ``review.max_fix_rounds`` is used up.

Cost of one tool loop (since 0.2, with history compaction)
---------------------------------------------------------
For turn ``i`` (0-based) of a loop with ``n`` turns::

    prompt_i = B + min(i, K) * (G + O) + max(0, i - K) * C
    cost     = sum_{i<n} (prompt_i * p_in + O * p_out)

* ``B``: base prompt (system prompt + issue + repo listing, + plan for coder and
  reviewer, + diff allowance for the reviewer)
* ``K``: ``context.keep_last_turns`` (turns kept verbatim)
* ``G``: tokens a tool result adds, ``min(TURN_GROWTH_TOKENS, context.max_tool_result_chars / 4)``
* ``O``: output tokens per call (``max_output_tokens`` in the worst case)
* ``C``: tokens a compacted turn still takes (``COMPACTED_TURN_TOKENS``: one summary
  line plus elided tool-call arguments)

Before 0.2 every turn stayed verbatim (``prompt_i = B + i * (G + O)``), so the
cost grew with ``n**2 * (G + O)``. Now the verbatim part is capped at
``K * (G + O)`` and only the small ``C`` term keeps growing, so the cost is
close to linear in ``n`` (``C`` is ~2% of ``G + O`` with the defaults).
``compaction=False`` reproduces the old model for comparison.

Run worst case::

    coder    = loop(coder)    * (tester.max_retries + 1)
    reviewer = loop(reviewer) * llm_reviewers
    coder-fix    = coder    * max_fix_rounds        (review.mode: fix only)
    reviewer-fix = reviewer * max_fix_rounds        (review.mode: fix only)
    polish = (coder + reviewer) * max_polish_rounds  (enabled in fix mode)
    reviewer:falsify = sum(per-pass caps) * (1 + fix_rounds + polish_rounds)

The expected figure omits fix and polish rounds. A cap is not a prediction
of typical usage, so the built-in reviewer's spend is modeled only in the
worst case. The estimate does not load repository instructions or skills.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import FactoryConfig
from .llm import estimate_tokens, price_per_token
from .types import Issue

TURN_GROWTH_TOKENS = 1500  # tokens added to the context per tool turn (file reads, outputs)
COMPACTED_TURN_TOKENS = 100  # what a compacted turn still costs (summary line + elided args)
TYPICAL_OUTPUT_TOKENS = 600
EXPECTED_TURNS = {"planner": 3, "coder": 8, "reviewer": 2}
SYSTEM_PROMPT_TOKENS = 600


@dataclass
class StageEstimate:
    stage: str
    model: str
    calls_expected: int
    calls_worst: int
    cost_expected: float
    cost_worst: float
    priced: bool


@dataclass
class Estimate:
    stages: list[StageEstimate]
    currency: str
    max_per_run: float
    fix_rounds: list[StageEstimate] = field(default_factory=list)  # review.mode=fix worst case
    compaction: bool = True

    @property
    def rows(self) -> list[StageEstimate]:
        return self.stages + self.fix_rounds

    @property
    def expected(self) -> float:
        return sum(s.cost_expected for s in self.rows)

    @property
    def worst(self) -> float:
        return sum(s.cost_worst for s in self.rows)

    @property
    def unpriced(self) -> list[str]:
        return sorted({s.model for s in self.rows if not s.priced and s.stage != "polish"})

    def to_text(self) -> str:
        c = self.currency
        rows = [f"{'stage':<12} {'model':<40} {'calls':>11} {'expected':>10} {'worst':>10}"]
        for s in self.rows:
            calls = "calls vary" if s.stage == "reviewer:falsify" else f"{s.calls_expected:>4} / {s.calls_worst:<4}"
            rows.append(f"{s.stage:<12} {s.model[:40]:<40} {calls:>11} "
                        f"{s.cost_expected:>10.4f} {s.cost_worst:>10.4f}" + ("" if s.priced else "  (no price)"))
        if any(s.stage == "reviewer:falsify" for s in self.stages):
            rows.append("Built-in reviewer: worst-case caps only; not included in expected spend.")
        rows.append(f"{'total':<12} {'':<40} {'':>11} {self.expected:>10.4f} {self.worst:>10.4f}  {c}")
        rows.append(f"Run cap: {self.max_per_run:.2f} {c}. The hard stop applies whatever the estimate says.")
        if self.fix_rounds:
            rows.append("Fix rows: worst case if every review round blocks (review.mode: fix); expected assumes "
                        "approval on the first round.")
        if self.worst > self.max_per_run:
            rows.append("Note: the worst case exceeds the run cap; the run would be stopped at the cap.")
        if self.unpriced:
            rows.append(f"No price known for: {', '.join(self.unpriced)} (add them under 'pricing:').")
        return "\n".join(rows)


def _loop_cost(base: int, turns: int, out_tokens: int, price: tuple[float, float], *,
               keep: int | None = None, growth: int = TURN_GROWTH_TOKENS) -> float:
    """Cost of one tool loop; ``keep=None`` = no compaction (pre-0.2 model). See module docstring."""
    total = 0.0
    for i in range(turns):
        if keep is None:
            prompt = base + i * (growth + out_tokens)
        else:
            prompt = base + min(i, keep) * (growth + out_tokens) + max(0, i - keep) * COMPACTED_TURN_TOKENS
        total += prompt * price[0] + out_tokens * price[1]
    return total


def estimate_run(config: FactoryConfig, issue: Issue | None = None, repo_listing: str = "", *,
                 compaction: bool = True) -> Estimate:
    issue_tokens = estimate_tokens(issue.as_prompt()) if issue else 500
    base = SYSTEM_PROMPT_TOKENS + issue_tokens + estimate_tokens(repo_listing[:20_000])
    rate = config.budget.usd_to_currency
    retries = config.stages.tester.max_retries + 1
    plan_tokens = config.stages.planner.max_output_tokens
    keep = config.context.keep_last_turns if compaction else None
    growth = min(TURN_GROWTH_TOKENS, config.context.max_tool_result_chars // 4) if compaction else TURN_GROWTH_TOKENS
    llm_reviewers = sum(1 for r in config.reviewers if r.type == "llm")
    fix_rounds = config.review.max_fix_rounds if config.review.mode == "fix" else 0
    stages, fixes = [], []
    for stage in ("planner", "coder", "reviewer"):
        scfg = config.stage(stage)
        model = config.model_for(stage)
        price = price_per_token(config, model)
        priced = price is not None
        price = price or (0.0, 0.0)
        stage_base = base + (plan_tokens if stage != "planner" else 0) + (3000 if stage == "reviewer" else 0)
        exp_turns = min(EXPECTED_TURNS[stage], scfg.max_iterations)
        worst_turns = scfg.max_iterations
        rounds_worst = {"coder": retries, "reviewer": llm_reviewers}.get(stage, 1)
        exp_rounds = 1 if stage != "reviewer" else llm_reviewers
        exp = _loop_cost(stage_base, exp_turns, min(TYPICAL_OUTPUT_TOKENS, scfg.max_output_tokens), price,
                         keep=keep, growth=growth) * exp_rounds
        worst_one = _loop_cost(stage_base, worst_turns, scfg.max_output_tokens, price, keep=keep, growth=growth)
        worst = worst_one * rounds_worst
        stages.append(StageEstimate(stage, model, exp_turns * exp_rounds, worst_turns * rounds_worst,
                                    exp * rate, worst * rate, priced))
        if fix_rounds and stage != "planner":
            fixes.append(StageEstimate(f"{stage}-fix", model, 0, worst_turns * rounds_worst * fix_rounds,
                                       0.0, worst * fix_rounds * rate, priced))
    polish_rounds = (
        config.review.max_polish_rounds if config.review.mode == "fix" and config.review.polish != "none" else 0
    )
    if polish_rounds:
        coder, reviewer = stages[1:]
        stages.append(StageEstimate(
            "polish", "coder + LLM reviewers", 0,
            (coder.calls_worst + reviewer.calls_worst) * polish_rounds, 0.0,
            (coder.cost_worst + reviewer.cost_worst) * polish_rounds,
            coder.priced and (reviewer.priced or not llm_reviewers),
        ))
    capped_reviewers = [r for r in config.reviewers if r.type == "falsify"]
    if capped_reviewers:
        run_cap = config.budget.max_per_run
        per_pass = sum(min(run_cap, r.max_usd * rate) if r.max_usd is not None else run_cap
                       for r in capped_reviewers)
        stages.append(StageEstimate(
            "reviewer:falsify", "per-pass cap", 0, 0, 0.0,
            per_pass * (1 + fix_rounds + polish_rounds), True,
        ))
    return Estimate(stages, config.budget.currency, config.budget.max_per_run, fixes, compaction)
