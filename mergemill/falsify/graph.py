"""The executor.

    gates (deterministic, free) ──┐
                                  ├──> per file: fan-out over lenses
    router (code, free) ──────────┘         └─> per finding: falsify
                                                     └─> stream to collector
                                                              │
                                                        [the one barrier]
                                                              │
                                                          synthesize

Two properties are load-bearing:

1. **No barrier between stages.** A file that finishes finding does not wait
   for its siblings before its findings go to the falsifier. The only
   synchronisation point is the final synthesis, which genuinely cannot
   proceed without the complete set.

2. **Failure is isolated.** One node throwing resolves to nothing rather
   than taking down the run — asyncio's answer to Promise.allSettled.
"""

from __future__ import annotations

import asyncio
import time

from .config import Config
from .gates import run_gates, suppressed_by_gates
from .llm import BudgetExceeded, Client, Completion
from .models import (
    Depth,
    FileUnit,
    GateHit,
    RunResult,
    ReviewedFinding,
    Verdict,
)
from .nodes import falsify, find, synthesize
from .pricing import check_prices
from .router import lenses_for, route


def dedupe(candidates: list) -> list:
    """Keep one finding per distinct claim; the most severe wording wins."""
    from .gates import _terms

    kept: list = []
    for c in sorted(candidates, key=lambda f: f.severity.rank):
        terms = _terms(c.title)
        dup = False
        for k in kept:
            if k.id == c.id:
                dup = True
            elif k.file == c.file and k.line == c.line:
                other = _terms(k.title)
                union = terms | other
                dup = bool(union) and len(terms & other) / len(union) >= 0.5
            if dup:
                break
        if not dup:
            kept.append(c)
    return kept


def _why(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {text[:160]}" if text else type(exc).__name__


async def _review_unit(
    client: Client,
    unit: FileUnit,
    plan,
    gate_hits: list[GateHit],
    cfg: Config,
    cwd: str | None,
    sink: asyncio.Queue,
    incidents: list[str],
) -> None:
    """One file's entire journey: find -> falsify -> sink.

    Deliberately *not* two global stages. A fast file reaches the sink while
    a slow one is still on its first lens.
    """
    lenses = lenses_for(unit, plan)

    found = await asyncio.gather(
        *(find(client, unit, lens, gate_hits, cfg) for lens in lenses),
        return_exceptions=True,
    )

    candidates = []
    for lens, res in zip(lenses, found):
        if isinstance(res, BaseException):
            # One lens failing must not sink the file, but it must not vanish
            # either: an unreviewed lens is not a clean lens.
            incidents.append(f"{unit.path}: lens `{lens}` did not run ({_why(res)})")
            continue
        candidates.extend(res)

    # Drop anything a linter already reported: same information, zero cost.
    if cfg.gates.suppress_agent_overlap:
        candidates = [
            c for c in candidates
            if suppressed_by_gates(c, gate_hits, cfg.gates.overlap_window) is None
        ]

    # Dedupe before paying to falsify: identical ids, and the same claim made
    # by several lenses on the same line (seen in real runs: three lenses each
    # reporting the same suspicious comment, three falsifier calls).
    unique = dedupe(candidates)

    reviewed = await asyncio.gather(
        *(falsify(client, c, unit, cfg, cwd) for c in unique),
        return_exceptions=True,
    )

    for c, r in zip(unique, reviewed):
        if isinstance(r, ReviewedFinding):
            if r.rebuttal.reasoning.startswith("falsifier node failed"):
                incidents.append(f"{c.anchor}: falsifier did not run; finding left unverified")
            await sink.put(r)
        else:
            incidents.append(f"{c.anchor}: falsifier did not run ({_why(r)})")


async def review(
    units: list[FileUnit],
    cfg: Config,
    *,
    api_key: str | None = None,
    cwd: str | None = None,
    on_event=None,
    completion: Completion | None = None,
) -> RunResult:
    """Run the review graph.

    `completion` replaces `litellm.acompletion` (tests, custom gateways).
    `api_key` is kept for 0.1.x callers and only applies to Anthropic models;
    every provider otherwise reads its own env var via LiteLLM.

    Raises `UnknownPriceError` before anything runs if a configured model
    can't be priced and `budget.on_unknown_price` is "error".
    """
    started = time.monotonic()
    result = RunResult()

    def emit(msg: str) -> None:
        if on_event:
            on_event(msg)

    # Before anything else: a cap on a model we can't price is no cap at all.
    check_prices(cfg, warn=emit)

    # --- free nodes first -------------------------------------------------
    result.gate_hits = run_gates(units, cfg, cwd=cwd)
    emit(f"gates: {len(result.gate_hits)} deterministic finding(s), $0.00")

    plan = route(units, cfg)
    result.plan = plan
    emit(f"router: {plan.depth.value} :: {plan.reason}")
    emit(f"lenses: {', '.join(plan.lenses) or '-'}")

    if plan.depth is Depth.SKIP:
        result.summary = "Nothing to review."
        return result

    if plan.depth is Depth.QUICK:
        # Small, low-risk change: the graph has to earn its coordination
        # cost like any other architectural decision, and here it doesn't.
        cfg = cfg.model_copy(deep=True)
        cfg.models.finder = cfg.models.router
        cfg.models.params["finder"] = cfg.models.params_for("router")
        emit("quick path: single lens on the cheap tier")

    client = Client(cfg, api_key=api_key, completion=completion)
    sink: asyncio.Queue = asyncio.Queue()

    try:
        workers = [
            asyncio.create_task(
                _review_unit(client, u, plan, result.gate_hits, cfg, cwd, sink, result.incidents)
            )
            for u in units
        ]

        # Drain as results arrive rather than after everything finishes.
        async def drain() -> None:
            while True:
                rf: ReviewedFinding = await sink.get()
                bucket = {
                    Verdict.CONFIRMED: result.confirmed,
                    Verdict.REFUTED: result.refuted,
                    Verdict.UNCERTAIN: result.uncertain,
                }[rf.rebuttal.verdict]
                bucket.append(rf)
                emit(
                    f"  {rf.rebuttal.verdict.value:>9} {rf.finding.anchor} "
                    f"[{rf.severity.value}] {rf.finding.title[:60]}"
                )
                sink.task_done()

        drainer = asyncio.create_task(drain())

        done = await asyncio.gather(*workers, return_exceptions=True)
        for unit, res in zip(units, done):
            if isinstance(res, BudgetExceeded):
                emit(f"!! {res}")
                result.incidents.append(f"{unit.path}: {res}")
            elif isinstance(res, BaseException):
                result.failed_units.append(unit.path)
                result.incidents.append(f"{unit.path}: review failed ({_why(res)})")

        await sink.join()
        drainer.cancel()

        # --- the one legitimate barrier ----------------------------------
        try:
            synth = await synthesize(client, result.confirmed, cfg)
            result.summary = synth.summary
            if synth.root_causes:
                result.summary += "\n\n**Root causes:** " + "; ".join(synth.root_causes)
        except Exception as exc:
            result.summary = f"(synthesis node failed: {exc})"
            result.incidents.append(f"synthesis did not run ({_why(exc)})")

        if result.incidents:
            for line in result.incidents:
                emit(f"!! incomplete: {line}")
            if not result.confirmed:
                # Never let "nothing ran" read as "nothing found".
                result.summary = (
                    "Review incomplete: part of the graph did not run, so the absence "
                    "of findings below is not evidence of a clean change."
                )

        result.usage = client.ledger.entries
    finally:
        await client.aclose()

    result.wall_seconds = time.monotonic() - started
    return result
