"""Orchestrates planner -> coder <-> tester -> reviewers [-> fix rounds] -> (commit, push, PR).

With ``review.mode: fix`` a blocking review does not end the run straight away:
the blocking findings go back to the coder, the tests run again (with the usual
tester retries) and then every reviewer runs again, up to
``review.max_fix_rounds`` times. Every model call of every round goes through
the same BudgetGuard, so a cap reached mid-round stops the run cleanly.
"""

from __future__ import annotations

import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import NAME
from .budget import BudgetExceeded, BudgetGuard, SpendStore, StageSpend
from .config import ConfigError, FactoryConfig
from .github import GitHubClient, GitHubError, GitRepo, GitError
from .harness.runtime import Runtime, make_tracer
from .llm import Backend, LLMClient, UnknownPriceError
from .sandbox import SandboxUnavailable, check_sandbox
from .stages import (
    ReviewContext, Reviewer, RunContext, blocking_findings, build_reviewers, failure_report, polish_findings,
    review_feedback,
    run_coder, run_planner, run_tests,
)
from .tools import Workspace
from .types import Finding, Issue, ReviewResult, TestReport

log = logging.getLogger(__name__)

STATUS_TEXT = {
    "approved": "Approved: tests pass and all reviewers approved",
    "blocked": "Blocked by review",
    "tests_failed": "Tests still failing after all retries",
    "no_changes": "The coder made no changes",
    "budget_exceeded": "Stopped: budget cap reached",
    "error": "Stopped: error",
}


@dataclass
class ReviewRound:
    """One pass of every reviewer, plus the coder's fix attempt if the round blocked."""

    number: int
    reviews: list[ReviewResult] = field(default_factory=list)
    fix_summary: str = ""  # coder notes for the fix that followed this round
    fixed_files: list[str] = field(default_factory=list)
    fix_tests: TestReport | None = None
    outcome: str = ""  # approved | blocked | fixed | fix_failed_tests | fix_no_changes | interrupted
    polish: str = ""  # what happened to the non-blocking findings of an approved round

    @property
    def approved(self) -> bool:
        return bool(self.reviews) and all(r.approved for r in self.reviews)

    def to_markdown(self) -> list[str]:
        if self.approved:
            return [f"**Round {self.number}:** approved by all reviewers"] + ([f"- Polish: {self.polish}"]
                                                                              if self.polish else [])
        blockers = [r.reviewer for r in self.reviews if not r.approved]
        lines = [f"**Round {self.number}:** blocked by {', '.join(blockers)}"]
        lines += [f.as_markdown() + f" _(from {rv})_" for rv, f in blocking_findings(self.reviews)]
        if self.outcome in ("fixed", "fix_failed_tests", "fix_no_changes"):
            files = ", ".join(f"`{f}`" for f in self.fixed_files) or "no files"
            t = self.fix_tests
            tests = f"tests {'PASSED' if t.passed else 'FAILED'} after {t.attempts} attempt(s)" if t else "tests not run"
            lines += [f"- Fix: coder edited {files}; {tests}."]
            if self.fix_summary:
                lines += [f"- Coder notes: {self.fix_summary.strip().splitlines()[0][:300]}"]
        elif self.outcome == "interrupted":
            lines += ["- Fix interrupted (budget cap or error)."]
        elif self.outcome == "blocked":
            lines += ["- No further fix round (review.mode=block or max_fix_rounds reached)."]
        return lines


@dataclass
class RunReport:
    issue: Issue
    run_id: str
    branch: str = ""
    status: str = "error"
    plan: str = ""
    coder_summary: str = ""
    changed_files: list[str] = field(default_factory=list)
    diffstat: str = ""
    diff: str = ""
    tests: TestReport | None = None
    reviews: list[ReviewResult] = field(default_factory=list)  # reviews of the last round
    review_rounds: list[ReviewRound] = field(default_factory=list)
    spend: dict[str, StageSpend] = field(default_factory=dict)
    total_cost: float = 0.0
    currency: str = "USD"
    remaining: dict[str, float] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    commit: str = ""
    pr_url: str = ""
    trace_path: str = ""  # JSONL trace of every agent of the run (harness.trace)

    @property
    def approved(self) -> bool:
        return self.status == "approved"

    def to_markdown(self) -> str:
        c = self.currency
        lines = [f"## {NAME} run for #{self.issue.number}: {self.issue.title}", "",
                 f"**Status:** {STATUS_TEXT.get(self.status, self.status)}  ",
                 f"**Run:** `{self.run_id}`" + (f" · **Branch:** `{self.branch}`" if self.branch else ""), ""]
        if self.errors:
            lines += ["### Errors", *[f"- {e}" for e in self.errors], ""]
        lines += ["### Plan", self.plan or "_(none)_", ""]
        lines += ["### Changes"]
        if self.changed_files:
            lines += [f"- `{f}`" for f in self.changed_files]
            if self.diffstat:
                lines += ["", "```", self.diffstat, "```"]
        else:
            lines += ["_(no files changed)_"]
        if self.coder_summary:
            lines += ["", "<details><summary>Coder notes</summary>", "", self.coder_summary, "", "</details>"]
        lines += [""]
        lines += ["### Tests"]
        if self.tests is None:
            lines += ["_(not run)_"]
        else:
            lines += [f"{'PASSED' if self.tests.passed else 'FAILED'} after {self.tests.attempts} attempt(s)"]
            for r in self.tests.results:
                lines += [f"- `{r.command}` exit={r.returncode}{' (timeout)' if r.timed_out else ''}"]
            failed = [r for r in self.tests.results if not r.ok]
            if failed:
                lines += ["", "```", failed[0].output[-3000:], "```"]
        lines += ["", "### Review"]
        if not self.reviews:
            lines += ["_(not run)_"]
        for rv in self.reviews:
            lines += [f"**{rv.reviewer}:** {'approve' if rv.approved else 'BLOCK'}" +
                      (f" — {rv.summary}" if rv.summary else "")]
            lines += [f.as_markdown() for f in rv.findings]
        if len(self.review_rounds) > 1 or any((r.outcome != "approved" and r.outcome != "blocked") or r.polish
                                             for r in self.review_rounds):
            lines += ["", "### Review rounds"]
            for rr in self.review_rounds:
                lines += rr.to_markdown()
        if self.violations:
            lines += ["", "### Workspace violations (rejected tool calls)", *[f"- {v}" for v in self.violations]]
        lines += ["", "### Cost", "", f"| Stage | Model | Calls | Input tok | Output tok | Cost ({c}) |",
                  "|---|---|---:|---:|---:|---:|"]
        for stage, s in self.spend.items():
            unpriced = f" ({s.unpriced_calls} unpriced)" if s.unpriced_calls else ""
            lines += [f"| {stage} | {', '.join(sorted(s.models))} | {s.calls} | {s.prompt_tokens} | "
                      f"{s.completion_tokens} | {s.cost:.4f}{unpriced} |"]
        lines += [f"| **total** | | | | | **{self.total_cost:.4f}** |", ""]
        if self.remaining:
            lines += ["Budget left: " + ", ".join(f"{k} {v:.2f} {c}" for k, v in self.remaining.items()), ""]
        lines += [f"<sub>Generated by {NAME}. Review before merging.</sub>"]
        return "\n".join(lines)


def branch_name(prefix: str, issue: Issue) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", issue.title.lower()).strip("-")[:40].strip("-")
    return f"{prefix}issue-{issue.number}" + (f"-{slug}" if slug else "")


class Pipeline:
    def __init__(self, config: FactoryConfig, repo_path: str | Path, *, backend: Backend | None = None,
                 store: SpendStore | None = None, reviewers: list[Reviewer] | None = None,
                 github: GitHubClient | None = None, run_id: str | None = None):
        self.config = config
        self.repo_path = Path(repo_path).resolve()
        self.backend = backend
        self.store = store or SpendStore(config.budget.db_path)
        self.reviewers = reviewers if reviewers is not None else build_reviewers(config.reviewers)
        self.github = github
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.git = GitRepo(self.repo_path)

    def issue_key(self, issue: Issue) -> str:
        slug = self.config.github.repo or self.git.remote_slug(self.config.github.remote) or self.repo_path.name
        return f"{slug}#{issue.number}"

    def run(self, issue: Issue, *, publish: bool = True) -> RunReport:
        cfg = self.config
        report = RunReport(issue=issue, run_id=self.run_id, currency=cfg.budget.currency)
        guard = BudgetGuard(cfg.budget, self.store, self.issue_key(issue), self.run_id)
        workspace = Workspace(self.repo_path, cfg.workspace, sandbox=cfg.sandbox)
        llm = LLMClient(cfg, guard, self.backend)
        ctx = RunContext(cfg, issue, workspace, llm)
        tracer = None

        try:
            if not self.git.is_repo():
                raise GitError(f"{self.repo_path} is not a git repository")
            if not self.git.is_clean():
                raise GitError("working tree is not clean; commit or stash first")
            check_sandbox(cfg.sandbox)  # fail before any spend if the sandbox cannot run
            guard.check(0)  # refuse to start if a cap is already reached
            tracer = make_tracer(cfg, self.repo_path, self.run_id)
            if tracer.path:
                report.trace_path = str(tracer.path)
            ctx.harness = Runtime(cfg, workspace, llm, tracer=tracer, run_id=self.run_id)
            tracer.event("run_start", kind="pipeline", issue=issue.number, title=issue.title,
                         models={s: cfg.model_for(s) for s in ("planner", "coder", "reviewer")})
            report.branch = branch_name(cfg.github.branch_prefix, issue)
            self.git.create_branch(report.branch)

            log.info("planner: %s", cfg.model_for("planner"))
            report.plan = run_planner(ctx)

            report.coder_summary, report.tests = self._code_and_test(ctx, report.plan)
            self._refresh_diff(report, workspace)

            if not workspace.changed:
                report.status = "no_changes"
            elif not (report.tests and report.tests.passed):
                report.status = "tests_failed"
            else:
                self._review_loop(ctx, report, workspace)
        except BudgetExceeded as e:
            report.status = "budget_exceeded"
            report.errors.append(str(e))
        except (UnknownPriceError, GitError, SandboxUnavailable, ConfigError) as e:
            report.status = "error"
            report.errors.append(str(e))
        finally:
            for rr in report.review_rounds:
                if not rr.outcome:
                    rr.outcome = "interrupted"
            report.changed_files = sorted(workspace.changed)
            report.violations = list(workspace.violations)
            report.spend = dict(guard.by_stage)
            report.total_cost = guard.run_spent
            report.remaining = guard.remaining()
            if tracer is not None:
                tracer.event("run_end", status=report.status, cost=report.total_cost,
                             changed_files=report.changed_files, errors=report.errors)
                tracer.close()

        self._finish(report, publish)
        return report

    # ------------------------------------------------------------------ stages
    def _code_and_test(self, ctx: RunContext, plan: str,
                       review_fb: str | None = None) -> tuple[str, TestReport | None]:
        """Coder <-> tester loop with ``tester.max_retries`` retries. Returns (coder notes, last test report)."""
        cfg = self.config
        attempts = cfg.stages.tester.max_retries + 1
        test_fb, summary, tests = None, "", None
        for attempt in range(1, attempts + 1):
            log.info("coder attempt %d/%d: %s", attempt, attempts, cfg.model_for("coder"))
            summary = run_coder(ctx, plan, test_fb, review_fb)
            if not ctx.workspace.changed:
                return summary, None
            results = run_tests(ctx)
            tests = TestReport(passed=all(r.ok for r in results), attempts=attempt, results=results)
            if tests.passed:
                break
            test_fb = failure_report(results)
        return summary, tests

    def _refresh_diff(self, report: RunReport, workspace: Workspace) -> None:
        report.changed_files = sorted(workspace.changed)
        if report.changed_files:
            report.diff = self.git.diff(report.changed_files)
            report.diffstat = self.git.diffstat(report.changed_files)

    def _review_loop(self, ctx: RunContext, report: RunReport, workspace: Workspace) -> None:
        rcfg = self.config.review
        previous: list[Finding] = []
        polished = 0
        fallback: tuple[ReviewRound, dict] | None = None  # approved round + its files, while polishing
        while True:
            if fallback is not None and report.review_rounds[-1].approved and report.review_rounds[-1] is not fallback[0]:
                fallback = None  # the polished change was approved: it is the change now
            rr = ReviewRound(number=len(report.review_rounds) + 1)
            report.review_rounds.append(rr)
            rctx = ReviewContext(ctx, report.plan, report.diff, report.tests, round=rr.number,
                                 previous_findings=previous)
            for reviewer in self.reviewers:
                log.info("review round %d: %s", rr.number, reviewer.name)
                rr.reviews.append(reviewer.review(rctx))
            report.reviews = rr.reviews
            if rr.approved:
                rr.outcome, report.status = "approved", "approved"
                pairs = polish_findings(rr.reviews, rcfg.polish) if rcfg.mode == "fix" else []
                if not pairs or polished >= rcfg.max_polish_rounds:
                    return
                polished += 1
                fallback = self._polish(ctx, report, workspace, rr, pairs)
                if fallback is None:
                    return  # nothing changed, or the approved version was restored
                previous = [f for _, f in pairs]
                continue  # re-review the polished change
            if fallback is not None:
                # The polished change does not pass review: ship the version that did.
                approved_round, snapshot = fallback
                self._restore(report, workspace, snapshot)
                approved_round.polish += " Reverted: a reviewer blocked the polished change."
                rr.outcome = "polish_reverted"
                report.reviews, report.status = approved_round.reviews, "approved"
                return
            if rcfg.mode == "block" or rr.number > rcfg.max_fix_rounds:
                rr.outcome, report.status = "blocked", "blocked"
                return

            log.info("review round %d blocked: sending %d finding(s) back to the coder",
                     rr.number, len(blocking_findings(rr.reviews)))
            previous = [f for _, f in blocking_findings(rr.reviews)]
            before = len(workspace.write_log)
            rr.fix_summary, rr.fix_tests = self._code_and_test(ctx, report.plan, review_feedback(rr.reviews))
            rr.fixed_files = sorted(set(workspace.write_log[before:]))
            report.tests = rr.fix_tests
            if rr.fix_summary:
                report.coder_summary += f"\n\n**Fix after review round {rr.number}:** {rr.fix_summary}"
            self._refresh_diff(report, workspace)
            if not rr.fixed_files:
                rr.outcome, report.status = "fix_no_changes", "blocked"
                return
            if not (rr.fix_tests and rr.fix_tests.passed):
                rr.outcome, report.status = "fix_failed_tests", "tests_failed"
                return
            rr.outcome = "fixed"

    # ------------------------------------------------------------------ polish
    def _snapshot(self, report: RunReport, workspace: Workspace) -> dict:
        files = {}
        for rel in workspace.changed:
            path = workspace.root / rel
            files[rel] = path.read_bytes() if path.is_file() else None
        return {"files": files, "changed": set(workspace.changed), "tests": report.tests,
                "summary": report.coder_summary}

    def _restore(self, report: RunReport, workspace: Workspace, snap: dict) -> None:
        for rel in set(workspace.changed) | set(snap["files"]):
            path = workspace.root / rel
            data = snap["files"].get(rel)
            if data is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(data)
        workspace.changed.clear()
        workspace.changed.update(snap["changed"])
        report.tests, report.coder_summary = snap["tests"], snap["summary"]
        self._refresh_diff(report, workspace)

    def _polish(self, ctx: RunContext, report: RunReport, workspace: Workspace, rr: ReviewRound,
                pairs: list[tuple[str, Finding]]) -> tuple[ReviewRound, dict] | None:
        """Send the non-blocking findings of an approved round to the coder, best effort.

        Returns (approved round, snapshot) when the change was edited and still passes the
        tests, so the caller re-reviews it and can fall back. Returns None when nothing
        usable came out; the approved version is then back in place, untouched.
        """
        snap = self._snapshot(report, workspace)
        before = len(workspace.write_log)
        feedback = ("The change below was APPROVED. These findings did not block it. Fix the ones that are "
                    "real with the smallest possible edit, add a test for each behaviour you change, and "
                    "leave everything else alone. If a finding is out of the issue's scope, skip it.\n\n"
                    + review_feedback(rr.reviews, pairs))
        log.info("polish: sending %d non-blocking finding(s) back to the coder", len(pairs))
        try:
            summary, tests = self._code_and_test(ctx, report.plan, feedback)
        except BudgetExceeded as e:
            self._restore(report, workspace, snap)
            rr.polish = f"skipped, budget cap reached ({e.scope}); the approved change is unchanged."
            return None
        edited = sorted(set(workspace.write_log[before:]))
        if not edited:
            self._restore(report, workspace, snap)
            rr.polish = f"{len(pairs)} non-blocking finding(s) sent to the coder; it changed nothing."
            return None
        if not (tests and tests.passed):
            self._restore(report, workspace, snap)
            rr.polish = (f"{len(pairs)} non-blocking finding(s) sent to the coder; its edit broke the tests, "
                         "so the approved change was restored.")
            return None
        report.tests = tests
        if summary:
            report.coder_summary += f"\n\n**Polish after review round {rr.number}:** {summary}"
        self._refresh_diff(report, workspace)
        rr.polish = (f"{len(pairs)} non-blocking finding(s) sent to the coder; it edited "
                     + ", ".join(f"`{f}`" for f in edited) + " and the tests pass.")
        return rr, snap

    def _finish(self, report: RunReport, publish: bool) -> None:
        cfg = self.config.github
        if report.approved:
            try:
                report.commit = self.git.commit(
                    f"{report.issue.title} (#{report.issue.number})\n\nGenerated by {NAME}, run {report.run_id}.",
                    report.changed_files)
            except GitError as e:
                report.status = "error"
                report.errors.append(str(e))
                return
        if not (publish and self.github):
            return
        try:
            if report.approved:
                self.git.push(cfg.remote, report.branch, os.environ.get(cfg.token_env))
                pr = self.github.create_pull(head=report.branch, base=cfg.base_branch,
                                             title=f"{report.issue.title} (#{report.issue.number})",
                                             body=f"Closes #{report.issue.number}\n\n{report.to_markdown()}",
                                             draft=cfg.draft_pr)
                report.pr_url = pr.get("html_url", "")
                self.github.comment_issue(report.issue.number, f"{NAME} opened {report.pr_url}")
            elif cfg.comment_on_failure:
                self.github.comment_issue(report.issue.number, report.to_markdown())
        except (GitHubError, GitError) as e:
            report.errors.append(f"publish failed: {e}")
