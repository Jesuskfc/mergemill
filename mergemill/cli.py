"""Command-line interface."""

from __future__ import annotations

import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Optional

import typer

from . import NAME, __version__
from .budget import BudgetExceeded, SpendStore
from .config import ConfigError, FactoryConfig, find_config, load_config, parse_config
from .estimate import estimate_run
from .github import GitHubClient, GitHubError, GitRepo
from .pipeline import Pipeline
from .sandbox import SandboxUnavailable, check_sandbox
from .tools import Workspace
from .types import Issue

app = typer.Typer(help=f"{NAME}: turn GitHub issues into reviewed pull requests, with any model.",
                  no_args_is_help=True, add_completion=False)
trace_app = typer.Typer(help="Inspect and replay agent traces.", no_args_is_help=True)
app.add_typer(trace_app, name="trace")

RepoOpt = typer.Option(Path("."), "--repo", "-r", help="Path to the git repository.")
ConfigOpt = typer.Option(None, "--config", "-c", help="Path to factory.yaml (default: <repo>/factory.yaml).")


def _load(repo: Path, config: Optional[Path]):
    try:
        return load_config(find_config(repo, config))
    except ConfigError as e:
        typer.secho(f"config error: {e}", fg="red", err=True)
        raise typer.Exit(2)


def _issue_from_file(path: Path, number: int) -> Issue:
    text = path.read_text(encoding="utf-8").strip()
    title, _, body = text.partition("\n")
    return Issue(number=number, title=title.lstrip("# ").strip(), body=body.strip())


def _repo_slug(cfg, repo: Path) -> Optional[str]:
    return cfg.github.repo or GitRepo(repo).remote_slug(cfg.github.remote)


def _github(cfg, repo: Path) -> Optional[GitHubClient]:
    token = os.environ.get(cfg.github.token_env)
    slug = _repo_slug(cfg, repo)
    if not token or not slug:
        return None
    return GitHubClient(slug, token, cfg.github.api_url)


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging.")) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    for noisy in ("LiteLLM", "litellm", "httpx", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@app.command()
def run(
    issue: int = typer.Option(..., "--issue", "-i", help="Issue number."),
    repo: Path = RepoOpt,
    config: Optional[Path] = ConfigOpt,
    dry_run: bool = typer.Option(False, "--dry-run", help="Only estimate cost; call no model."),
    issue_file: Optional[Path] = typer.Option(None, help="Read the issue from a local file (title on line 1)."),
    publish: bool = typer.Option(True, "--publish/--no-publish", help="Push and open a PR / comment on GitHub."),
    summary_out: Optional[Path] = typer.Option(None, help="Also write the markdown summary to this file."),
) -> None:
    """Run the pipeline on one issue."""
    cfg = _load(repo, config)
    gh = _github(cfg, repo)
    try:
        if issue_file:
            the_issue = _issue_from_file(issue_file, issue)
        elif gh:
            the_issue = gh.get_issue(issue)
        else:
            typer.secho(f"no issue source: set {cfg.github.token_env} (and github.repo or a GitHub remote) "
                        "or pass --issue-file", fg="red", err=True)
            raise typer.Exit(2)
    except GitHubError as e:
        typer.secho(str(e), fg="red", err=True)
        raise typer.Exit(1)

    if dry_run:
        listing = Workspace(repo, cfg.workspace).list_files(".", max_entries=300)
        est = estimate_run(cfg, the_issue, listing)
        typer.echo(est.to_text())
        store = SpendStore(cfg.budget.db_path)
        slug = _repo_slug(cfg, repo) or Path(repo).resolve().name
        b = cfg.budget
        typer.echo(f"Spent today: {store.day_total():.4f}/{b.max_per_day:.2f} {b.currency}; "
                   f"on this issue: {store.issue_total(f'{slug}#{issue}'):.4f}/{b.max_per_issue:.2f} {b.currency}")
        return

    report = Pipeline(cfg, repo, github=gh).run(the_issue, publish=publish)
    md = report.to_markdown()
    typer.echo(md)
    if summary_out:
        summary_out.write_text(md, encoding="utf-8")
    if report.pr_url:
        typer.secho(f"PR: {report.pr_url}", fg="green", err=True)
    if report.trace_path:
        typer.echo(f"Trace: {report.trace_path}", err=True)
    raise typer.Exit(0 if report.approved else 1)


@app.command()
def estimate(
    repo: Path = RepoOpt,
    config: Optional[Path] = ConfigOpt,
    issue_file: Optional[Path] = typer.Option(None, help="Issue text to size the prompt with."),
) -> None:
    """Estimate the cost of one run with the current factory.yaml, without calling any model."""
    cfg = _load(repo, config)
    the_issue = _issue_from_file(issue_file, 0) if issue_file else None
    listing = Workspace(repo, cfg.workspace).list_files(".", max_entries=300)
    typer.echo(estimate_run(cfg, the_issue, listing).to_text())


@app.command()
def spend(
    repo: Path = RepoOpt,
    config: Optional[Path] = ConfigOpt,
    day: Optional[str] = typer.Option(None, help="UTC day YYYY-MM-DD (default: today)."),
) -> None:
    """Show today's spend (or a given day's) from the local ledger."""
    cfg = _load(repo, config)
    store = SpendStore(cfg.budget.db_path)
    b = cfg.budget
    rows = store.day_breakdown(day)
    for issue_key, stage, pin, pout, cost in rows:
        typer.echo(f"{issue_key:<40} {stage:<10} in={pin:<8} out={pout:<8} {cost:.4f} {b.currency}")
    total = store.day_total(day)
    typer.echo(f"Total: {total:.4f} / {b.max_per_day:.2f} {b.currency} ({b.max_per_day - total:.4f} left)")


@app.command()
def validate(repo: Path = RepoOpt, config: Optional[Path] = ConfigOpt) -> None:
    """Validate factory.yaml and show the model used by each stage."""
    cfg = _load(repo, config)
    for stage in ("planner", "coder", "reviewer"):
        typer.echo(f"{stage:<9} {cfg.model_for(stage)}")
    typer.echo(f"reviewers: {', '.join(r.name or r.type for r in cfg.reviewers)}")
    rv = cfg.review
    typer.echo(f"review:    {rv.mode}" + (f" (up to {rv.max_fix_rounds} fix rounds)" if rv.mode == "fix" else ""))
    typer.echo(f"context:   last {cfg.context.keep_last_turns} tool turns verbatim, "
               f"tool results capped at {cfg.context.max_tool_result_chars} chars")
    sbx = cfg.sandbox
    typer.echo(f"sandbox:   {sbx.mode}" + (f" ({sbx.image}, network={sbx.network}, cpus={sbx.cpus}, "
                                            f"memory={sbx.memory})" if sbx.mode == "docker" else ""))
    h = cfg.harness
    from .harness.instructions import discover_skills

    root = Path(repo).resolve()
    found = [f for f in h.instructions if (root / f).is_file()]
    skills = discover_skills(root / h.skills_dir) if h.skills_dir else {}
    modes = ", ".join(f"{p}={h.mode_for(p)}" for p in ("planner", "coder", "reviewer", "agent"))
    typer.echo(f"harness:   modes {modes}")
    typer.echo(f"           instructions: {', '.join(found) or 'none found'}; skills: {len(skills)}; "
               f"custom tools: {len(h.tools)}; hooks: "
               f"{sum(len(getattr(h.hooks, e)) for e in ('pre_tool', 'post_tool', 'on_stop', 'on_budget_warning'))}")
    typer.echo(f"           subagents: max_depth={h.subagents.max_depth} for {', '.join(h.subagents.enabled_for) or '-'}; "
               f"trace: {h.trace_dir if h.trace else 'off'}")
    if sbx.mode == "docker":
        try:
            check_sandbox(sbx)
        except SandboxUnavailable as e:
            typer.secho(f"sandbox error: {e}", fg="red", err=True)
            raise typer.Exit(2)
    typer.secho("OK", fg="green")


# ------------------------------------------------------------------ harness
ModeOpt = typer.Option(None, "--mode", help="Permission mode: ask | auto | readonly "
                       "(default: harness.permissions.agent.mode, else ask).")
ModelOpt = typer.Option(None, "--model", "-m", help="Any LiteLLM model string (default: harness.agent.model).")
ReplayOpt = typer.Option(None, "--replay", help="Replay the model responses of a trace (run id or .jsonl) "
                         "instead of calling a model.")


def _load_optional(repo: Path, config: Optional[Path]) -> FactoryConfig:
    """factory.yaml if present (or --config), defaults otherwise: the harness needs no config."""
    path = find_config(repo, config)
    if config or path.is_file():
        return _load(repo, config)
    return parse_config({})


def _check_mode(mode: Optional[str]) -> None:
    if mode is not None and mode not in ("ask", "auto", "readonly"):
        typer.secho(f"invalid --mode {mode!r}: use ask, auto or readonly", fg="red", err=True)
        raise typer.Exit(2)


def _runtime(repo: Path, cfg: FactoryConfig, replay: Optional[str], run_id: Optional[str] = None):
    from .harness import ReplayBackend, Runtime
    from .harness.trace import resolve_trace

    backend, store = None, None
    if replay:
        try:
            path = resolve_trace(repo, cfg.harness.trace_dir, replay)
        except FileNotFoundError as e:
            typer.secho(str(e), fg="red", err=True)
            raise typer.Exit(2)
        backend = ReplayBackend.from_file(path, strict_model=False)
        store = SpendStore(":memory:")  # a replay spends nothing: keep it out of the real ledger
    try:
        return Runtime.for_repo(repo, config=cfg, backend=backend, store=store, run_id=run_id)
    except ConfigError as e:
        typer.secho(f"config error: {e}", fg="red", err=True)
        raise typer.Exit(2)


def _summary(rt, res) -> str:
    cur = rt.config.budget.currency
    trace = f"; trace: {rt.tracer.path}" if rt.tracer.path else ""
    return (f"[{res.reason}] {res.iterations} model call(s), {res.tool_calls} tool call(s), "
            f"{len(res.denials)} denied, cost {res.cost:.4f} {cur}; run {rt.run_id}{trace}")


@app.command()
def agent(
    task: str = typer.Argument(..., help="What the agent should do."),
    repo: Path = RepoOpt,
    config: Optional[Path] = ConfigOpt,
    model: Optional[str] = ModelOpt,
    mode: Optional[str] = ModeOpt,
    max_iterations: Optional[int] = typer.Option(None, help="Max model calls (default: harness.agent)."),
    replay: Optional[str] = ReplayOpt,
    run_id: Optional[str] = typer.Option(None, help="Run id (names the trace file)."),
) -> None:
    """Run the harness agent once on a task in a repository (no issue or PR needed)."""
    from .harness import ReplayError
    from .llm import UnknownPriceError

    _check_mode(mode)
    cfg = _load_optional(repo, config)
    rt = _runtime(repo, cfg, replay, run_id)
    ag = rt.agent("agent", model=model, mode=mode, max_iterations=max_iterations)
    rt.tracer.event("run_start", kind="agent", task=task, model=ag.model, mode=ag.policy.mode,
                    replay_of=replay or None)
    try:
        res = ag.run(task)
    except (BudgetExceeded, UnknownPriceError, ReplayError) as e:
        rt.tracer.event("run_end", status="error", error=str(e))
        rt.close()
        typer.secho(("replay error: " if isinstance(e, ReplayError) else "") + str(e), fg="red", err=True)
        raise typer.Exit(1)
    rt.tracer.event("run_end", status=res.reason, cost=res.cost)
    rt.close()
    typer.echo(res.text)
    typer.echo(_summary(rt, res), err=True)
    raise typer.Exit(0 if res.ok else 1)


CHAT_HELP = "Commands: /exit, /reset (new conversation), /cost (spend so far), /help"


@app.command()
def chat(
    repo: Path = RepoOpt,
    config: Optional[Path] = ConfigOpt,
    model: Optional[str] = ModelOpt,
    mode: Optional[str] = ModeOpt,
    replay: Optional[str] = ReplayOpt,
) -> None:
    """Interactive session with the harness agent in a repository."""
    from .harness import ReplayError
    from .llm import UnknownPriceError

    _check_mode(mode)
    cfg = _load_optional(repo, config)
    rt = _runtime(repo, cfg, replay)
    ag = rt.agent("agent", model=model, mode=mode)
    session = ag.session()
    rt.tracer.event("run_start", kind="chat", model=ag.model, mode=ag.policy.mode)
    typer.echo(f"{NAME} chat · model {ag.model} · mode {ag.policy.mode} · repo {rt.workspace.root}")
    typer.echo(CHAT_HELP)
    cost = 0.0
    while True:
        try:
            line = input("you> ")
        except (EOFError, KeyboardInterrupt):
            typer.echo("")
            break
        cmd = line.strip()
        if not cmd:
            continue
        if cmd in ("/exit", "/quit"):
            break
        if cmd == "/help":
            typer.echo(CHAT_HELP)
            continue
        if cmd == "/reset":
            session = ag.session()
            typer.echo("(new conversation)")
            continue
        if cmd == "/cost":
            typer.echo(f"spent {cost:.4f} {cfg.budget.currency} in this chat")
            continue
        try:
            res = session.send(line)
        except (BudgetExceeded, UnknownPriceError, ReplayError) as e:
            typer.secho(("replay error: " if isinstance(e, ReplayError) else "") + str(e), fg="red", err=True)
            break
        cost += res.cost
        typer.echo(f"agent> {res.text}")
    rt.tracer.event("run_end", status="closed", cost=cost)
    rt.close()
    if rt.tracer.path:
        typer.echo(f"trace: {rt.tracer.path}", err=True)


@trace_app.command("show")
def trace_show(
    run_id: str = typer.Argument(..., help="Run id (or a path to a .jsonl trace)."),
    repo: Path = RepoOpt,
    config: Optional[Path] = ConfigOpt,
    raw: bool = typer.Option(False, "--json", help="Print the raw JSONL events."),
    full: bool = typer.Option(False, "--full", help="Do not shorten texts."),
) -> None:
    """Show a run's trace as a timeline."""
    from .harness.trace import format_trace, read_trace, resolve_trace

    cfg = _load_optional(repo, config)
    try:
        path = resolve_trace(repo, cfg.harness.trace_dir, run_id)
    except FileNotFoundError as e:
        typer.secho(str(e), fg="red", err=True)
        raise typer.Exit(2)
    if raw:
        typer.echo(path.read_text(encoding="utf-8"), nl=False)
        return
    typer.echo(format_trace(read_trace(path), full=full))


@trace_app.command("list")
def trace_list(repo: Path = RepoOpt, config: Optional[Path] = ConfigOpt) -> None:
    """List the traces of a repository, oldest first."""
    from .harness.trace import list_traces, read_trace

    cfg = _load_optional(repo, config)
    for p in list_traces(repo, cfg.harness.trace_dir):
        ev = read_trace(p)
        start = next((e for e in ev if e.get("type") == "run_start"), {})
        end = next((e for e in reversed(ev) if e.get("type") == "run_end"), {})
        what = start.get("task") or start.get("title") or ""
        typer.echo(f"{p.stem:<28} {start.get('kind', '?'):<8} {end.get('status', '?'):<16} "
                   f"{(end.get('cost') or 0):.4f}  {what[:60]}")


@trace_app.command("replay")
def trace_replay(
    run_id: str = typer.Argument(..., help="Run id of a `mergemill agent` trace (or a path to it)."),
    repo: Path = RepoOpt,
    config: Optional[Path] = ConfigOpt,
    mode: Optional[str] = typer.Option(None, "--mode", help="Override the recorded permission mode."),
) -> None:
    """Re-run a `mergemill agent` trace without calling a model, and report where it diverges.

    Tools run for real against the repository, so replay on the same repository state
    as the original run (e.g. a clean checkout of the same commit).
    """
    from .harness import ReplayBackend, ReplayError, Runtime, compare_traces, read_trace
    from .harness.trace import resolve_trace

    _check_mode(mode)
    cfg = _load_optional(repo, config)
    try:
        path = resolve_trace(repo, cfg.harness.trace_dir, run_id)
    except FileNotFoundError as e:
        typer.secho(str(e), fg="red", err=True)
        raise typer.Exit(2)
    events = read_trace(path)
    start = next((e for e in events if e.get("type") == "run_start"), {})
    root = next((e for e in events if e.get("type") == "agent_start" and e.get("depth") == 0), None)
    if start.get("kind") != "agent" or root is None:
        typer.secho("only `mergemill agent` traces can be replayed from the CLI; replay pipeline traces from "
                    "Python with Pipeline(..., backend=ReplayBackend.from_file(path))", fg="red", err=True)
        raise typer.Exit(2)
    new_id = f"{path.stem}-replay-{uuid.uuid4().hex[:4]}"
    rt = Runtime.for_repo(repo, config=cfg, backend=ReplayBackend(events), store=SpendStore(":memory:"),
                          run_id=new_id)
    ag = rt.agent("agent", model=root["model"], mode=mode or root.get("mode"))
    rt.tracer.event("run_start", kind="agent", task=root["task"], model=ag.model, mode=ag.policy.mode,
                    replay_of=path.stem)
    try:
        res = ag.run(root["task"])
    except ReplayError as e:
        rt.close()
        typer.secho(f"replay diverged: {e}", fg="red", err=True)
        raise typer.Exit(1)
    rt.tracer.event("run_end", status=res.reason, cost=res.cost)
    rt.close()
    diffs = compare_traces(events, read_trace(rt.tracer.path)) if rt.tracer.path else []
    typer.echo(res.text)
    if diffs:
        typer.secho(f"replay differs from {path.stem} in {len(diffs)} place(s):", fg="yellow", err=True)
        for d in diffs[:20]:
            typer.echo(f"  {d}", err=True)
        raise typer.Exit(1)
    typer.secho(f"replay identical to {path.stem} (new trace: {new_id})", fg="green", err=True)


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(f"{NAME} {__version__}")


if __name__ == "__main__":
    app()
