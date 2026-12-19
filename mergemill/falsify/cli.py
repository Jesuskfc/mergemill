from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .config import Config
from .diff import collect_units
from .graph import review
from .report import should_fail, to_markdown, to_sarif
from .router import route

BANNER = r"""
   __      _     _  __
  / _|__ _| |___(_)/ _|_  _
 |  _/ _` | (_-<| |  _| || |
 |_| \__,_|_/__/|_|_|  \_, |
   adversarial review  |__/
"""


def _cmd_explain(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    units = collect_units(
        args.base, args.head, ignore_globs=cfg.ignore_globs,
        max_files=cfg.budget.max_files,
    )
    plan = route(units, cfg)

    print(BANNER)
    print(f"range      {args.base}...{args.head}")
    print(f"files      {len(units)}")
    print(f"churn      {sum(u.churn for u in units)} lines")
    print(f"depth      {plan.depth.value}   ({plan.reason})")
    print(f"lenses     {', '.join(plan.lenses) or '-'}")
    print()
    print("graph")
    print("  gates ────────────┐            (free, deterministic)")
    print("  router ───────────┤            (free, code)")
    print(f"                    ├─> {len(units)} file node(s) x {len(plan.lenses)} lens  "
          f"[{cfg.models.finder}]")
    print(f"                    │     └─> falsifier per finding        [{cfg.models.falsifier}]")
    print("                    │            (streams, no barrier)")
    print(f"                    └─────> synthesize  [BARRIER]          [{cfg.models.synth}]")
    print()
    for u in units[:20]:
        print(f"  {u.churn:>5} lines  {u.language:<11} {u.path}")
    if len(units) > 20:
        print(f"  ... {len(units) - 20} more")
    print("\nmodels (LiteLLM)")
    from .pricing import node_models, resolve

    for role, model in node_models(cfg).items():
        ps = resolve(model, cfg)
        price = (
            f"${ps.input_per_mtok:g} in / ${ps.output_per_mtok:g} out per Mtok ({ps.source})"
            if ps.source != "unknown" else "PRICE UNKNOWN"
        )
        label = model + (" +params" if cfg.models.params.get(role) else "")
        print(f"  {role:<10} {label:<36} {price}")
    print(f"\nbudget cap ${cfg.budget.max_usd:.2f} · concurrency {cfg.budget.concurrency}")
    return 0


def _warn_missing_credentials(cfg: Config) -> None:
    """Best-effort, offline hint about missing provider env vars. Never fatal:
    local servers (Ollama, vLLM) often need no key, and params may carry one."""
    from .pricing import litellm, node_models

    for role, model in node_models(cfg).items():
        params = cfg.models.params_for(role)
        if "api_key" in params or "api_base" in params:
            continue
        try:
            env = litellm.validate_environment(model)
        except Exception:
            continue
        if not env.get("keys_in_environment", True):
            missing = " or ".join(env.get("missing_keys") or [])
            print(f"warning: {role} model {model!r} may need {missing}", file=sys.stderr)


def _cmd_review(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    if args.max_usd:
        cfg.budget.max_usd = args.max_usd

    from .pricing import UnknownPriceError, check_prices

    try:
        check_prices(cfg, warn=lambda m: print(m, file=sys.stderr))
    except UnknownPriceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _warn_missing_credentials(cfg)

    units = collect_units(
        args.base, args.head, ignore_globs=cfg.ignore_globs,
        max_files=cfg.budget.max_files,
    )
    if not units:
        print("nothing to review")
        return 0

    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr)

    result = asyncio.run(review(units, cfg, on_event=log))

    md = to_markdown(result, cfg)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "review.md").write_text(md, encoding="utf-8")
    (outdir / "review.sarif").write_text(to_sarif(result, cfg), encoding="utf-8")

    print(md)

    if not result.complete and cfg.fail_on_incomplete:
        # Exit 3 regardless of --fail-on-findings: "could not review" is not "clean".
        print(f"error: review incomplete ({len(result.incidents)} incident(s)); see report",
              file=sys.stderr)
        return 3
    if args.fail_on_findings and should_fail(result, cfg):
        return 1
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from .verify import to_markdown as v_md
    from .verify import to_sarif as v_sarif
    from .verify import verify

    try:
        cfg = Config.load(args.config)
        units = collect_units(args.base, args.head, ignore_globs=cfg.ignore_globs,
                              max_files=10_000)
    except (RuntimeError, ValueError, OSError) as exc:  # bad config or bad git range
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.properties:
        cfg.verify.properties_command = args.properties.split()
    res = verify(units, cfg.verify, repo=".")

    md = v_md(res)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "verify.md").write_text(md, encoding="utf-8")
    (outdir / "verify.sarif").write_text(v_sarif(res), encoding="utf-8")
    if args.sarif_name:
        (outdir / args.sarif_name).write_text(v_sarif(res), encoding="utf-8")
    print(md)
    if not res.complete:
        return 3
    return 0 if res.verified else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mergemill-falsify", description="Adversarial code review as a graph.")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name, fn in (("review", _cmd_review), ("explain", _cmd_explain)):
        sp = sub.add_parser(name)
        sp.add_argument("--base", default="origin/main")
        sp.add_argument("--head", default="HEAD",
                        help="commit to review, or WORKTREE for uncommitted changes")
        sp.add_argument("--config", default=None)
        sp.set_defaults(fn=fn)
        if name == "review":
            sp.add_argument("--out", default=".falsify")
            sp.add_argument("--max-usd", type=float, default=None)
            sp.add_argument("--fail-on-findings", action="store_true")
            sp.add_argument("--quiet", action="store_true")

    vp = sub.add_parser("verify", help="deterministic proof gate: spec lock, no escape hatches, "
                                       "Lean / property checks must pass. Costs nothing.")
    vp.add_argument("--base", default="origin/main")
    vp.add_argument("--head", default="HEAD",
                    help="commit to verify, or WORKTREE for uncommitted changes")
    vp.add_argument("--config", default=None)
    vp.add_argument("--out", default=".falsify")
    vp.add_argument("--properties", default=None,
                    help="property-test command, overrides [verify] properties_command")
    vp.add_argument("--sarif-name", default=None,
                    help="also write the SARIF under this name (e.g. review.sarif for mergemill)")
    vp.set_defaults(fn=_cmd_verify)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
