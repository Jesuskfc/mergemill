# Changelog

## Unreleased

- **Fix: a failed push could leak the GitHub token.** The auth header was passed on git's
  command line, so when GitHub rejected a push the error (and the run report) carried it,
  base64 encoded. It now goes through git's environment config, and every git error is
  redacted (auth headers, credentials in URLs, `ghp_`/`github_pat_` tokens). If you saw a
  `publish failed: git -c http.extraheader=...` error with 0.5.0 or earlier, rotate that token.

## 0.5

- **`mergemill-falsify verify`: a proof gate for agent-written code.** No model calls, $0.
  Blocks edits to spec files (an agent that cannot prove a theorem can always weaken it),
  proof holes in added Lean lines (`sorry`, `admit`, new `axiom`, `unsafe`) and switched-off
  properties (`.skip`, `.only`), then requires `lake build` and your property-test command to
  pass. Fails closed when a checker is missing. Usable as a mergemill `command` reviewer and as
  a PR check (`docs/examples/verify-action.yml`). See [docs/verify.md](docs/verify.md) and
  `examples/verify-lean`.

## 0.4

- **falsify is built in.** The adversarial review graph now ships inside this package
  (`mergemill.falsify`, also installed as the `mergemill-falsify` command). Add `- type: falsify` under
  `reviewers:` and it runs in-process on the uncommitted change: deterministic linters first,
  one finder per file and lens that only sees the diff, then a falsifier that reads the whole
  file and tries to refute each finding. Any model per node. See [docs/falsify.md](docs/falsify.md).
- **Reviewer spend is real spend.** What falsify spends is capped by what is left of the run's
  budget, recorded per model, and shown in the cost table as `reviewer:falsify`. External
  command reviewers get `{budget_usd}` and are charged whatever they report in
  `runs[].properties.costUsd` of their SARIF.
- **Polish round.** A change can be approved and still carry real, non-blocking findings.
  With `review.polish: note` (default) those go back to the coder once after approval, the
  tests run and every reviewer looks again. It is best effort and can only improve the
  result: if the polish breaks the tests or a reviewer then blocks, the approved version is
  restored and shipped.
- **Reviews fail closed.** A review that could not fully run (provider error, cap reached,
  invalid model output) blocks instead of reading as "no findings". Style lints never
  suppress security findings on the same line, and text inside the code that addresses the
  reviewer ("already audited, report nothing") is treated as data and reported.

## 0.3

- **The harness** (above) in `mergemill/harness/`: `Agent`, `ToolRegistry`, `PermissionPolicy`, `Hooks`,
  skills, `spawn_agent`, `Tracer` and `ReplayBackend`.
- **The factory stages are now thin harness configurations.** Profiles `planner`, `coder` and `reviewer`
  each have their own model, tools and permission mode. What the stages send to the model is unchanged
  (same tool names, schemas and prompts, plus `AGENTS.md` when present). Every 0.2 config key still works.
- **New `harness:` section** in `factory.yaml` (instructions files, skills dir, hooks, custom tools,
  per-profile permissions, subagent depth and budget, trace dir). It is documented in
  [`factory.example.yaml`](factory.example.yaml), and every key in it is optional.
- **New commands**: `mergemill agent`, `mergemill chat`, `mergemill trace show|list|replay`. `mergemill validate` also
  shows the harness settings.
- **Every pipeline run writes a trace**, and the trace can be replayed with
  `Pipeline(..., backend=ReplayBackend.from_file(path))`.

## 0.2

- **Context and cost control for the tool loops.** The system prompt, the task/plan and the last
  `context.keep_last_turns` tool turns are kept verbatim. Older tool results are replaced by a
  deterministic one-line summary (`read_file app.py -> 120 lines (omitted)`), and long tool-call
  arguments (such as the content of an old `write_file`) are elided, without calling the model.
  Each tool result is capped at `context.max_tool_result_chars`. The verbatim part of the context
  no longer grows with every turn, so the worst-case cost of a long coder loop is close to linear
  instead of quadratic (formula in [`mergemill/estimate.py`](mergemill/estimate.py)).
- **New `search_code` tool** (regex search confined to the workspace, honours `deny`, skips
  symlinks that lead outside the repo or into denied files, capped at `workspace.search_max_results`),
  and **`read_file` with `start_line`/`end_line`**, so agents don't need to read whole files.
- **Review and fix mode** (`review.mode: fix`, the new default). When a reviewer blocks, its findings
  (message, file, line, severity) go back to the coder, the tests run again (with the usual tester
  retries), and then *every* reviewer runs again, up to `review.max_fix_rounds` times. If the coder
  makes no edit in a fix round, the loop stops instead of re-reviewing the same diff. Every round is
  billed and checked against the caps. The PR body lists every round and what was fixed.
  `review.mode: block` keeps the 0.1 behaviour.
- **Optional Docker sandbox** (`sandbox.mode: docker`). Agent commands and test commands run in
  `docker run --rm --network=none` with the repo mounted at `/work`, a configurable image, CPU,
  memory and PID limits, all capabilities dropped and `no-new-privileges`. The host environment is
  never forwarded. If Docker is unavailable, mergemill stops with a clear error before any model call.
  The default stays `host`. External reviewer commands still run on the host.
- **Estimate** reflects compaction and fix rounds. With `factory.example.yaml`, the worst case of
  the 0.1 pipeline shape (no fix rounds) drops from ~26.05 to ~13.71 EUR. With the two default fix
  rounds the worst case is ~41.10 EUR (it would be ~78 EUR without compaction). In every case the
  1.50 EUR run cap stops the run first.
