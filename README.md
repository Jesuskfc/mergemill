# mergemill

**Label a GitHub issue. Get a reviewed draft pull request, and a receipt for what it cost.**

mergemill is a self-hosted software factory: a chain of agents plans the change, writes it, runs
your tests and puts it through an adversarial review before a human ever looks at it. It runs on
your machine or your CI runner, with any LLM, under spend caps it cannot exceed.

![A real mergemill run, sped up: issue in, reviewed draft PR out](docs/demo.gif)

<sub>The GIF is a real run, sped up 3x. Its result is [this draft pull request](https://github.com/Jesuskfc/mergemill-playground/pull/2) in the playground repo.</sub>

```
$ mergemill run --repo . --issue 7
planner   anthropic/claude-haiku-5-5     plan written
coder     anthropic/claude-sonnet-5-5    2 files changed
tester    python -m pytest -q            passed
reviewer  anthropic/claude-opus-5-5      approved, 2 non-blocking findings
reviewer  falsify                        approved
polish    coder fixed the 2 findings, tests pass, both reviewers approved again
PR        draft opened                   total 0.28 EUR (cap 1.50)
```

Condensed from a real run on a small issue ("Add `is_palindrome(text)`"). The pull request body
carries the plan, the test results, every review round and this table:

| Stage | Model | Calls | Cost (EUR) |
|---|---|---:|---:|
| planner | claude-haiku-5-5 | 2 | 0.0078 |
| coder | claude-sonnet-5-5 | 7 | 0.0861 |
| reviewer | claude-opus-5-5 | 4 | 0.1203 |
| reviewer:falsify | claude-sonnet-5-5 | 14 | 0.0664 |
| **total** | | | **0.2806** |

## Why it is different

- **It cannot overspend.** Every model call is checked against a cap per run, per issue and per
  day *before* it is sent, reviewers included. `mergemill estimate` prices a run without calling a
  model. When a cap is hit the run stops cleanly and says so on the issue.
- **The review tries to prove itself wrong.** The built-in reviewer, [falsify](docs/falsify.md),
  finds candidate bugs from the diff, then a second model reads the whole file and tries to refute
  each one. Only what survives reaches you. A review that could not fully run blocks instead of
  passing: "could not check" is never "clean".
- **Proofs, not opinions, where you have them.** `mergemill-falsify verify` is a free,
  deterministic gate: Lean proofs and property tests must pass, with no `sorry`, no new
  `axiom` and no edits to the spec the agent was asked to meet. See [docs/verify.md](docs/verify.md).
- **Any model, your infrastructure.** Anthropic, OpenAI, Gemini, or a local model through Ollama
  or vLLM, a different one per stage if you like. Your code goes to the provider you choose and
  nowhere else. No account, no SaaS.
- **It is built on a harness you can use directly.** Tools, permissions, hooks, skills, subagents
  and replayable traces, for any model: `mergemill agent "explain the auth flow" --mode readonly`.
- **You stay in charge.** Pull requests are drafts, agents cannot touch CI config or the files that
  steer them, and everything a run did is in a trace you can replay.

Status: **v0.5, early.** Covered by offline tests, and run end to end on real GitHub issues (issue to reviewed draft PR, a few cents to under one euro each) with Anthropic models. Other providers go through the same LiteLLM path but have only been exercised with fake backends so far, and the Docker sandbox only with a mocked docker binary. See [SECURITY.md](SECURITY.md) before pointing it at a repository you care about.

## Quickstart

```bash
pip install mergemill             # Python 3.11+
cd /path/to/your/repo
curl -fsSLo factory.yaml https://raw.githubusercontent.com/Jesuskfc/mergemill/main/factory.example.yaml   # then edit it
export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY, GEMINI_API_KEY, nothing for Ollama
export GITHUB_TOKEN=...             # needs contents, pull-requests and issues write access

mergemill validate                     # check the config, show the model per stage
mergemill estimate                     # how much will one run cost?
mergemill run --issue 42 --dry-run     # estimate for this specific issue
mergemill run --issue 42               # plan -> code -> test -> review -> PR
mergemill spend                        # what did we spend today?
mergemill agent "Explain the build" --mode readonly   # the harness on its own: no issue, no PR
```

Offline / local issue (no GitHub needed): `mergemill run --issue 1 --issue-file issue.md --no-publish`
runs the full pipeline and commits to a local branch.

To run it from GitHub Actions, copy [`docs/examples/mergemill-action.yml`](docs/examples/mergemill-action.yml) to `.github/workflows/mergemill.yml` in your repository
and add your model provider key as a secret. Labelling an issue `mergemill` starts a run.

## The harness

Every agent in mergemill runs on one runtime, `mergemill.harness`: what Claude Code is to Claude, but for
any model LiteLLM supports (Anthropic, OpenAI, Gemini, Mistral, Ollama, vLLM...). The factory's
planner, coder and reviewer are just three configurations of it, and you can use it on its own,
from Python or from the command line, with no issue and no PR.

Why it matters:

- **One runtime for any model.** One tool-calling loop, one provider-agnostic tool schema, the same
  behaviour whether the model is Claude, GPT, Gemini or a local Qwen. It copes with what models
  actually do: malformed arguments, unknown tools, empty replies, tool calls written as JSON in the
  text. Unsupported sampling params are dropped. Spend goes through the same `BudgetGuard` and
  context compaction as the factory.
- **A tool registry.** Each tool is declared once: name, JSON schema, handler and side-effect class
  (`read`, `write`, `exec`, `network`). Built-ins cover listing, reading (with line ranges), searching,
  writing and patching files, and running commands. You can add your own with a Python decorator or
  as a command in `factory.yaml`.
- **Permissions.** For each agent you can allow or deny tools and side-effect classes, narrow the
  workspace path policy and the command allowlist, and pick a mode: `auto` (unattended, for the
  factory), `ask` (the CLI asks y/n before any write or exec) or `readonly`. A denied call goes back
  to the model as a tool error, and is also logged and traced.
- **Hooks.** `pre_tool`, `post_tool`, `on_stop` and `on_budget_warning`, written as Python callables or
  shell commands. A shell hook gets the event as JSON on stdin. If a `pre_tool` hook exits non-zero,
  the call is blocked and its stderr is the reason the model sees.
- **Project instructions and skills.** `AGENTS.md` (and `MERGEMILL.md`) at the repo root go into the
  system prompt. Skills in `skills/` are markdown files with front matter. Only their names and
  descriptions go into the prompt, and the agent reads a skill's body with `load_skill` when it needs it.
- **Subagents.** `spawn_agent` runs a child agent with its own model, a subset of the parent's tools,
  a fresh context and its own budget slice, and returns only the child's final answer. The depth is
  limited.
- **Traces and replay.** Every run writes `.mergemill/traces/<run_id>.jsonl`: messages, tool calls,
  results, tokens, cost, timings and permission decisions. `mergemill trace show` prints it as a
  timeline, and a replay backend re-runs it deterministically without calling a model (the test
  suite and `mergemill trace replay` use it).

```python
from mergemill.harness import Runtime

rt = Runtime.for_repo(".")                       # reads factory.yaml if present; ledger, trace, AGENTS.md, skills

@rt.registry.tool(side_effect="read")            # a custom tool: schema from the signature
def open_issues(label: str) -> str:
    """List open issues with a label."""
    return "..."

agent = rt.agent("agent", model="ollama/qwen2.5-coder:32b", mode="readonly")
result = agent.run("Where do we retry failed HTTP calls, and is it tested?")
print(result.text, result.reason, result.cost)   # final answer, why it stopped, spend in your currency
```

```bash
mergemill agent "Rename get_user to fetch_user everywhere" --repo . --model openai/gpt-4o --mode ask
mergemill agent "Summarise the auth flow" --repo . --mode readonly
mergemill chat --repo .                              # interactive; /cost, /reset, /exit
mergemill trace show <run_id> --repo .               # what happened, call by call
mergemill trace replay <run_id> --repo .             # re-run without a model, report divergence
```

## How it compares

mergemill doesn't try to be a better agent than Claude Code, Copilot's coding agent or Devin. It's
the **factory around** the agent, built for people who want control:

1. **Any model, per stage.** Uses [LiteLLM](https://github.com/BerriAI/litellm), so it works with
   Anthropic, OpenAI, Gemini, Mistral, local models through Ollama or vLLM, and the rest. Each stage
   can use a different model: a cheap one plans, a strong one codes, and a model from a different
   family reviews (so the reviewer is less likely to share the coder's blind spots).
2. **Self-hosted.** Runs on your server or your own GitHub Actions runner. Your code only leaves your
   infrastructure to reach the model provider you chose, and with a local model it doesn't leave at all.
3. **Spend control built in.** Caps per run, per issue and per day, in your currency. Every
   call's tokens and cost are logged per stage in a local SQLite ledger. Before each call, mergemill
   checks the call's worst-case cost against every cap and stops if any would be crossed.
   `--dry-run` / `mergemill estimate` gives expected and worst-case cost before you spend anything.
4. **Pipeline as code.** One `factory.yaml` declares the stages, the model for each stage, the budgets,
   the test commands, which files the agent may write, and which commands it may run.

## factory.yaml

```yaml
version: 1
models:
  default: anthropic/claude-sonnet-4-5
stages:
  planner:  { model: openai/gpt-4o-mini, max_iterations: 6 }
  coder:    { max_iterations: 30, max_output_tokens: 4000 }     # uses models.default
  tester:   { max_retries: 2 }                                  # failing output goes back to the coder
  reviewer: { model: gemini/gemini-2.5-pro }
review:
  mode: fix                                                     # block | fix: findings go back to the coder
  max_fix_rounds: 2
reviewers:
  - type: llm                                                   # adversarial LLM reviewer
  - type: command                                               # any tool that writes SARIF
    name: falsify
    command: "falsify review --repo {repo} --diff {diff} --sarif {sarif}"
    block_on: error
budget:
  currency: EUR
  usd_to_currency: 0.92
  max_per_run: 1.50
  max_per_issue: 4.00
  max_per_day: 15.00
pricing:                                                        # manual prices override LiteLLM's table
  ollama/qwen2.5-coder:32b: { input_per_mtok: 0, output_per_mtok: 0 }
tests:
  commands: ["pytest -q", "ruff check ."]
workspace:
  allow_write: ["src/**", "tests/**"]
  deny: [".git/**", ".github/**", "**/.env", "factory.yaml"]
  commands: ["pytest", "ruff check"]                            # what the agent itself may run
context:
  keep_last_turns: 6                                            # older tool results become one-line summaries
  max_tool_result_chars: 8000
sandbox:
  mode: docker                                                  # host (default) | docker
  image: python:3.12-slim
  network: none
harness:                                                        # optional: the agent runtime
  permissions:
    coder: { mode: auto, deny_effects: [network] }
    agent: { mode: ask }                                        # mergemill agent / mergemill chat
  hooks:
    pre_tool: [{ command: "python scripts/guard.py", tools: [write_file, replace_in_file] }]
  subagents: { max_depth: 1, enabled_for: [agent], models: [openai/gpt-4o-mini] }
  tools:
    - { name: lint, description: "Lint a path", command: "ruff check {path}",
        parameters: { path: { type: string } }, side_effect: exec, path_args: [path] }
```

For a Python project with test dependencies, see [Run the playground with Docker](docs/docker-playground.md).

See [`factory.example.yaml`](factory.example.yaml) for every option with comments.

## Architecture

```
 GitHub issue (label "mergemill")      factory.yaml            mergemill agent "<task>" / mergemill chat / Python
        |                                |                                  |
        v                                v                                  |
 +--------------+   +------------------------------------------------+     |
 | github.py    |   | pipeline.py                                    |     |
 | REST: issue, |-->|  planner --plan--> coder <--failures-- tester  |     |
 | PR, comments |   |                     |   ^       (tests.commands,    |
 | git: branch, |<--|                     v   | fix   host or docker)     |
 | commit, push |   |                 reviewers (LLM + SARIF commands)   |     |
 +--------------+   +------------------------------------------------+     |
        ^                 | planner / coder / reviewer are profiles        |
   PR + summary           v of harness agents (model, tools, mode)         v
   or issue      +--------------------------------------------------------------------+
   comment       | harness/  (Runtime builds Agents from factory.yaml)                |
                 |                                                                    |
                 |  Agent loop: compact history -> model call -> for each tool call:  |
                 |    validate args -> PermissionPolicy -> pre_tool hooks -> ask(y/n) |
                 |    -> tool -> post_tool hooks -> capped result back to the model   |
                 |                                                                    |
                 |  ToolRegistry       PermissionPolicy        Hooks                  |
                 |  built-ins + Python auto | ask | readonly   pre/post_tool, on_stop,|
                 |  + command tools    tools, effects, paths,  on_budget_warning      |
                 |  (read/write/       commands                (Python or shell+JSON) |
                 |   exec/network)                                                    |
                 |  AGENTS.md, skills/ (load_skill)    spawn_agent: child Agent,      |
                 |                                     tool subset, budget slice      |
                 |  Tracer -> .mergemill/traces/<run>.jsonl     ReplayBackend (no model) |
                 +--------------------------------------------------------------------+
                        |  every model call                     |  every tool call
                        v                                       v
              +--------------------+                 +----------------------+
              | llm.py (LiteLLM)   |                 | tools.py Workspace   |
              | any provider,      |                 | repo-root jail,      |
              | tokens + cost/call |                 | allow/deny globs,    |
              +---------+----------+                 | command allowlist,   |
                        |                            | sandbox.py (docker)  |
                        v                            +----------------------+
              +-----------------------+
              | budget.py BudgetGuard |
              | run/issue/day caps,   |
              | subagent slices,      |
              | SQLite ledger         |
              +-----------------------+
```

**Safety properties**

- Every file path is resolved against the repository root. Anything outside it is rejected,
  including paths that escape through `..`, absolute paths and symlinks. Reads honour `deny`, and
  writes must also match `allow_write`.
- Agent commands run without a shell, only if they match an allowlisted argv prefix, and with a
  timeout. Variables that look like credentials (`*TOKEN*`, `*API_KEY*`, ...) are removed from
  their environment.
- With `sandbox.mode: docker`, agent and test commands run in a throwaway container with no network
  (by default), CPU/memory/PID limits, all capabilities dropped and only the repo mounted. No host
  environment variable is forwarded, and `sandbox.env` rejects anything that looks like a credential.
- `search_code` never reads denied paths, and skips symlinks that point outside the workspace or into denied files.
- Rejected tool calls (path or command policy, permission mode, the user saying no in `ask` mode, a
  blocking `pre_tool` hook) are returned to the model as errors so it can recover. They are logged,
  traced and listed in the summary.
- Factory stages run unattended in `auto` mode, but planner and reviewer are `readonly`: they are only
  offered read tools, and the policy refuses anything else even if a model asks for it.
- A subagent inherits its parent's permission policy, can only get a subset of its parent's tools, and
  cannot spend more than its budget slice. Every cap above the slice (run, issue, day) still applies.
- `pre_tool` hooks fail closed: a hook that crashes or times out blocks the call.
- Traces live in `.mergemill/` (with a `*` `.gitignore` in the trace dir). Agents can never read or write that directory.
- Reviewers fail closed: unparsable output, a crash or a missing SARIF file all count as a block.
- Only files written through the agent's tools are committed. Caches and build output are never committed.
- PRs are opened as drafts by default. mergemill never merges.

### Plugging in an external reviewer

`Reviewer` is a small protocol (`review(ctx) -> ReviewResult`). `ExternalCommandReviewer` runs any
command, passes it the repo path, a unified diff and the base branch, and gates on the
[SARIF 2.1.0](https://sarifweb.azurewebsites.net/) file it writes. This adapter is how deterministic
linters, security scanners, or multi-agent review systems such as *falsify* plug into the factory.

## Development

```bash
pip install -e '.[dev]'
pytest -q
```

The test suite uses a scripted fake LLM backend, the trace replay backend and temporary git
repositories, so it needs no network access and no API keys. It covers the full pipeline (happy path,
test retries, reviewer block, review-and-fix rounds, external SARIF reviewer, budget stops, workspace
escapes), history compaction, `search_code` confinement and the estimate. For the harness it covers
the tool registry and schemas, the permission modes (including `ask` with mocked input), shell and
Python hooks, `AGENTS.md`, on-demand skills, subagents with budget slices and the depth limit,
deterministic trace replay (agent and pipeline), and the `agent`, `chat` and `trace` commands.
GitHub and Docker are mocked.

## Roadmap

- **Team web panel**: runs, costs and budgets per repo and team; approve or re-run from the UI.
- **Queues and workers**: run many issues in parallel with per-team budgets and priorities.
- **More providers and modes**: prompt caching, per-provider rate limits, routing and fallback between models.
- **Harness**: MCP servers as tool sources, streaming output in `mergemill chat`, parallel subagents,
  and native tool-call support detection with a prompt-based fallback for models without function calling.
- **First real-world runs**: benchmark the pipeline on real issues and tune the default budgets,
  iterations and fix rounds from measured costs.
- **Smarter context**: a repository map (symbols per file) on top of `search_code`, and diff-aware
  trimming of what the reviewer sees. (Turn compaction and code search shipped in 0.2.)
- **Stronger sandboxing**: rootless Docker / Podman, gVisor or Firecracker runtimes, and dependency
  caches for the container. (The optional Docker sandbox shipped in 0.2.)
- **Optional formal verification** stage, for example property-based tests, type checkers or SMT-backed contracts, wired in as reviewers.
- **Hosted paid version (open core)**: the factory stays Apache-2.0. A hosted control plane adds SSO, audit logs and managed runners.

Release notes are in [CHANGELOG.md](CHANGELOG.md).

## License

[Apache-2.0](LICENSE)
