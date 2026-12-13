# falsify

> **falsify now lives inside [mergemill](../README.md).** `pip install mergemill` installs both the
> `mergemill` and `mergemill-falsify` commands; the Python package is `mergemill.falsify`. Inside a factory
> run, use `- type: falsify` under `reviewers:`. Everything below also works standalone
> (CLI, GitHub Action in `docs/examples/falsify-action.yml`, config in `falsify.example.toml`).


**Adversarial code review as a graph, not a chain. Every finding has to survive an attempt to destroy it before it reaches your PR.**

[![MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org)

> **Works with any model.** Every node runs on whatever you point it at through [LiteLLM](https://github.com/BerriAI/litellm): Anthropic, OpenAI, Gemini, or a model on your own GPU via Ollama or vLLM. Mix providers per node — a cheap local finder and a frontier falsifier is a perfectly good graph.

---

## The problem this exists to fix

Every AI reviewer on the market has the same architecture: send the diff to a model, print what comes back. The universal complaint about all of them is the same too — **noise**. Findings that a linter already caught. Findings about code the file guards against three lines up. Findings that are technically true and completely irrelevant. Reviewers learn to scroll past the bot, and once that happens the tool is worth nothing regardless of what it costs.

The root cause is architectural, not a prompting problem. A single-pass reviewer is a chain: one context, one shot, no adversary. It has no mechanism that can ever say *"I looked into this one and it was wrong."*

`falsify` adds that mechanism. It's a graph with a node whose entire job is to disprove the other nodes.

```
  gates (ruff/mypy/eslint/tsc) ──┐         free, deterministic, run first
  router (plain code)  ──────────┤         free, same input → same path
                                 │
                                 ├──> file node × lens node      [finder model]
                                 │         │  clean context per unit
                                 │         └──> falsifier per finding   [falsifier model]
                                 │                 sees the WHOLE file
                                 │                 tries to refute it
                                 │                      │
                                 │                 (streams — no barrier)
                                 │                      ▼
                                 └────────────────> synthesize  [BARRIER] [synth model]
```

## The three ideas

**1. Asymmetric context is what kills false positives.**
The finder sees only the diff — narrow context, which is exactly why it panics about things the surrounding code already handles. The falsifier then reads the **complete file** and tries to prove the finding impossible. It's not a second opinion; it's a prosecutor with better evidence, and it's instructed to prefer refutation when torn. Refuted findings never reach your PR — they land in a collapsed `<details>` block so you can audit what it threw away.

**2. The cheapest verifier is the one that isn't a model.**
`ruff`, `mypy`, `eslint` and `tsc` run first, cost nothing, and can't be argued with. Their output does two jobs: it's reported directly at $0.00, and it **suppresses** agent findings on the same lines. Paying a frontier model to rediscover `F401` is renting your own plumbing.

**3. Model tiering is per node, and it's explicit.**
By default every subagent inherits the model of the session that spawned it — which is how review runs quietly cost 10x what they should. Here it's declared in `falsify.toml`, per node, for any provider: by default Haiku is the cheap tier, Sonnet finds, Opus adjudicates. You can see the whole assignment — and what each model costs — before spending anything with `falsify explain`.

**Falsify with a different model family than the one that wrote the code.** Models from the same family share training data and blind spots; a falsifier from another family is far more likely to catch what the author model confidently got wrong. If Claude wrote it, let GPT or Gemini try to break it (and vice versa).

## Install

```bash
pip install "git+https://github.com/Jesuskfc/mergemill@main"   # installs `mergemill-falsify` too
# then the key(s) for the providers you configure, e.g.
export ANTHROPIC_API_KEY=sk-ant-...      # anthropic/*
export OPENAI_API_KEY=sk-...             # openai/*
export GEMINI_API_KEY=...                # gemini/*
# a local Ollama / vLLM server needs no key
```

## Use

Dry run — shows the graph it *would* build and the price of every node, costs nothing, needs no API key:

```bash
mergemill-falsify explain --base origin/main
```

```
range      origin/main...HEAD
files      2
depth      audit   (high-risk paths: src/auth/session.py; risky tokens: shell=True)
lenses     api-contract, correctness, security

graph
  gates ────────────┐            (free, deterministic)
  router ───────────┤            (free, code)
                    ├─> 2 file node(s) x 3 lens  [anthropic/claude-sonnet-5-5]
                    │     └─> falsifier per finding        [anthropic/claude-opus-5-5]
                    │            (streams, no barrier)
                    └─────> synthesize  [BARRIER]          [anthropic/claude-opus-5-5]

models (LiteLLM)
  router     anthropic/claude-haiku-5-5           $0.1 in / $0.5 out per Mtok (litellm)
  finder     anthropic/claude-sonnet-5-5          $2 in / $10 out per Mtok (litellm)
  falsifier  anthropic/claude-opus-5-5            $4 in / $20 out per Mtok (litellm)
  synth      anthropic/claude-opus-5-5            $4 in / $20 out per Mtok (litellm)

budget cap $2.50 · concurrency 8
```

Then run it:

```bash
mergemill-falsify review --base origin/main --max-usd 1.00 --fail-on-findings
```

Outputs `.falsify/review.md` (for the PR comment) and `.falsify/review.sarif` (for GitHub code scanning, so findings show up inline on the diff). Exit code `1` means at least one confirmed finding at or above `fail_on`; `2` means a configuration error (e.g. a model with no known price).

### Reviewing uncommitted changes: `--head WORKTREE`

`WORKTREE` is a pseudo-head that reviews the working tree against `--base` instead of a commit range — modified files **and** untracked new files, nothing needs to be committed or staged:

```bash
mergemill-falsify review --base main --head WORKTREE
mergemill-falsify explain --base HEAD --head WORKTREE   # "what would it look at right now?"
```

This is what lets an agent (or you, before committing) get a review of work in progress.

## GitHub Action

Copy [`docs/examples/falsify-action.yml`](examples/falsify-action.yml) to `.github/workflows/falsify.yml`, add the API key(s) for the providers in your `falsify.toml` to your repo secrets (`ANTHROPIC_API_KEY` for the defaults), done. It posts a sticky comment and uploads SARIF.

## Inside mergemill

`mergemill` uses falsify as its reviewer: after a build step writes code, the uncommitted result is reviewed before anything is accepted. Any orchestrator can do the same in two ways.

CLI — simplest, and the exit code is the gate:

```bash
mergemill-falsify review --base main --head WORKTREE --max-usd 1.00 --fail-on-findings --quiet --out .falsify
# exit 0: accept · exit 1: confirmed findings in .falsify/review.md / review.sarif · exit 2: config error
```

Python — when you want the structured result instead of files:

```python
import asyncio
from mergemill.falsify import Config, review
from mergemill.falsify.diff import WORKTREE, collect_units

cfg = Config.load("falsify.toml")
units = collect_units("main", WORKTREE, cwd=repo_dir, ignore_globs=cfg.ignore_globs)
result = asyncio.run(review(units, cfg, cwd=repo_dir))
for rf in result.confirmed:
    print(rf.severity.value, rf.finding.anchor, rf.finding.title, rf.finding.suggested_fix)
```

Feed `result.confirmed` (or `review.md`) back to the builder as the fix list; refuted findings never need to reach it. Since mergemill is provider-agnostic too, configure falsify's `falsifier` with a **different model family** than the one mergemill builds with.

## How it decides how hard to look

The router is ordinary Python, not a model call. Same diff → same path, every time, no decision buried inside a model's head:

| condition | depth | what runs |
|---|---|---|
| no reviewable files | `skip` | nothing |
| ≤25 lines, ≤2 files, no risk signal | `quick` | one lens on the cheap tier |
| touches `auth/`, `migrations/`, `*.sql`, CI workflows, dependency manifests | `audit` | every lens + security, forced |
| contains `eval(`, `shell=True`, `dangerouslySetInnerHTML`, `verify=False`, `@ts-ignore`… | `audit` | every lens + security, forced |
| everything else | `standard` | configured lenses, plus any triggered by content |

Lenses are narrow on purpose — `security`, `correctness`, `concurrency`, `api-contract`, `perf`, `tests`. One node hunting one class of bug in one file doesn't get lazy at item 35 of 50, because there is no list of 50.

## Config

Model strings use LiteLLM's `provider/model` format. Any model LiteLLM can call works at any node.

```toml
lenses  = ["security", "correctness", "api-contract"]   # top-level keys go before any [table]
fail_on = "high"

[models]
router    = "anthropic/claude-haiku-5-5"    # cheap tier; also the finder on the quick path
finder    = "anthropic/claude-sonnet-5-5"
falsifier = "anthropic/claude-opus-5-5"
synth     = "anthropic/claude-opus-5-5"

[budget]
max_usd          = 2.50      # hard stop, enforced mid-run, not a suggestion
concurrency      = 8
on_unknown_price = "error"   # or "warn"

[gates]
suppress_agent_overlap = true
```

### Per-node params

Anything under `[models.params.<node>]` is passed straight to `litellm.acompletion` for that node (`api_base`, `api_key`, `api_version`, `extra_headers`, `response_format`, ...). Valid nodes: `router`, `finder`, `falsifier`, `synth`.

### Examples by provider

**OpenAI**

```toml
[models]
router    = "openai/gpt-5-mini"
finder    = "openai/gpt-5"
falsifier = "openai/gpt-5"
synth     = "openai/gpt-5"
```

**Gemini**

```toml
[models]
router    = "gemini/gemini-2.5-flash"
finder    = "gemini/gemini-2.5-pro"
falsifier = "gemini/gemini-2.5-pro"
synth     = "gemini/gemini-2.5-pro"
```

**Mixed — cross-family falsification** (Claude finds, GPT tries to destroy it):

```toml
[models]
router    = "anthropic/claude-haiku-5-5"
finder    = "anthropic/claude-sonnet-5-5"
falsifier = "openai/gpt-5"
synth     = "anthropic/claude-opus-5-5"
```

**100% local — Ollama** (no key, nothing leaves the machine):

```toml
[models]
router    = "ollama/qwen2.5-coder:7b"
finder    = "ollama/qwen2.5-coder:32b"
falsifier = "ollama/qwen2.5-coder:32b"
synth     = "ollama/qwen2.5-coder:32b"

[models.params.router]
api_base = "http://localhost:11434"
[models.params.finder]
api_base = "http://localhost:11434"
[models.params.falsifier]
api_base = "http://localhost:11434"
[models.params.synth]
api_base = "http://localhost:11434"
```

(Or set `OLLAMA_API_BASE` once instead of the params blocks.) LiteLLM prices `ollama/*` at $0, so the budget check passes.

**Self-hosted vLLM** (OpenAI-compatible server) — a private deployment LiteLLM can't price, so give it a manual price:

```toml
[models]
finder = "hosted_vllm/Qwen/Qwen2.5-Coder-32B-Instruct"

[models.params.finder]
api_base = "http://gpu-box:8000/v1"

[pricing."hosted_vllm/Qwen/Qwen2.5-Coder-32B-Instruct"]
input_per_mtok  = 0.0
output_per_mtok = 0.0
```

### Structured output, any provider

falsify doesn't use tool-calling or any vendor-specific JSON mode. Each node is asked for a JSON object; the reply is extracted robustly (bare JSON, markdown fences, surrounding prose, `<think>` blocks from reasoning models) and validated against the node's pydantic contract. If it doesn't validate, the node gets **one** retry with the validation error. If it still doesn't, the node produces nothing and its edge doesn't fire: a finder yields no findings, a falsifier yields `uncertain` (never `confirmed`).

Smaller local models are the most likely to trip this; watch for lenses that silently return nothing.

### Cost and the spend cap

Each call is priced at the moment it returns:

1. a manual `[pricing."provider/model"]` entry (`input_per_mtok`, `output_per_mtok`, optional `cached_input_per_mtok`) — always wins;
2. otherwise LiteLLM's price table;
3. otherwise the model is **unknown**, and `mergemill-falsify review` refuses to start with a message telling you exactly what to add — unless `on_unknown_price = "warn"`, in which case it runs and counts that model as $0 (the cap can't protect you from it).

The cap is checked before every call (including retries), after a concurrency slot is acquired, so once the running total reaches `max_usd` no further call goes out. Calls already in flight finish, so a run can overshoot the cap by at most `concurrency` calls.

falsify uses the price table bundled with your installed LiteLLM (it sets `LITELLM_LOCAL_MODEL_COST_MAP=True` unless you set it yourself) so costs are reproducible and no table is downloaded at import. Upgrade LiteLLM — or add manual prices — for new models.

## vs. the paid tools

| | CodeRabbit | Greptile | Copilot review | **falsify** |
|---|---|---|---|---|
| price | $24–48/seat/mo | up to $50/seat/mo | bundled per seat | **your API bill (~$0.05–0.40/PR)** |
| source | closed | closed | closed | **MIT** |
| code leaves your infra | yes | yes | yes | **only to the model provider you choose — or nowhere, with a local model** |
| findings adversarially refuted | no | no | no | **yes, every one** |
| shows you what it discarded | no | no | no | **yes** |
| linter output suppresses AI noise | no | no | no | **yes** |
| per-node model choice | no | no | no | **yes, any provider** |
| hard spend cap per run | n/a | n/a | n/a | **yes** |

Where the paid tools genuinely win: hosted setup with zero config, org-wide dashboards, SOC 2 paperwork, and support you can shout at. If you need those, buy one. `falsify` is for people who'd rather own the pipeline, see every prompt, and pay $0.20 instead of $24 per developer per month.

## Design notes for people extending it

- **`asyncio.gather(..., return_exceptions=True)` is used everywhere.** One node failing resolves to nothing rather than sinking the run. A lens can fail without losing the file; a file can fail without losing the PR.
- **There is exactly one barrier**, at synthesis, because that node genuinely cannot write a summary without the complete confirmed set. Everything upstream streams: a small file reaches the falsifier while a large one is still on its first lens.
- **A falsifier verdict with no cited evidence is auto-downgraded to `uncertain`.** This closes the degenerate strategy of confirming everything to look thorough.
- **A finding with no `failure_path` is dropped before it costs anything.** If the finder can't write the concrete sequence of events that makes it break, it isn't a finding.
- **Findings on lines the diff didn't touch are dropped.** That's somebody else's PR.
- Everything is tested without an API key or network: deterministic logic directly, and the full graph through a fake LiteLLM backend (`review(..., completion=fake)`). Run `python3 -m pytest -q`.

## Roadmap

- [ ] `generate-and-filter` on fixes: produce N patches per confirmed finding, keep what survives the test suite
- [ ] `tournament` mode for architectural review, where the call is comparative rather than absolute
- [ ] loop-until-dry pass for open-ended bug hunts, deduped against everything ever surfaced
- [ ] Gitea / GitLab / Bitbucket adapters
- [x] any-provider backend (LiteLLM), including local models

PRs welcome. The one rule: **new nodes ship with their contract** — a pydantic model in `models.py`, not free text the next node has to parse and hope.

## License

MIT.
