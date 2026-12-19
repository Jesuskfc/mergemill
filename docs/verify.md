# falsify verify: a proof gate for agent-written code

`mergemill-falsify review` asks models whether a change is wrong. `mergemill-falsify verify`
asks a checker whether it is **proven right**, and spends nothing doing it. Put it in front
of the merge when the code comes from agents.

```bash
mergemill-falsify verify --base origin/main --head HEAD        # or --head WORKTREE
# exit 0 verified · 1 open obligations · 3 a checker could not run · 2 config error
```

It writes `.falsify/verify.md` (for the PR comment) and `.falsify/verify.sarif`.

## What it checks

An agent that cannot prove something has three cheap ways out. The gate closes each one.

| Way out | What the gate does |
|---|---|
| **Weaken the claim.** Edit the theorem or the property until it is true. | Files matching `spec_globs` are the contract. A change to one blocks until a human approves it (`spec_changes = "warn"`). |
| **Leave a hole.** `sorry`, `admit`, a new `axiom`, `unsafe`, turning off the kernel. Lean only *warns* about `sorry`, so the build stays green. | Added lines are scanned (comments and strings ignored) and each hole is an error. `native_decide` and `implemented_by` are warnings. |
| **Switch the property off.** `.skip`, `.only`, `numRuns: 1`. | Scanned in property files (`property_globs`). |

Then the checker has the last word: `lake build` (or `lean <file>` when there is no
lakefile) for Lean, and your property runner for TypeScript or Python (fast-check,
Hypothesis...). Their errors are reported on the line Lean points at.

It fails closed like the rest of falsify: if the change touches `.lean` files and Lean is not
installed, or a checker times out, the result is **incomplete**, never "verified".

## Config

```toml
[verify]
spec_globs         = ["**/Spec/**", "**/Spec.lean", "**/*Spec.lean", "**/*.prop.ts", "**/*.props.ts"]
spec_changes       = "block"              # "warn" once a human approved the new spec
property_globs     = ["**/*.prop.ts", "**/*.props.ts"]
lean_root          = "."                  # where the lakefile is
lean_command       = ["lake", "build"]
properties_command = ["npx", "vitest", "run", "--dir", "props"]   # empty = not run
timeout_s          = 900
```

## Inside mergemill

As a reviewer in `factory.yaml`, after (or instead of) the model reviewers:

```yaml
reviewers:
  - type: command
    name: verify
    command: "mergemill-falsify verify --base {base} --head WORKTREE --out {sarif_dir} --sarif-name review.sarif"
    block_on: error
```

When it blocks, its findings go back to the coder like any review: the coder sees the Lean
error and the goal state, not "the proof failed".

## On every pull request

Copy [`docs/examples/verify-action.yml`](examples/verify-action.yml) to
`.github/workflows/verify.yml`. It installs Lean from your `lean-toolchain`, runs the gate,
posts a sticky comment and fails the check when the change is not verified. No API key.

## Try it

[`examples/verify-lean`](../examples/verify-lean) is a tiny Lake project: a spec
(`ClampSpec`), an implementation (`clamp`) and a proof. `tests/falsify/test_verify.py` runs the
four cases against real Lean: a proof replaced by `sorry` is blocked, a weakened spec is
blocked even though Lean accepts it, a wrong implementation breaks the proof, and a harmless
refactor is verified.

## Limits (v0, on purpose)

- It verifies what the spec says, nothing more. A thin spec gives a thin guarantee.
- TypeScript support is property testing, which finds counterexamples but does not prove.
  Proving TypeScript means translating it (for example to Lean), which is not done here.
- The hole scan is line based. It catches what agents actually write; it is not a Lean parser.
  The Lean build is the real check.
