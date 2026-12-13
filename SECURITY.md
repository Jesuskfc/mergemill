# Security

mergemill runs language models that read untrusted text and then edit files and run commands.
Treat it like CI that executes code from contributors.

## Threat model in one page

- **Issue text is untrusted input.** Anyone who can open an issue can try to instruct the
  agents. The stages are told to treat issue text, file contents and tool output as data,
  but prompts are not a security boundary. The boundaries are the ones below.
- **Who can start a run.** The example workflow starts on the `mergemill` label. Only people
  with triage rights can label, so labelling is the approval step. Do not trigger runs on
  `issues: opened` or on comments from the public.
- **What agents can write.** Only paths matching `workspace.allow_write`, never
  `workspace.deny`. By default that denies `.git/`, `.github/`, env and key files, and the
  files that steer or judge the agents (`factory.yaml`, `falsify.toml`, `AGENTS.md`,
  `skills/`). Keep those denied.
- **What agents can run.** Only argv prefixes in `workspace.commands`, without a shell and
  with a timeout. Note that a test command runs code the agent just wrote: with
  `sandbox.mode: host` that code runs on the runner. Use `sandbox.mode: docker`
  (no network, dropped capabilities, only the repo mounted) for anything you do not fully
  trust, and prefer ephemeral runners.
- **Secrets.** Variables that look like credentials are removed from the environment of
  every agent and test command. Model keys stay in the mergemill process. `.mergemill/` (traces,
  ledger) is never readable or writable by agents. Traces contain prompts and file
  contents: do not publish them from private repositories.
- **Review is fail-closed.** A reviewer that crashes, cannot be parsed, or could not fully
  run blocks the pull request. Pull requests are opened as drafts; a human merges.
- **Spend.** Every model call is checked against the run, issue and day caps before it is
  sent. Reviewer spend counts too.

## Known limits

- The docker sandbox is covered by tests with a mocked docker binary and has not been
  exercised on a real runner yet. Treat it as experimental.
- Real end-to-end runs so far used Anthropic models only. Other providers go through the
  same LiteLLM path and are covered by tests with fake backends.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting on this
repository (Security tab, "Report a vulnerability").
