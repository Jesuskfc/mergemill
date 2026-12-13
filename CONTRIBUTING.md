# Contributing

```bash
pip install -e ".[dev]"
python -m pytest -q        # no network, no API keys: tests use fake model backends
```

- Everything in the repository is in English, except `README_es.md`.
- A change in behaviour needs a test. Bugs found in real runs get a regression test that
  says so in its docstring.
- Anything that gates a merge must fail closed: "could not check" is never "passed".
- Every model call goes through `LLMClient` (factory) or `falsify.llm.Client` (review
  graph) so that it is priced, capped and traced. Do not call a provider SDK directly.
- No provider-specific features in the core. If a model family needs special handling,
  put it behind LiteLLM parameters in config.
- Keep pull requests small, and say in the description how you tested them.
