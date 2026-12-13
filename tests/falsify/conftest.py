import os

# Use the price table bundled with LiteLLM; never fetch it over the network.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import pytest


@pytest.fixture(autouse=True)
def _no_real_model_calls(monkeypatch):
    """Any test that forgets to inject a fake backend fails loudly instead of
    reaching a real provider."""
    import litellm

    async def _refuse(*a, **kw):
        raise AssertionError("tests must never call a real model API")

    monkeypatch.setattr(litellm, "acompletion", _refuse)
