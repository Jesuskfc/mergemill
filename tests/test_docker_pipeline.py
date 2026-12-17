"""Opt-in integration test using a local daemon and a prebuilt Python/pytest image."""

import os

import pytest

from conftest import FakeBackend, call, happy_scripts
from mergemill.config import parse_config
from mergemill.pipeline import Pipeline


@pytest.mark.skipif(
    not os.environ.get("MERGEMILL_TEST_DOCKER_IMAGE"),
    reason="set MERGEMILL_TEST_DOCKER_IMAGE to an image with Python and pytest installed",
)
def test_agent_and_test_stage_write_results_from_docker(config_dict, repo, issue, store):
    config_dict["sandbox"] = {"mode": "docker", "image": os.environ["MERGEMILL_TEST_DOCKER_IMAGE"]}
    config_dict["workspace"]["commands"] = ["python -m pytest"]
    config_dict["tests"]["commands"] = ["python -m pytest -q --junitxml=.pytest_cache/stage.xml"]
    scripts = happy_scripts()
    scripts["fake/coder"].insert(-1, call("run_command", command="python -m pytest -q --junitxml=.pytest_cache/agent.xml"))
    pipeline = Pipeline(parse_config(config_dict), repo, backend=FakeBackend(scripts), store=store)

    report = pipeline.run(issue, publish=False)

    assert report.status == "approved", report.to_markdown()
    for filename in ("agent.xml", "stage.xml"):
        artifact = repo / ".pytest_cache" / filename
        assert "test_sub" in artifact.read_text()
        if hasattr(os, "getuid"):
            assert artifact.stat().st_uid == os.getuid()
            assert artifact.stat().st_gid == os.getgid()
