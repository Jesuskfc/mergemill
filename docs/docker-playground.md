# Run the playground with Docker

The [playground](https://github.com/Jesuskfc/mergemill-playground) runs `python -m pytest -q`. Install pytest in the sandbox image before starting the pipeline. Each agent command and test command starts a new container, so a package installed by an earlier command is gone by the next one.

## Build a test image

In a separate build directory, put the project's test dependencies in `requirements-test.txt`. For the playground this file can contain just `pytest==9.0.2`. Download the wheels once:

```sh
python -m pip download --only-binary=:all: -r requirements-test.txt -d wheels
```

Pytest uses pure Python wheels. For dependencies with native extensions, prepare the wheels for the image's Python version, operating system and architecture.

Create this `Dockerfile` alongside the requirements and wheels:

```dockerfile
FROM python:3.14-alpine
COPY requirements-test.txt /opt/tests/
COPY wheels/ /opt/tests/wheels/
RUN python -m pip install --no-index --find-links=/opt/tests/wheels -r /opt/tests/requirements-test.txt
```

```sh
docker pull python:3.14-alpine
docker build --network=none -t mergemill-playground-tests:local .
```

## Use the image

Replace the playground's `sandbox: {mode: host}` in `factory.yaml`. Keep its existing `tests.commands` and `workspace.commands`:

```yaml
sandbox:
  mode: docker
  image: mergemill-playground-tests:local
  network: none
```

Commit the configuration in your playground checkout so the run starts from a clean tree. From that checkout, run the pipeline with your usual host-side model configuration and a local issue file:

```sh
printf 'Handle whitespace in word_count\nCount tabs and repeated spaces as word separators.\n' > /tmp/mergemill-issue.txt
mergemill run --issue 1 --issue-file /tmp/mergemill-issue.txt --no-publish
```

The repository is mounted at `/work`. With a local rootful Docker daemon on Linux, mergemill passes the caller's numeric UID and GID, so test artifacts in the checkout belong to the caller. A rootless daemon may map those IDs differently. A remote daemon resolves the bind-mount source on its own host.

To exercise both command paths without model credentials, run this from the **mergemill source checkout** with the same local image and the development dependencies installed:

```sh
MERGEMILL_TEST_DOCKER_IMAGE=mergemill-playground-tests:local python -m pytest -q tests/test_docker_pipeline.py
```

The integration test uses a temporary Git repository and scripted model responses. The agent runs pytest, the pipeline's test stage runs it again, and both JUnit reports must be readable in the checkout. On Unix the test also checks their UID and GID.
