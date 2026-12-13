"""Optional Docker sandbox for agent commands and test commands.

With ``sandbox.mode: docker`` every command the agent runs (``run_command``) and
every ``tests.commands`` entry runs as::

    docker run --rm --network=none --cpus 2 --memory 2g --pids-limit 512 \\
        --cap-drop ALL --security-opt no-new-privileges --user UID:GID \\
        -v <repo>:/work -w /work -e PYTHONDONTWRITEBYTECODE=1 ... <image> <argv...>

The host environment is never forwarded: only ``PYTHONDONTWRITEBYTECODE``,
``HOME=/tmp`` and the (credential-free) ``sandbox.env`` entries reach the
container. External reviewer commands keep running on the host because they
usually need their own tools and API keys (see ``reviewers[].pass_env``).
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import uuid
from pathlib import Path

from . import NAME
from .config import SandboxConfig
from .tools import CommandResult, _tail

WORKDIR = "/work"


class SandboxUnavailable(Exception):
    """sandbox.mode is docker but docker cannot be used. Raised before any model call."""


def check_sandbox(cfg: SandboxConfig) -> None:
    """Fail fast (and before any spend) if the configured sandbox cannot run."""
    if cfg.mode != "docker":
        return
    binary = shutil.which(cfg.docker_binary)
    if not binary:
        raise SandboxUnavailable(
            f"sandbox.mode is 'docker' but '{cfg.docker_binary}' was not found on PATH. "
            "Install Docker, set sandbox.docker_binary, or use sandbox.mode: host.")
    try:
        p = subprocess.run([binary, "info", "--format", "{{.ServerVersion}}"], capture_output=True,
                           text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SandboxUnavailable(f"sandbox.mode is 'docker' but the docker daemon is not reachable: {e}") from e
    if p.returncode != 0:
        raise SandboxUnavailable(
            f"sandbox.mode is 'docker' but the docker daemon is not reachable: {(p.stderr or p.stdout).strip()[:300]}")


def _user_flag() -> list[str]:
    if hasattr(os, "getuid"):
        return ["--user", f"{os.getuid()}:{os.getgid()}"]  # files written in /work stay owned by you
    return []


def build_docker_argv(cfg: SandboxConfig, root: Path, argv: list[str], name: str) -> list[str]:
    """The full ``docker run`` command line for one sandboxed command."""
    env = {"PYTHONDONTWRITEBYTECODE": "1", "HOME": "/tmp", **cfg.env}
    cmd = [cfg.docker_binary, "run", "--rm", "--name", name, f"--network={cfg.network}",
           "--cpus", str(cfg.cpus), "--memory", cfg.memory, "--pids-limit", str(cfg.pids_limit),
           "--cap-drop", "ALL", "--security-opt", "no-new-privileges", *_user_flag(),
           "-v", f"{Path(root).resolve()}:{WORKDIR}", "-w", WORKDIR]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    return cmd + list(cfg.extra_args) + [cfg.image, *argv]


def run_in_docker(cfg: SandboxConfig, argv: list[str], root: Path, timeout: int, max_chars: int) -> CommandResult:
    name = f"{NAME}-{uuid.uuid4().hex[:12]}"
    full = build_docker_argv(cfg, root, argv, name)
    shown = f"[docker {cfg.image}] {shlex.join(argv)}"
    # Only a minimal env for the docker client itself (it needs PATH/DOCKER_HOST, never credentials).
    client_env = {k: v for k, v in os.environ.items() if k in ("PATH", "DOCKER_HOST", "DOCKER_CONTEXT", "HOME")}
    try:
        p = subprocess.run(full, capture_output=True, text=True, timeout=timeout, env=client_env)
    except subprocess.TimeoutExpired as e:
        subprocess.run([cfg.docker_binary, "kill", name], capture_output=True, timeout=30, env=client_env)
        out = (e.stdout or "") + (e.stderr or "") if isinstance(e.stdout, str) else ""
        return CommandResult(shown, -1, _tail(out + f"\n[timed out after {timeout}s; container killed]", max_chars),
                             timed_out=True)
    except FileNotFoundError:
        return CommandResult(shown, 127, f"docker not found: {cfg.docker_binary}")
    return CommandResult(shown, p.returncode, _tail(p.stdout + p.stderr, max_chars))


def execute(argv: list[str], root: Path, timeout: int, max_chars: int, cfg: SandboxConfig | None) -> CommandResult:
    """Run an agent/test command on the host or in the sandbox, depending on config."""
    if cfg is not None and cfg.mode == "docker":
        return run_in_docker(cfg, argv, root, timeout, max_chars)
    from .tools import run_command

    return run_command(argv, root, timeout, max_chars)
