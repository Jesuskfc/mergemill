"""GitHub integration: REST API via ``requests`` and local git via subprocess.

The token is read from an environment variable (``github.token_env``, default
GITHUB_TOKEN) and never written to disk or passed to the agent's tools.
"""

from __future__ import annotations

import base64
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import requests

from . import NAME
from .types import Issue


class GitHubError(Exception):
    pass


class GitError(Exception):
    pass


class GitHubClient:
    def __init__(self, repo: str, token: str, api_url: str = "https://api.github.com",
                 session: requests.Session | None = None, timeout: int = 30):
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo or ""):
            raise GitHubError(f"invalid repo slug '{repo}', expected owner/name")
        if not token:
            raise GitHubError("missing GitHub token")
        self.repo, self.api_url, self.timeout = repo, api_url.rstrip("/"), timeout
        self.session = session or requests.Session()
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": f"{NAME}-bot",
        }

    @classmethod
    def from_env(cls, repo: str, token_env: str = "GITHUB_TOKEN", api_url: str = "https://api.github.com"):
        return cls(repo, os.environ.get(token_env, ""), api_url)

    def _req(self, method: str, path: str, **kw: Any) -> Any:
        url = f"{self.api_url}/repos/{self.repo}{path}"
        r = self.session.request(method, url, headers=self.headers, timeout=self.timeout, **kw)
        if r.status_code >= 400:
            raise GitHubError(f"{method} {path} -> {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else None

    def get_issue(self, number: int) -> Issue:
        d = self._req("GET", f"/issues/{number}")
        if "pull_request" in d:
            raise GitHubError(f"#{number} is a pull request, not an issue")
        return Issue(number=d["number"], title=d["title"], body=d.get("body") or "", url=d.get("html_url", ""),
                     labels=[lbl["name"] if isinstance(lbl, dict) else str(lbl) for lbl in d.get("labels", [])])

    def create_pull(self, *, head: str, base: str, title: str, body: str, draft: bool = True) -> dict:
        return self._req("POST", "/pulls", json={"head": head, "base": base, "title": title,
                                                 "body": body, "draft": draft})

    def comment_issue(self, number: int, body: str) -> dict:
        return self._req("POST", f"/issues/{number}/comments", json={"body": body})


_SECRET_PATTERNS = [
    re.compile(r"(?i)(authorization:\s*(?:basic|bearer|token)\s+)\S+"),
    re.compile(r"(?i)(https://)[^/@\s]+@"),  # credentials embedded in a remote URL
    re.compile(r"\b(gh[pousr]_|github_pat_)[A-Za-z0-9_]{8,}"),
]


def redact(text: str) -> str:
    """Remove credentials from text that may end up in an error, a report or a trace."""
    text = _SECRET_PATTERNS[0].sub(r"\1[REDACTED]", text)
    text = _SECRET_PATTERNS[1].sub(r"\1[REDACTED]@", text)
    return _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", text)


class GitRepo:
    """Minimal local git operations needed by the pipeline."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def git(self, *args: str, check: bool = True, env: dict[str, str] | None = None) -> str:
        p = subprocess.run(["git", *args], cwd=self.root, capture_output=True, text=True,
                           env={**os.environ, **env} if env else None)
        if check and p.returncode != 0:
            raise GitError(redact(f"git {' '.join(args)} failed: {p.stderr.strip() or p.stdout.strip()}"))
        return p.stdout

    def is_repo(self) -> bool:
        return subprocess.run(["git", "rev-parse", "--git-dir"], cwd=self.root,
                              capture_output=True).returncode == 0

    def is_clean(self) -> bool:
        return self.git("status", "--porcelain").strip() == ""

    def current_branch(self) -> str:
        return self.git("rev-parse", "--abbrev-ref", "HEAD").strip()

    def create_branch(self, name: str) -> None:
        self.git("checkout", "-B", name)

    def diff(self, files: list[str]) -> str:
        """Unified diff of the given files against HEAD (stages them)."""
        if not files:
            return ""
        self.git("add", "--", *files)
        return self.git("diff", "--cached", "HEAD", "--", *files)

    def diffstat(self, files: list[str]) -> str:
        if not files:
            return ""
        return self.git("diff", "--cached", "--stat", "HEAD", "--", *files).strip()

    def commit(self, message: str, files: list[str]) -> str:
        self.git("add", "--", *files)
        ident = []
        if not self.git("config", "user.email", check=False).strip():
            ident = ["-c", f"user.name={NAME}-bot", "-c", f"user.email={NAME}-bot@users.noreply.github.com"]
        self.git(*ident, "commit", "-m", message, "--", *files)
        return self.git("rev-parse", "HEAD").strip()

    def push(self, remote: str, branch: str, token: str | None = None) -> None:
        """Push HEAD to ``remote``/``branch``. If a token is given and no credential header is
        configured (e.g. by actions/checkout), send it as an HTTP auth header for this call only.

        The header goes through git's environment config (GIT_CONFIG_COUNT), never the command
        line, so it cannot show up in an error message, a process list or a trace."""
        env = None
        url = self.git("remote", "get-url", remote, check=False).strip()
        if token and url.startswith("https://") and not self.git(
                "config", "--get-regexp", r"http\..*extraheader", check=False).strip():
            basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
            env = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.extraheader",
                   "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {basic}"}
        self.git("push", remote, f"HEAD:refs/heads/{branch}", env=env)

    def remote_slug(self, remote: str = "origin") -> str | None:
        url = self.git("remote", "get-url", remote, check=False).strip()
        m = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+?)(?:\.git)?$", url)
        return m.group(1) if m else None
