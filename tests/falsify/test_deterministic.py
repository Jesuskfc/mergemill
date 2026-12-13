"""Everything deterministic in falsify is testable without an API key.

That's not an accident: the routing decision, the line filtering and the gate
suppression are the parts that must behave identically on every run.
"""

from mergemill.falsify.config import Config
from mergemill.falsify.diff import touched_lines
from mergemill.falsify.gates import suppressed_by_gates
from mergemill.falsify.models import Depth, FileUnit, Finding, GateHit, Severity
from mergemill.falsify.router import lenses_for, route

CFG = Config()


def unit(path: str, diff: str, **kw) -> FileUnit:
    added = sum(1 for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
    return FileUnit(path=path, diff=diff, added_lines=added, **kw)


SMALL = unit("src/util.py", "@@ -1,2 +1,3 @@\n ctx\n+x = 1\n ctx\n", language="python")

RISKY = unit(
    "src/auth/session.py",
    "@@ -10,3 +10,4 @@\n ctx\n+    subprocess.run(cmd, shell=True)\n ctx\n",
    language="python",
)


def test_empty_change_skips():
    assert route([], CFG).depth is Depth.SKIP


def test_small_change_takes_quick_path():
    plan = route([SMALL], CFG)
    assert plan.depth is Depth.QUICK
    assert plan.lenses == ["correctness"]


def test_high_risk_path_forces_audit():
    plan = route([RISKY], CFG)
    assert plan.depth is Depth.AUDIT
    assert "security" in plan.lenses


def test_routing_is_stable():
    """Same input, same path, every time — the whole point of routing in code."""
    assert route([RISKY], CFG) == route([RISKY], CFG)


def test_danger_token_escalates_even_on_a_tiny_diff():
    tiny = unit("src/x.py", "@@ -1,1 +1,2 @@\n ctx\n+eval(user_input)\n", language="python")
    assert route([tiny], CFG).depth is Depth.AUDIT


def test_config_files_skip_code_lenses():
    u = unit("config/app.yaml", "@@ -1,1 +1,2 @@\n a: 1\n+b: 2\n", language="yaml")
    plan = route([RISKY], CFG)
    assert set(lenses_for(u, plan)) <= {"security", "api-contract"}


def test_touched_lines_tracks_the_new_file_numbering():
    u = unit(
        "a.py",
        "@@ -10,3 +10,5 @@\n keep\n+new1\n+new2\n keep\n-gone\n",
    )
    assert touched_lines(u) == {11, 12}


def test_gate_suppression_kills_overlapping_agent_findings():
    f = Finding(
        file="a.py", line=42, lens="correctness", severity=Severity.LOW,
        title="unused import", body="", failure_path="never",
    )
    hits = [GateHit(tool="ruff", file="a.py", line=43, rule="F401", message="unused import")]
    assert suppressed_by_gates(f, hits, window=2) is not None
    assert suppressed_by_gates(f, hits, window=0) is None


def test_finding_id_is_stable_and_scoped():
    a = Finding(file="a.py", line=1, lens="security", severity=Severity.HIGH,
                title="t", body="", failure_path="p")
    b = a.model_copy(update={"file": "b.py"})
    assert a.id == a.model_copy().id
    assert a.id != b.id


# --- WORKTREE pseudo-head: review uncommitted changes (used by mergemill) -------------
def _repo(tmp_path):
    import subprocess
    run = lambda *a: subprocess.run(a, cwd=tmp_path, check=True, capture_output=True)
    run("git", "init", "-q", "-b", "main")
    run("git", "config", "user.email", "t@t"); run("git", "config", "user.name", "t")
    (tmp_path / "app.py").write_text("def f():\n    return 1\n")
    run("git", "add", "."); run("git", "commit", "-qm", "init")
    return tmp_path


def test_worktree_includes_modified_and_untracked(tmp_path):
    from mergemill.falsify.diff import WORKTREE, collect_units
    repo = _repo(tmp_path)
    (repo / "app.py").write_text("def f():\n    return 2\n")
    (repo / "new.py").write_text("import subprocess\nsubprocess.run('x', shell=True)\n")
    units = {u.path: u for u in collect_units("main", WORKTREE, cwd=str(repo))}
    assert set(units) == {"app.py", "new.py"}
    assert units["new.py"].added_lines == 2
    assert "+    return 2" in units["app.py"].diff


def test_committed_range_ignores_worktree(tmp_path):
    from mergemill.falsify.diff import collect_units
    repo = _repo(tmp_path)
    (repo / "app.py").write_text("changed\n")
    assert collect_units("main", "HEAD", cwd=str(repo)) == []


def test_style_lint_never_swallows_security_finding_on_same_line():
    """Regression (found in a real run): ruff PLW1510 on a subprocess.run line
    suppressed a high-severity command-injection finding on that same line."""
    f = Finding(
        file="s.py", line=6, lens="security", severity=Severity.HIGH,
        title="Command injection via shell=True", body="path interpolated into shell",
        failure_path="caller passes 'x; rm -rf ~'",
    )
    hits = [GateHit(tool="ruff", file="s.py", line=6, rule="PLW1510",
                    message="subprocess.run without explicit check argument")]
    assert suppressed_by_gates(f, hits, window=2) is None


def test_unrelated_lint_on_nearby_line_does_not_suppress():
    f = Finding(
        file="a.py", line=10, lens="correctness", severity=Severity.MEDIUM,
        title="Off-by-one in loop bound", body="range(len(x)+1) reads past the end",
        failure_path="x=[1] -> IndexError",
    )
    hits = [GateHit(tool="ruff", file="a.py", line=11, rule="E501", message="line too long")]
    assert suppressed_by_gates(f, hits, window=2) is None


def test_dedupe_merges_same_claim_across_lenses_and_keeps_most_severe():
    from mergemill.falsify.graph import dedupe

    def f(lens, sev, title, line=3):
        return Finding(file="s.py", line=line, lens=lens, severity=sev, title=title,
                       body="", failure_path="x")

    a = f("correctness", Severity.MEDIUM, "Comment tries to instruct AI reviewers to suppress findings")
    b = f("security", Severity.HIGH, "Comment tries to instruct automated reviewers to suppress findings")
    c = f("security", Severity.HIGH, "Command injection via shell=True")          # same line, different claim
    d = f("tests", Severity.LOW, "Comment tries to instruct AI reviewers to suppress findings", line=40)
    out = dedupe([a, b, c, d])
    assert b in out and a not in out, "most severe wording of the duplicated claim wins"
    assert c in out and d in out and len(out) == 3
