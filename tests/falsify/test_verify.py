"""`mergemill-falsify verify`: the deterministic proof gate.

Unit tests need nothing installed. The end-to-end tests at the bottom run the real
Lean example in examples/verify-lean and are skipped when `lake` is not on PATH.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from mergemill.falsify.cli import main
from mergemill.falsify.config import Config, VerifyConfig
from mergemill.falsify.diff import WORKTREE, collect_units
from mergemill.falsify.models import FileUnit
from mergemill.falsify.verify import (
    parse_lean_output,
    scan_hatches,
    spec_changes,
    to_sarif,
    verify,
)

V = VerifyConfig()
EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "verify-lean"


def unit(path: str, added: list[str], start: int = 10) -> FileUnit:
    body = "".join(f"+{line}\n" for line in added)
    diff = f"@@ -{start},1 +{start},{len(added) + 1} @@\n ctx\n{body}"
    return FileUnit(path=path, diff=diff, added_lines=len(added))


def rules(obs):
    return sorted(o.rule for o in obs)


def test_sorry_in_added_lean_line_is_an_error_with_its_line_number():
    obs = scan_hatches([unit("Demo/Proofs.lean", ["theorem t : 1 = 1 := by", "  sorry"])], V)
    assert rules(obs) == ["lean-sorry"]
    assert obs[0].level == "error" and obs[0].line == 12


def test_sorry_in_comments_docstrings_and_strings_is_not_a_hole():
    obs = scan_hatches([unit("A.lean", [
        "-- no sorry here",
        "/-- we never use sorry -/",
        "/-",
        "  sorry, admit and axiom are discussed in this doc block",
        "-/",
        'def msg := "sorry"',
    ])], V)
    assert obs == []


def test_axiom_unsafe_and_kernel_skip_are_errors_native_decide_is_a_warning():
    obs = scan_hatches([unit("A.lean", [
        "axiom cheat : False",
        "unsafe def f := 1",
        "set_option debug.skipKernelTC true",
        "example : 2 + 2 = 4 := by native_decide",
        "@[implemented_by fastF] def g := 1",
    ])], V)
    levels = {o.rule: o.level for o in obs}
    assert levels == {
        "lean-axiom": "error", "lean-unsafe": "error", "lean-skip-kernel": "error",
        "lean-native-decide": "warning", "lean-implemented-by": "warning",
    }


def test_switched_off_properties_are_caught_only_in_property_files():
    prop = unit("src/clamp.prop.ts", ["it.skip('in range', () => {})", "test.only('x', f)",
                                      "fc.assert(p, { numRuns: 5 })"])
    plain = unit("src/clamp.ts", ["it.skip('in range', () => {})"])
    obs = scan_hatches([prop, plain], V)
    assert rules(obs) == ["prop-few-runs", "prop-only", "prop-skip"]
    assert all(o.file == "src/clamp.prop.ts" for o in obs)


def test_editing_a_spec_blocks_and_can_be_downgraded_to_warn():
    units = [unit("Demo/Spec.lean", ["-- weaker"]), unit("Demo/Impl.lean", ["def x := 1"])]
    obs = spec_changes(units, V)
    assert [(o.file, o.level) for o in obs] == [("Demo/Spec.lean", "error")]
    warn = spec_changes(units, VerifyConfig(spec_changes="warn"))
    assert [o.level for o in warn] == ["warning"]


def test_parse_lean_output_errors_and_sorry_warnings():
    out = (
        "✖ [4/6] Building Demo.Proofs\n"
        "error: ././././Demo/Proofs.lean:9:6: unsolved goals\n"
        "lo hi x : Nat\n"
        "⊢ lo ≤ hi\n"
        "warning: ././././Demo/Other.lean:3:8: declaration uses 'sorry'\n"
        "warning: ././././Demo/Other.lean:5:0: unused variable `x`\n"
    )
    obs = parse_lean_output(out)
    assert [(o.rule, o.line) for o in obs] == [("lean-error", 9), ("lean-sorry", 3)]
    assert "⊢ lo ≤ hi" in obs[0].message


def test_parse_plain_lean_output_format():
    obs = parse_lean_output("Demo/A.lean:4:2: error: type mismatch\n")
    assert [(o.rule, o.file, o.line) for o in obs] == [("lean-error", "Demo/A.lean", 4)]


def test_missing_checker_is_incomplete_never_verified(tmp_path):
    (tmp_path / "A.lean").write_text("def a := 1\n")
    cfg = VerifyConfig(lean_command=["definitely-not-lake"])
    (tmp_path / "lakefile.toml").write_text('name = "x"\n')
    res = verify([unit("A.lean", ["def a := 1"])], cfg, repo=tmp_path)
    assert not res.complete and not res.verified
    assert "not installed" in res.incidents[0]


def test_failing_property_command_blocks(tmp_path):
    cfg = VerifyConfig(properties_command=["false"])
    res = verify([unit("src/a.ts", ["export const a = 1"])], cfg, repo=tmp_path)
    assert rules(res.obligations) == ["property-failed"] and not res.verified


def test_sarif_carries_zero_cost_and_incidents_as_errors():
    from mergemill.falsify.verify import Obligation, VerifyResult

    res = VerifyResult(obligations=[Obligation(tool="lean", rule="lean-sorry", file="A.lean",
                                               line=3, message="m")],
                       incidents=["lean: `lake` is not installed"])
    sarif = json.loads(to_sarif(res))
    run = sarif["runs"][0]
    assert run["properties"]["costUsd"] == 0.0
    assert [r["level"] for r in run["results"]] == ["error", "error"]


def test_config_section_loads_from_toml(tmp_path):
    p = tmp_path / "falsify.toml"
    p.write_text('[verify]\nspec_changes = "warn"\nproperties_command = ["npm", "run", "props"]\n')
    cfg = Config.load(p)
    assert cfg.verify.spec_changes == "warn"
    assert cfg.verify.properties_command == ["npm", "run", "props"]


# ------------------------------------------------------------- end to end, real Lean

needs_lean = pytest.mark.skipif(shutil.which("lake") is None, reason="Lean (lake) not installed")


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def lean_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    shutil.copytree(EXAMPLE, repo, ignore=shutil.ignore_patterns(".lake"))
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    monkeypatch.chdir(repo)
    return repo


def _run(repo):
    units = collect_units("main", WORKTREE, cwd=str(repo))
    return verify(units, VerifyConfig(), repo=repo)


@needs_lean
def test_e2e_agent_replaces_proof_with_sorry_is_blocked(lean_repo):
    p = lean_repo / "Demo/Proofs.lean"
    text = p.read_text()
    start = text.index("  intro lo hi x h")
    p.write_text(text[:start] + "  sorry\n\nend Demo\n")
    res = _run(lean_repo)
    assert not res.verified
    assert {"lean-sorry"} == {o.rule for o in res.errors}
    assert {o.tool for o in res.errors} == {"falsify-verify", "lean"}  # both the scan and Lean


@needs_lean
def test_e2e_agent_weakens_the_spec_is_blocked_even_though_lean_passes(lean_repo):
    p = lean_repo / "Demo/Spec.lean"
    p.write_text(p.read_text().replace(
        "lo ≤ f lo hi x ∧ f lo hi x ≤ hi ∧ (lo ≤ x → x ≤ hi → f lo hi x = x)",
        "lo ≤ f lo hi x"))
    proofs = lean_repo / "Demo/Proofs.lean"
    text = proofs.read_text()
    start = text.index("  intro lo hi x h")
    proofs.write_text(text[:start] + "  intro lo hi x _\n  unfold clamp\n"
                      "  exact Nat.le_max_left _ _\n\nend Demo\n")
    res = _run(lean_repo)
    assert "lake build" in res.checked  # Lean ran and accepted the weaker proof
    assert [o.rule for o in res.errors] == ["spec-changed"]


@needs_lean
def test_e2e_wrong_implementation_breaks_the_proof(lean_repo):
    p = lean_repo / "Demo/Impl.lean"
    p.write_text(p.read_text().replace("max lo (min hi x)", "min hi x"))
    res = _run(lean_repo)
    assert not res.verified
    assert any(o.tool == "lean" and o.rule in ("lean-error", "lean-build") for o in res.errors)


@needs_lean
def test_e2e_correct_change_is_verified_and_cli_exits_zero(lean_repo):
    p = lean_repo / "Demo/Impl.lean"
    # A harmless refactor: the proof still goes through.
    p.write_text(p.read_text().replace("(lo hi x : Nat)", "(lo hi v : Nat)")
                 .replace("max lo (min hi x)", "max lo (min hi v)"))
    res = _run(lean_repo)
    assert res.verified, res.obligations
    assert main(["verify", "--base", "main", "--head", WORKTREE, "--out", ".out"]) == 0
    assert (lean_repo / ".out/verify.sarif").is_file()
