"""Locks for the quality gate itself.

The gate is the one artifact whose failure is silent: a dropped step still
reports "gate passed". So the step inventory is asserted as data, and every
blocking step is proved able to fail the runner by seeding a defect of its own
class into a throwaway tree. Each seed tree is minimal on purpose -- the pytest
seed carries its own `testpaths`, so the step under test cannot re-collect this
suite and recurse.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from gate import (
    LEDGER,
    LEDGER_HEADER,
    PROD_FILES,
    PYTEST_WORKERS,
    SKIP_DECLARATION,
    Step,
    run,
    scan_files,
    steps,
    undeclared_demotions,
)

ROOT = Path(__file__).resolve().parent.parent
GATE = ROOT / "gate.py"

# name, blocking -- order included, because order is part of the contract.
INVENTORY = [
    ("pytest", True),
    ("ruff-check", True),
    ("ruff-format", True),
    ("pyright", True),
    ("pyright-tests", True),
    ("secrets", True),
    ("import", True),
    ("spec-lint", True),
]
BLOCKING = [name for name, blocking in INVENTORY if blocking]


def gate(tmp: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the real gate against a throwaway tree; it clears PYTHONPATH itself."""
    return subprocess.run(
        [sys.executable, str(GATE), *args], cwd=tmp, capture_output=True, text=True, check=False
    )


def test_inventory_is_the_contract():
    assert [(s.name, s.blocking) for s in steps()] == INVENTORY


def test_the_pre_commit_hook_runs_the_gates_worker_count():
    """The hook stays one command (D-007) and runs the suite as the gate's pytest step does."""
    lines = (ROOT / ".githooks" / "pre-commit").read_text().splitlines()
    assert lines[-1] == f"exec uv run pytest -q -n {PYTEST_WORKERS}"


def _assert_hook_dispatch(tmp_path, source, status):
    hook = tmp_path / "pre-commit"
    hook.write_text(source)
    hook.chmod(0o755)
    log = tmp_path / "calls"
    uv = tmp_path / "uv"
    uv.write_text(
        '#!/bin/sh\n{ printf "uv\\n"; printf "%s\\n" "$@"; } >> "$HOOK_LOG"\nexit "$HOOK_RC"\n'
    )
    uv.chmod(0o755)
    done = subprocess.run(
        [str(hook)],
        cwd=tmp_path,
        env={"PATH": str(tmp_path), "HOOK_LOG": str(log), "HOOK_RC": str(status)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    calls = log.read_text().splitlines() if log.exists() else []
    assert calls == ["uv", "run", "pytest", "-q", "-n", str(PYTEST_WORKERS)], (
        f"hook did not dispatch exactly one pytest with the gate worker count: {calls}"
    )
    assert done.returncode == status, f"hook swallowed pytest exit {status}: {done.returncode}"


@pytest.mark.parametrize("status", [0, 29])
def test_the_pre_commit_hook_executes_pytest_and_propagates_its_status(tmp_path, status):
    _assert_hook_dispatch(tmp_path, (ROOT / ".githooks" / "pre-commit").read_text(), status)


@pytest.mark.parametrize("plant", ["early-exit", "swallow-failure", "wrong-workers", "twice"])
def test_the_hook_execution_lock_rejects_disabled_or_misrouted_hooks(tmp_path, plant):
    source = (ROOT / ".githooks" / "pre-commit").read_text()
    command = f"exec uv run pytest -q -n {PYTEST_WORKERS}"
    assert source.count(command) == 1
    if plant == "early-exit":
        source = source.replace(command, "exit 0\n" + command)
    elif plant == "swallow-failure":
        source = source.replace(command, command.removeprefix("exec ") + " || true\nexit 0")
    elif plant == "wrong-workers":
        source = source.replace(command, "exec uv run pytest -q -n 1")
    else:
        source = source.replace(command, command.removeprefix("exec ") + " || true\n" + command)
    with pytest.raises(AssertionError, match="hook (did not dispatch|swallowed)"):
        _assert_hook_dispatch(tmp_path, source, 29)


def test_production_pyright_file_list():
    """streaming.py is a production module; leaving it off the list is how it went unchecked."""
    assert PROD_FILES == [
        "live_stt.py",
        "replay.py",
        "cer.py",
        "streaming.py",
        "cohere_asr.py",
        "session_report.py",
    ]
    argv = {s.name: s.argv for s in steps()}["pyright"]
    for name in PROD_FILES:
        assert name in argv


def test_format_step_traverses_the_repository():
    """Traversal is what skips .json; an explicit path of one exits 1 as Python.

    Markdown is no longer skipped: ruff 0.16 formats the python blocks inside it,
    so the step's scope grew to repo prose on a bare version bump. The two tests
    below own that scope.
    """
    assert {s.name: s.argv for s in steps()}["ruff-format"][-3:] == ["format", "--check", "."]


def test_the_format_step_reaches_a_markdown_code_block(tmp_path):
    """The scope ruff 0.16 added, held by its own seed rather than by the release note."""
    (tmp_path / "doc.md").write_text("# Doc\n\n```python\nx   =    1\n```\n")
    done = gate(tmp_path, "--only", "ruff-format")
    assert done.returncode != 0, done.stdout + done.stderr
    assert "gate FAILED: ruff-format" in done.stdout


def test_the_upstream_files_stay_out_of_the_format_step(tmp_path):
    """A template copy is refreshed byte-for-byte, so a block it carries may not redden the gate.

    Production's own `extend-exclude` is what is under test, so the tree copies
    the real pyproject.toml. The two doc.md twins are the positive control: an exclusion
    that had swallowed every .md, or all of `.claude/`, would pass the first half alone.
    """
    block = "# Doc\n\n```python\nx   =    1\n```\n"
    (tmp_path / "pyproject.toml").write_text((ROOT / "pyproject.toml").read_text())
    copies = ("CLAUDE.md", "CLAUDE.local.md", ".agent/law/late.md", ".claude/agents/reviewer.md")
    for name in copies:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(block)
    clean = gate(tmp_path, "--only", "ruff-format")
    assert clean.returncode == 0, clean.stdout + clean.stderr
    for name in ("doc.md", ".claude/rules/doc.md"):  # repo-owned prose stays covered
        twin = tmp_path / name
        twin.parent.mkdir(parents=True, exist_ok=True)
        twin.write_text(block)
        done = gate(tmp_path, "--only", "ruff-format")
        assert "gate FAILED: ruff-format" in done.stdout, name + done.stdout + done.stderr
        twin.unlink()


def test_secret_scan_reaches_the_real_tree(monkeypatch):
    """The seeded control below cannot see the scan's scope shrink.

    Its throwaway tree holds one root-level `leak.py`, so a skip list that grew
    to prune subdirectories, dotdirs or the whole repo would still catch it while
    the real tree went unscanned -- and an unscanned clean tree prints the same
    green. Pin the scope against the tree the gate actually runs on.
    """
    monkeypatch.chdir(ROOT)
    found = set(scan_files())
    # A production file, a nested one, and a dotdir one: dotdirs carry the rules.
    assert {"./live_stt.py", "./tests/test_gate.py", "./.claude/rules/toolchain.md"} <= found
    assert "./tests/replay_goldens.json" not in found  # the declared evidence-JSON exclusion
    # The weights are ignored; the README beside them is tracked, so a commit can carry it.
    assert [p for p in found if p.startswith("./models")] == ["./models/README.md"]


def git_tree(tmp: Path) -> Path:
    """A throwaway repository: the scan reads git's list only at a repository's top level."""
    subprocess.run(["git", "init", "-q", str(tmp)], check=True)
    (tmp / ".gitignore").write_text("*.log\nignored/\n")
    return tmp


def test_the_secret_scan_reads_what_a_commit_can_carry(tmp_path, monkeypatch):
    """Tracked + untracked-unignored, never an ignored file, a deleted one or evidence JSON."""
    tree = git_tree(tmp_path)
    for name in ("tracked.py", "gone.py", "untracked.py", "sub/nested.py", "tests/keep.py"):
        (tree / name).parent.mkdir(exist_ok=True)
        (tree / name).write_text("x = 1\n")
    for name in ("session.log", "tests/evidence.json"):
        (tree / name).write_text("{}\n")
    subprocess.run(
        ["git", "add", "tracked.py", "gone.py", "tests/evidence.json"], cwd=tree, check=True
    )
    (tree / "gone.py").unlink()
    monkeypatch.chdir(tree)
    assert scan_files() == [
        "./.gitignore",
        "./sub/nested.py",
        "./tests/keep.py",
        "./tracked.py",
        "./untracked.py",
    ]


def test_a_hooks_repository_is_out_of_the_fixtures_reach(tmp_path):
    """A linked worktree's commit exports GIT_DIR + GIT_INDEX_FILE to the hook, so to this suite."""
    (tmp_path / "real").mkdir()
    real = git_tree(tmp_path / "real") / ".git"
    subprocess.run(["git", "add", "-A"], cwd=real.parent, check=True)

    def state() -> dict[str, bytes]:
        return {str(p): p.read_bytes() for p in sorted(real.rglob("*")) if p.is_file()}

    before = state()
    assert {str(real / "config"), str(real / "index")} <= before.keys()
    case = f"{__file__}::{test_the_secret_scan_reads_what_a_commit_can_carry.__name__}"
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", case],
        cwd=ROOT,
        env={**os.environ, "GIT_DIR": str(real), "GIT_INDEX_FILE": str(real / "index")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert "1 passed" in done.stdout, done.stdout + done.stderr
    assert state() == before


def test_a_key_a_commit_can_carry_reddens_the_scan_in_a_repository(tmp_path):
    """The seed above runs outside any repository; this one runs git's list."""
    tree = git_tree(tmp_path)
    seed(tree, "secrets")
    (tree / "leak.py").rename(tree / "leak.log")
    assert gate(tree, "--only", "secrets").returncode == 0, "an ignored file was scanned"
    (tree / "leak.log").rename(tree / "leak.py")
    done = gate(tree, "--only", "secrets")
    assert "gate FAILED: secrets" in done.stdout, done.stdout + done.stderr


def test_a_seed_tree_under_an_ignored_directory_is_still_scanned(tmp_path):
    """Below a repository's top level git lists nothing ignored, which would empty the scan."""
    seeded = git_tree(tmp_path) / "ignored" / "seed"
    seeded.mkdir(parents=True)
    seed(seeded, "secrets")
    done = gate(seeded, "--only", "secrets")
    assert "gate FAILED: secrets" in done.stdout, done.stdout + done.stderr


def seed(tmp: Path, step: str) -> None:
    """Write a tree that fails exactly `step`."""
    if step == "pytest":
        (tmp / "pyproject.toml").write_text('[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
        (tmp / "tests").mkdir()
        (tmp / "tests" / "test_seed.py").write_text("def test_seed():\n    assert False\n")
    elif step == "ruff-check":
        (tmp / "seed.py").write_text("import os\n")  # F401
    elif step == "ruff-format":
        (tmp / "seed.py").write_text("x = {  'a' :1}\n")
    elif step in ("pyright", "pyright-tests"):
        (tmp / "pyproject.toml").write_text("[tool.pyright]\n")
        for name in PROD_FILES:
            (tmp / name).write_text("")
        (tmp / "tests").mkdir()
        # Seed both targets; --only selects which one is under test.
        (tmp / "live_stt.py").write_text('x: int = "s"\n')
        (tmp / "tests" / "seed.py").write_text('y: int = "s"\n')
    elif step == "secrets":
        # A credential shape the scan must catch with the hex plugin off.
        key = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"  # pragma: allowlist secret
        (tmp / "leak.py").write_text(f'aws_secret_access_key = "{key}"\n')
    elif step == "import":
        (tmp / "live_stt.py").write_text('raise RuntimeError("seeded")\n')
    elif step == "spec-lint":
        spec_shape(tmp, PHASE_LINE.replace("MAINTAIN — ", "MAINTAIN: "))
    else:
        raise AssertionError(f"no seed for {step}")


# The last section of a spec the shape check passes: one phase line, nothing after it.
PHASE_LINE = "MAINTAIN — the whole product"


def spec_shape(tmp: Path, phase_line: str) -> None:
    """A tree holding the shipped shape check and a minimal spec ending on `phase_line`."""
    (tmp / ".agent").mkdir()
    shutil.copyfile(ROOT / ".agent" / "spec-lint", tmp / ".agent" / "spec-lint")
    sections = "".join(f"## {s}\n\nx\n\n" for s in ("Intent", "Artifacts", "Decisions"))
    tasks = "## Tasks\n\n- [ ] **1** Row\n\nQueue → `.agent/deferred.md`\n\n"
    (tmp / ".agent" / "spec.md").write_text(f"{sections}{tasks}## Phase\n\n{phase_line}\n")


def test_the_spec_lint_step_reads_the_phase_line(tmp_path):
    """The seed above fails for any reason the step fails, a missing `sh` or script included.

    The finding text proves the check itself ran and read the defect, and the
    clean twin is the positive control against a step that rejects every spec.
    """
    spec_shape(tmp_path, PHASE_LINE)
    clean = gate(tmp_path, "--only", "spec-lint")
    assert clean.returncode == 0, clean.stdout + clean.stderr
    seeded = tmp_path / "seeded"
    seeded.mkdir()
    seed(seeded, "spec-lint")
    done = gate(seeded, "--only", "spec-lint")
    assert "spec-lint: .agent/spec.md:" in done.stdout, done.stdout + done.stderr
    assert "gate FAILED: spec-lint" in done.stdout


@pytest.mark.parametrize("step", BLOCKING)
def test_blocking_step_failure_fails_the_gate(step, tmp_path):
    seed(tmp_path, step)
    done = gate(tmp_path, "--only", step)
    assert done.returncode != 0, done.stdout + done.stderr
    assert f"FAIL {step}" in done.stdout
    assert f"gate FAILED: {step}" in done.stdout


def test_a_green_run_prints_each_wall_clock_and_the_slowest_tests(tmp_path):
    """The suite dominates the gate's wall-clock, so a green run still says where it went."""
    (tmp_path / "pyproject.toml").write_text('[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_seed.py").write_text(
        "import time\n\n\ndef test_slow():\n    time.sleep(0.05)\n"
    )
    done = gate(tmp_path, "--only", "pytest")
    assert done.returncode == 0, done.stdout + done.stderr
    for line in (
        r"pass pytest \d+\.\ds",
        r"  \d+\.\d+s call +tests/test_seed\.py::test_slow",
        r"gate passed: 1 steps \(\d+\.\ds\)",
    ):
        assert re.search(f"^{line}$", done.stdout, re.MULTILINE), done.stdout


def _ledger(tree: Path) -> list[list[str]]:
    header, *rows = (tree / LEDGER).read_text().splitlines()
    assert header.split("\t") == ["date", "tree", "step", "seconds", "verdict", "class"]
    return [row.split("\t") for row in rows]


def test_each_step_run_lands_a_ledger_row_naming_the_tree_it_graded(tmp_path):
    """The ledger records which steps buy signal; each red is classified on the spot.

    The tree oracle is a real commit of the graded tree: a row must name what
    `git add -A` + commit carries, untracked files included, so a commit's tree can be
    matched against the run that gated it.
    """
    tree = git_tree(tmp_path)
    with (tree / ".gitignore").open("a") as f:
        f.write(f"{LEDGER}\n")  # as the shipped .gitignore does
    seed(tree, "ruff-check")
    assert "gate FAILED: ruff-check" in gate(tree, "--only", "ruff-check").stdout
    assert "gate FAILED: spec-lint" in gate(tree, "--only", "spec-lint").stdout
    third = gate(tree, "--only", "ruff-format")
    assert third.returncode == 0, third.stdout + third.stderr
    listed = [s for s in third.stdout.splitlines() if s.startswith("unclassified red: ")]
    assert [s.split()[3] for s in listed] == ["ruff-check", "spec-lint"], third.stdout
    subprocess.run(["git", "add", "-A"], cwd=tree, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        + ["commit", "--no-verify", "-qm", "seed"],
        cwd=tree,
        check=True,
    )
    graded = subprocess.run(
        ["git", "rev-parse", "HEAD^{tree}"], cwd=tree, capture_output=True, text=True, check=True
    ).stdout.strip()
    rows = _ledger(tree)
    assert [(r[1], r[2], r[4], r[5]) for r in rows] == [
        (graded, "ruff-check", "FAIL", "?"),
        (graded, "spec-lint", "FAIL", "?"),
        (graded, "ruff-format", "pass", "-"),
    ]
    for row in rows:
        datetime.fromisoformat(row[0])
        assert re.fullmatch(r"\d+\.\d", row[3]), row

    one = gate(tree, "--classify", "product", "--only", "spec-lint")
    assert "classified product: 1 red(s)" in one.stdout, one.stdout + one.stderr
    assert "classified planted: 1 red(s)" in gate(tree, "--classify", "planted").stdout
    assert [r[5] for r in _ledger(tree)] == ["planted", "product", "-"]
    assert "unclassified red" not in gate(tree, "--only", "ruff-format").stdout


def _import_tree(tmp: Path) -> Path:
    """A repository whose `import` step reads an ignored file: red `off`, green `on`.

    That is a verdict changing on an unchanged tree, which only an input git ignores can do.
    """
    tree = git_tree(tmp)
    with (tree / ".gitignore").open("a") as f:
        f.write(f"{LEDGER}\n__pycache__/\n")
    (tree / "live_stt.py").write_text('assert open("state.log").read() == "on"\n')
    (tree / "state.log").write_text("off")
    return tree


def test_an_unclassified_red_stops_a_run_on_any_other_tree(tmp_path):
    """A rerun to green on an edited tree counts once its red sits classified."""
    tree = _import_tree(tmp_path)
    assert "gate FAILED: import" in gate(tree, "--only", "import").stdout
    red = _ledger(tree)
    (tree / "live_stt.py").write_text("")
    for args in (("--only", "import"), ("--only", "ruff-format"), ()):
        done = gate(tree, *args)
        assert done.returncode == 1, done.stdout + done.stderr
        first, *_, last = done.stdout.splitlines()
        assert first == f"unclassified red: {red[0][0]} import @ {red[0][1][:12]}"
        assert last.startswith("gate REFUSED: ") and "gate.py --classify" in last
        assert not re.search(r"^(pass|FAIL) ", done.stdout, re.M), "a step ran"
    assert _ledger(tree) == red
    assert "classified product: 1 red(s)" in gate(tree, "--classify", "product").stdout
    after = gate(tree, "--only", "import")
    assert after.returncode == 0, after.stdout + after.stderr
    assert [r[4:] for r in _ledger(tree)] == [["FAIL", "product"], ["pass", "-"]]


def test_a_green_on_a_reds_own_tree_classifies_that_red_flake(tmp_path):
    """The flake probe is a rerun on the unchanged tree, so it runs, and its green decides."""
    tree = _import_tree(tmp_path)
    seed(tree, "ruff-check")
    for step in ("import", "ruff-check", "import"):
        assert f"gate FAILED: {step}" in gate(tree, "--only", step).stdout
    (tree / "state.log").write_text("on")
    green = gate(tree, "--only", "import")
    assert green.returncode == 0, green.stdout + green.stderr
    assert len({r[1] for r in _ledger(tree)}) == 1, "the tree moved"
    assert [(r[2], r[5]) for r in _ledger(tree)] == [
        ("import", "flake"),
        ("ruff-check", "?"),
        ("import", "flake"),
        ("import", "-"),
    ]
    assert "classified flake: 2 import red(s)" in green.stdout


def test_parallel_appends_keep_every_row_while_reds_are_relabeled(tmp_path):
    """A green rewrites the ledger in place, so an append beside it must neither land in a
    replaced file nor be written over."""
    other_step, other_tree = "d\tT\tother\t0.0\tFAIL\t?\n", "d\tU\ts0\t0.0\tFAIL\t?\n"
    (tmp_path / LEDGER).write_text(LEDGER_HEADER + other_step + other_tree)
    worker = (
        "import sys; sys.path.insert(0, sys.argv[1]); from gate import Ledger\n"
        "for i in range(40):\n"
        "    for ok in (False, True):\n"
        "        Ledger(str(i), 'T').append('s' + sys.argv[2], 0.0, ok)\n"
    )
    running = [
        subprocess.Popen([sys.executable, "-c", worker, str(ROOT), str(n)], cwd=tmp_path)
        for n in range(6)
    ]
    assert [p.wait() for p in running] == [0] * len(running)
    rows = _ledger(tmp_path)
    assert [r[5] for r in rows[:2]] == ["?", "?"], "another step's or tree's red was relabeled"
    del rows[:2]
    for n in range(len(running)):
        assert [(r[0], r[4], r[5]) for r in rows if r[2] == f"s{n}"] == [
            (str(i), *end) for i in range(40) for end in (("FAIL", "flake"), ("pass", "-"))
        ]
    assert len(rows) == 80 * len(running)


def test_a_tree_below_or_outside_a_repository_keeps_no_ledger(tmp_path):
    """A seed tree's rows and tree hash would describe the repository around it."""
    outside = tmp_path / "outside"
    outside.mkdir()
    seed(outside, "ruff-check")
    assert "gate FAILED: ruff-check" in gate(outside, "--only", "ruff-check").stdout
    below = git_tree(tmp_path / "repo") / "ignored" / "seed"
    below.mkdir(parents=True)
    seed(below, "ruff-check")
    assert "gate FAILED: ruff-check" in gate(below, "--only", "ruff-check").stdout
    assert not list(tmp_path.rglob(LEDGER))


def _skipping_tree(tmp: Path, marker: str, addopts: str = "", subdir: str = "tests") -> None:
    """A throwaway suite whose one case skips for `marker`, carrying its own testpaths."""
    ini = '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n'
    (tmp / "pyproject.toml").write_text(ini + (f'addopts = "{addopts}"\n' if addopts else ""))
    (tmp / subdir).mkdir(parents=True)
    (tmp / subdir / "test_seed.py").write_text(
        f'import pytest\n\n\n@pytest.mark.skip("{marker}")\ndef test_seed():\n    pass\n'
    )


def test_an_undeclared_skip_fails_the_pytest_step(tmp_path):
    """pytest exits 0 on a skipped case, so this defect is invisible to the step itself.

    A demotion earns a `.agent/deferred.md` row first, carrying its reason and the
    check that restores it; the gate is what refuses one that arrived without it.
    """
    _skipping_tree(tmp_path, "flaky")
    done = gate(tmp_path, "--only", "pytest")
    assert done.returncode != 0, done.stdout + done.stderr
    assert "undeclared demotion" in done.stdout
    assert "gate FAILED: pytest" in done.stdout


def test_a_declared_resource_gate_still_passes(tmp_path):
    """The control the seed above needs: the step rejects demotions, not every skip."""
    _skipping_tree(tmp_path, f"{SKIP_DECLARATION}seeded weights")
    done = gate(tmp_path, "--only", "pytest")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "pass pytest" in done.stdout


def test_configured_options_cannot_switch_the_skip_report_off(tmp_path):
    """`--runxfail` turns a passing xfail into an ordinary pass, emitting no XPASS line.

    The tally cannot see that one -- the case is counted as passed -- so `-o
    addopts=` is what holds here, and this is the seed that isolates it.
    """
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["tests"]\naddopts = "--runxfail"\n'
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_seed.py").write_text(
        'import pytest\n\n\n@pytest.mark.xfail(reason="flaky")\ndef test_seed():\n    pass\n'
    )
    done = gate(tmp_path, "--only", "pytest")
    assert done.returncode != 0, done.stdout + done.stderr
    assert "gate FAILED: pytest" in done.stdout


def test_a_suppressed_summary_is_caught_by_the_tally(tmp_path):
    """The backstop for whatever else can suppress the detail: a conftest, a plugin.

    `PYTEST_ADDOPTS` reaches pytest past `-o addopts=`, so it stands in here for
    that class -- the tally still reports the skip the summary no longer names.
    """
    _skipping_tree(tmp_path, f"{SKIP_DECLARATION}seeded weights")
    step = next(s for s in steps() if s.name == "pytest")
    done = subprocess.run(
        step.argv,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTEST_ADDOPTS": "--no-summary"},
        check=False,
    )
    assert done.returncode == 0, done.stdout  # a declared skip; only the report is gone
    for trailer in ("", "plugin trailer\n"):  # a trailer must not displace the tally
        complaint = undeclared_demotions(done.stdout + trailer)
        assert complaint is not None and "summary suppressed" in complaint, done.stdout


@pytest.mark.parametrize(
    ("output", "rejected"),
    [
        ("1 skipped in 0.01s\nplugin reports 0 skipped stale jobs\n", True),
        (
            "SKIPPED [1] tests/test_a.py:8: absent: weights\n"
            "2 skipped in 0.01s\nplugin reports 1 skipped stale jobs\n",
            True,
        ),
        ("2 passed in 0.01s\nplugin reports 8 skipped stale jobs\n", False),
        (
            "SKIPPED [1] tests/test_a.py:8: absent: weights\n"
            "1 skipped in 0.01s\nplugin reports 8 skipped stale jobs\n",
            False,
        ),
        (
            "SKIPPED [1] tests/test_a.py:8: absent: weights\n"
            "=== 5 passed, 1 skipped, 2 warnings in 65.01s (0:01:05) ===\n",
            False,
        ),
        ("plugin reports 0 skipped stale jobs\n", True),
    ],
)
def test_only_pytest_terminal_statistics_supply_the_tally(output, rejected):
    assert (undeclared_demotions(output) is not None) is rejected


@pytest.mark.parametrize("suppressed", [False, True])
def test_a_numeric_plugin_trailer_does_not_replace_real_pytest_statistics(tmp_path, suppressed):
    _skipping_tree(tmp_path, f"{SKIP_DECLARATION}seeded weights")
    (tmp_path / "conftest.py").write_text(
        "def pytest_configure(config):\n"
        f"    config.option.no_summary = {suppressed!r}\n\n"
        "def pytest_unconfigure(config):\n"
        f"    print('plugin cache: {0 if suppressed else 5} skipped stale jobs')\n"
    )
    done = gate(tmp_path, "--only", "pytest")
    assert done.returncode == int(suppressed), done.stdout + done.stderr
    if suppressed:
        assert "summary suppressed" in done.stdout
        assert "gate FAILED: pytest" in done.stdout


def test_an_inherited_pytest_addopts_cannot_blind_the_step(tmp_path):
    """`PYTEST_ADDOPTS` reaches pytest past `-o addopts=`, so the step env drops it.

    Green here means the summary survived: leave the variable in and the tally
    outruns what the summary named, which reds this declared skip instead.
    """
    _skipping_tree(tmp_path, f"{SKIP_DECLARATION}seeded weights")
    done = subprocess.run(
        [sys.executable, str(GATE), "--only", "pytest"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTEST_ADDOPTS": "--no-summary"},
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_path_holding_a_colon_still_reads_as_declared(tmp_path):
    """The location ends at its line number; splitting on the first ": " cut inside it."""
    _skipping_tree(tmp_path, f"{SKIP_DECLARATION}seeded weights", subdir="tests/odd: dir")
    done = gate(tmp_path, "--only", "pytest")
    assert done.returncode == 0, done.stdout + done.stderr


def test_non_blocking_runner_still_labels_and_tolerates_a_failure(capsys):
    # M11.3 made every step blocking. The runner keeps the non-blocking branch for
    # the next step that needs it, so the branch stays proved rather than dead.
    assert not [name for name, blocking in INVENTORY if not blocking]
    ok = run(Step("probe", False, [sys.executable, "-c", "raise SystemExit(1)"]), verbose=False)
    assert ok is False
    assert "FAIL (non-blocking) probe" in capsys.readouterr().out
