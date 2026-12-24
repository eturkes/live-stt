"""Locks the law-consistency invariants a tool can decide.

`.agent/spec.md`'s open `Tasks` rows and `.agent/deferred.md`'s rows are one list written twice, so
they drift apart silently; and a rank number moves whenever an earlier row dies, which retargets
every `rank N` reference onto a different unit without touching the referring line. Name the row.

Rank and title are checked as ORDERED PAIRS, not as two independent sets — set membership passes a
swap of two titles between their ranks, which is the drift most likely to survive a reading.

A repo ruling on a template clause is re-read against the template after every refresh, which is
only executable if every ruling keys on bytes a reader can match: a ruling written without its key
goes unchecked, an unquoted prose key cannot be rechecked at all, and a reworded or deleted clause
leaves a quoted key overriding nothing while still reading as live law. All three are silent in
prose and decidable here.

`.agent/spec.md`'s `Intent` outranks the rest, so law that quotes it must quote what it carries: a
unit that renames the thing quoted and leaves `Intent` behind turns the quote false while the
sentence around it still reads as the ask. Both texts sit in the tree, so the comparison is literal
here.

Membership is LITERAL, so this decides that an anchor still occurs, never that it is still its own
ruling's clause — a phrase surviving elsewhere in the template reads as live, and the length floor
only keeps a key off a word that identifies nothing.
"""

from __future__ import annotations

import ast
import io
import re
import subprocess
import tokenize
from pathlib import Path

import pytest
import yaml
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / ".agent" / "deferred.md"
SPEC = ROOT / ".agent" / "spec.md"
RULES = ROOT / ".claude" / "rules"
# The template copies a refresh overwrites whole: rulings key on these alone → the lock is hermetic.
TEMPLATE_FILES = [
    ROOT / "CLAUDE.md",
    *sorted((ROOT / ".agent" / "law").glob("*.md")),
    *sorted((ROOT / ".claude" / "agents").glob("*.md")),
]

_QUEUE_ROW = re.compile(r"^(\d+)\. \*\*(.+?)\*\*", re.MULTILINE)
# How law names a queue row: ``.agent/deferred.md` → *Title*`, which prose wrapping can split across
# a line, so match against whitespace-squashed text rather than the raw file.
_QUEUE_LINK = re.compile(r"`\.agent/deferred\.md` → \*([^*]+)\*")
_RANK_MARK = re.compile(r"\*\*(\d+)\*\*")
# Every checklist item, at any indent, marker or separator. An open row is `- [ ] **N** Title` alone
# on its line; a ticked one is `- [x] <sha> Title` and carries no rank, the queue having renumbered
# once its row died.
_CHECKLIST_ITEM = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+\[.\].*$", re.MULTILINE)
_OPEN_ROW = re.compile(r"- \[ \] \*\*(\d+)\*\* (.+)")
_TICKED_ROW = re.compile(r"- \[x\] [0-9a-f]{7,40} \S.*")
# The open items that are no queue rows, one of each at most: the resume note `pause.md` and
# `pause-now.md` write at the head of the open unit, top-level or as its first sub-bullet, and
# `resume.md` deletes at close; and the finish line `route.md` writes at the head of `Tasks` and
# deletes before its last commit, its close-out commits running this lock through the pre-commit
# hook. The statusline reads the resume note to colour the phase; neither carries a rank, so neither
# pairs.
_NOTE_ROW = re.compile(r"[ \t]*- \[ \] (RESUME|ROUTE): \S.*")
_RANK_REFERENCE = re.compile(r"\branks?\s+\d", re.IGNORECASE)
# A ruling = its tag, the quoted clauses it keys on, its verdict. The opener is found loosely and
# parsed strictly, so a near-miss (curly quotes, a missing arrow, an unknown verdict) fails by name
# instead of escaping the check; prose must not restate the opener, since it would parse as one.
_RULING_OPENER = re.compile(r"template[\s-]*ruling", re.IGNORECASE)
_RULING_TAG = re.compile(
    r'Template ruling: ("[^"]+"(?: \+ "[^"]+")*) → \*\*(RETIRED|ADAPTED|INAPPLICABLE)\*\*'
)
# A verdict outside a tag is a ruling with no key.
_VERDICT = re.compile(r"\*\*(?:RETIRED|ADAPTED|INAPPLICABLE)\b[^*]*\*\*")
_ANCHOR = re.compile(r'"([^"]+)"')
# How law cites the section that outranks it: a backticked `Intent`. A bare one listing the five
# section names attributes no wording and is not a citation. Everything backticked AFTER the
# citation in that sentence is the quotation — what comes before it names the file the section
# lives in.
_INTENT_CITATION = "`Intent`"
_FRAGMENT = re.compile(r"`([^`]+)`")
_SENTENCE_TOKEN = re.compile(r"`[^`]+`|[.!?](?= )")
# Shortest live anchor is 17 chars. A floor keeps a key from resolving on a word like "review",
# which occurs all over both templates and identifies no clause.
_ANCHOR_MIN = 12
_CITATION = re.compile(r"\b[DL]-\d{3}\b")


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _queue_rows() -> list[tuple[str, str]]:
    text = QUEUE.read_text(encoding="utf-8")
    # Zero rows is a closed queue; a numbered near-miss is unread input, not closure.
    malformed = [
        line
        for line in re.findall(r"^[ \t]*\d+[.)].*$", text, re.MULTILINE)
        if _QUEUE_ROW.match(line) is None
    ]
    assert not malformed, f"malformed queue row: {malformed}"
    return _QUEUE_ROW.findall(text)


def _tasks() -> str:
    return SPEC.read_text(encoding="utf-8").split("\n## Tasks\n", 1)[1].split("\n## ", 1)[0]


def _intent() -> str:
    # The heading rides the haystack, so a citation naming the section resolves on the section.
    spec = SPEC.read_text(encoding="utf-8")
    return "## Intent" + spec.split("## Intent", 1)[1].split("\n## ", 1)[0]


def _sentences(text: str) -> list[str]:
    # Punctuation inside the literal quote cannot end its citation's sentence.
    start = 0
    sentences = []
    for hit in _SENTENCE_TOKEN.finditer(text):
        if hit.group().startswith("`"):
            continue
        sentences.append(text[start : hit.end()])
        start = hit.end()
    return [*sentences, text[start:]]


def _scanned_files() -> list[Path]:
    return [*sorted((ROOT / ".claude" / "rules").glob("*.md")), SPEC, ROOT / "README.md"]


def test_open_tasks_pair_every_queue_row_with_its_rank():
    queue = _queue_rows()
    assert [rank for rank, _ in queue] == [str(n) for n in range(1, len(queue) + 1)]

    tasks = _tasks()
    items = _CHECKLIST_ITEM.findall(tasks)
    notes = [m.group(1) for i in items if (m := _NOTE_ROW.fullmatch(i))]
    assert len(notes) == len(set(notes)), f"one RESUME and one ROUTE note at most: {notes}"
    stray = [
        i
        for i in items
        if not (_OPEN_ROW.fullmatch(i) or _TICKED_ROW.fullmatch(i) or _NOTE_ROW.fullmatch(i))
    ]
    assert not stray, (
        "a Tasks row is `- [ ] **N** Title`, `- [x] <sha> Title`, `- [ ] RESUME: …` or"
        f" `- [ ] ROUTE: …`: {stray}"
    )
    rows = [m for i in items if (m := _OPEN_ROW.fullmatch(i))]
    # Every rank mark in the section must head an open row: one on a ticked row, a sub-bullet or
    # the pointer paragraph would otherwise pair by position with a unit it does not name.
    assert _RANK_MARK.findall(tasks) == [m.group(1) for m in rows]
    assert [m.group(1) for m in rows] == [rank for rank, _ in queue]

    for row, (rank, title) in zip(rows, queue, strict=True):
        assert _squash(row.group(2)) == _squash(title), (
            f"Tasks rank {rank} does not name {title!r}: {row.group(2)!r}"
        )


def _check_rule_frontmatter(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return
    name = path.relative_to(ROOT)
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    assert end is not None, f"{name}: frontmatter needs a closing delimiter"
    try:
        frontmatter = "\n".join(lines[1:end])
        # Construction rejects unsupported tags; nodes retain quote styles.
        yaml.safe_load(frontmatter)
        node = yaml.compose(frontmatter, Loader=yaml.SafeLoader)
    except yaml.YAMLError as exc:
        raise AssertionError(f"{name}: frontmatter is invalid YAML: {exc}") from exc
    assert isinstance(node, MappingNode), f"{name}: frontmatter must be a mapping"
    paths = [v for k, v in node.value if isinstance(k, ScalarNode) and k.value == "paths"]
    assert len(paths) == 1 and isinstance(paths[0], SequenceNode), (
        f"{name}: frontmatter needs one paths list"
    )
    assert paths[0].value and all(
        isinstance(p, ScalarNode)
        and p.tag == "tag:yaml.org,2002:str"
        and p.value.strip()
        and p.style in ('"', "'")
        for p in paths[0].value
    ), f"{name}: frontmatter paths must be nonempty quoted strings"


def test_every_template_ruling_keys_on_a_live_template_anchor():
    haystack = re.sub(r"\s+", " ", "\n".join(p.read_text(encoding="utf-8") for p in TEMPLATE_FILES))
    parsed = 0
    # Collected, never asserted per file: a refresh kills anchors in several files at once, and
    # each one hidden behind the first costs another gate run to discover.
    defects: list[str] = []
    for path in sorted(RULES.glob("*.md")):
        try:
            _check_rule_frontmatter(path)
        except AssertionError as exc:
            defects.append(str(exc))
        name = path.relative_to(ROOT)
        # Squashed: prose wrapping splits a tag, and a quoted clause, across lines.
        text = re.sub(r"\s+", " ", path.read_text(encoding="utf-8"))
        rulings = list(_RULING_TAG.finditer(text))
        starts = {m.start() for m in rulings}
        defects += (
            f"{name}: a ruling tag must parse in full: {text[m.start() : m.start() + 80]!r}"
            for m in _RULING_OPENER.finditer(text)
            if m.start() not in starts
        )
        verdicts = {m.start(2) - 2 for m in rulings}
        defects += (
            f"{name}: a verdict outside a ruling tag keys on nothing: {v.group()!r}"
            for v in _VERDICT.finditer(text)
            if v.start() not in verdicts
        )
        for anchor in (a for m in rulings for a in _ANCHOR.findall(m.group(1))):
            if len(anchor) < _ANCHOR_MIN:
                defects.append(
                    f"{name}: key needs a quoted anchor of {_ANCHOR_MIN}+ chars: {anchor!r}"
                )
            elif anchor not in haystack:
                defects.append(f"{name}: ruling keys on a dead clause: {anchor!r}")
        parsed += len(rulings)
    assert not defects, "\n".join(defects)
    assert parsed, "no ruling tags parsed out of .claude/rules/"


def test_every_queue_link_resolves_to_a_live_row():
    """A row dies at its close; a pointer at it does not, and still reads as live law.

    Naming by rank is already banned (below) because a rank retargets. A TITLE cannot retarget, so
    it fails the other way: a pointer naming a closed row describes queued work that no longer
    exists. Rank references and dead titles are the same hole in two directions, and both are
    decidable.
    """
    live = {_squash(title) for _, title in _queue_rows()}
    dead = [
        f"{path.relative_to(ROOT)}: {title.strip()}"
        for path in _scanned_files()
        for title in _QUEUE_LINK.findall(re.sub(r"\s+", " ", path.read_text(encoding="utf-8")))
        if _squash(title) not in live
    ]
    assert not dead, f"law points at queue rows that no longer exist: {dead}"


def test_no_rank_reference_outside_the_queue():
    offenders = [
        f"{path.relative_to(ROOT)}: {hit}"
        for path in _scanned_files()
        for hit in _RANK_REFERENCE.findall(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"name the row, not its moving rank: {offenders}"


def _commit_files() -> list[Path]:
    done = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [Path(p) for p in done.stdout.split("\0") if p and (ROOT / p).is_file()]


def _citation_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    comments = [
        t.string
        for t in tokenize.generate_tokens(io.StringIO(text).readline)
        if t.type == tokenize.COMMENT
    ]
    docstrings = [
        ast.get_docstring(n) or ""
        for n in ast.walk(ast.parse(text))
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return "\n".join([*comments, *docstrings])


def test_repository_surfaces_follow_law(tmp_path):
    # Probe a copy: git's real ignore semantics, independent of local excludes and venv symlinks.
    tmp_path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text((ROOT / ".gitignore").read_text(encoding="utf-8"))
    bulk = {
        ".venv/probe",
        ".venv-host/probe",
        ".scratch/probe.txt",
        "spike/backends/cache/probe.wav",
        "models/probe.bin",
        "transcripts/probe.txt",
        "gate-ledger.tsv",
    }
    retained = {"live_stt.py", "models/README.md"}
    done = subprocess.run(
        ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "--no-index", "-z", "--stdin"],
        cwd=tmp_path,
        input="\0".join(sorted(bulk | retained)) + "\0",
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode in (0, 1), done.stderr
    ignored = set(done.stdout.split("\0")) - {""}
    assert ignored == bulk, (
        f"runtime ignores drifted: missing={bulk - ignored}, extra={ignored - bulk}"
    )

    files = _commit_files()
    retired = [
        p.as_posix()
        for p in files
        if p.is_relative_to("docs") or p.is_relative_to(".agent/contracts")
    ]
    assert not retired, f"retired layout in commit candidates: {retired}"
    live = set(
        _CITATION.findall("\n".join(p.read_text(encoding="utf-8") for p in RULES.glob("*.md")))
    )
    dead = [
        f"{p}: {citation}"
        for p in files
        if p.suffix == ".py"
        for citation in sorted(set(_CITATION.findall(_citation_text(ROOT / p))) - live)
    ]
    assert not dead, f"unresolved rule citations: {dead}"


@pytest.fixture
def law_tree(tmp_path, monkeypatch):
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".claude" / "rules").mkdir(parents=True)
    (tmp_path / "README.md").write_text("# Readme\n")
    (tmp_path / ".gitignore").write_text((ROOT / ".gitignore").read_text(encoding="utf-8"))
    (tmp_path / ".agent" / "deferred.md").write_text("# Queue\n\nNo open work.\n")
    (tmp_path / ".agent" / "spec.md").write_text(
        "# Spec\n\n## Intent\n\nUse SRC n: and TGT n:.\n\n## Tasks\n\n"
        "Queue → `.agent/deferred.md`\n\n## Phase\n\nMAINTAIN — tool\n"
    )
    for name, value in (
        ("ROOT", tmp_path),
        ("SPEC", tmp_path / ".agent" / "spec.md"),
        ("QUEUE", tmp_path / ".agent" / "deferred.md"),
        ("RULES", tmp_path / ".claude" / "rules"),
    ):
        monkeypatch.setitem(globals(), name, value)
    return tmp_path


@pytest.mark.parametrize(
    "plant", ["ignore", "source-ignore", "docs", "contracts", "comment", "docstring"]
)
def test_repository_surface_law_rejects_drift(law_tree, plant):
    subprocess.run(["git", "init", "-q", str(law_tree)], check=True)
    (RULES / "replay.md").write_text("D-014 — deterministic replay.\n")
    code = law_tree / "cer.py"
    code.write_text('# D-014\nmessage = "L-999"\n')
    test_repository_surfaces_follow_law(law_tree / ".scratch" / "clean")
    if plant == "ignore":
        ignore = law_tree / ".gitignore"
        text = ignore.read_text()
        assert text.count("\ntranscripts/\n") == 1
        ignore.write_text(text.replace("\ntranscripts/\n", "\n"))
        expected = "runtime ignores drifted"
    elif plant == "source-ignore":
        with (law_tree / ".gitignore").open("a") as f:
            f.write("\nlive_stt.py\n")
        expected = "runtime ignores drifted"
    elif plant in ("docs", "contracts"):
        path = law_tree / ("docs/probe.md" if plant == "docs" else ".agent/contracts/probe.md")
        path.parent.mkdir(parents=True)
        path.write_text("retired structure\n")
        expected = "retired layout"
    else:
        code.write_text("# L-999\n" if plant == "comment" else '"""L-999"""\n')
        expected = "unresolved rule citations"
    with pytest.raises(AssertionError, match=expected):
        test_repository_surfaces_follow_law(law_tree / ".scratch" / "planted")


@pytest.mark.parametrize(
    "lock",
    [
        test_open_tasks_pair_every_queue_row_with_its_rank,
        test_every_queue_link_resolves_to_a_live_row,
    ],
)
def test_empty_queue_and_tasks_are_consistent(law_tree, lock):
    lock()


@pytest.mark.parametrize("tasks", ["- [ ] **1** Stray", "- [ ] Stray"])
def test_an_empty_queue_still_rejects_a_stray_open_task(law_tree, tasks):
    SPEC.write_text(SPEC.read_text().replace("## Tasks\n", f"## Tasks\n\n{tasks}\n"))
    with pytest.raises(AssertionError):
        test_open_tasks_pair_every_queue_row_with_its_rank()


def test_an_empty_queue_still_rejects_a_dead_link(law_tree):
    (law_tree / "README.md").write_text("See `.agent/deferred.md` → *Closed*.\n")
    with pytest.raises(AssertionError, match="Closed"):
        test_every_queue_link_resolves_to_a_live_row()


@pytest.mark.parametrize("row", ["1. **Unclosed", "1. Plain title", " 1. **Indented**"])
def test_a_malformed_queue_is_not_an_empty_queue(law_tree, row):
    QUEUE.write_text(f"# Queue\n\n{row}\n")
    with pytest.raises(AssertionError, match="queue row"):
        test_open_tasks_pair_every_queue_row_with_its_rank()
    with pytest.raises(AssertionError, match="queue row"):
        test_every_queue_link_resolves_to_a_live_row()


@pytest.mark.parametrize("title", ["a row", "A row."])
def test_tasks_titles_stay_verbatim(law_tree, title):
    QUEUE.write_text("1. **A row**\n")
    spec = SPEC.read_text().replace("## Tasks\n", "## Tasks\n\n- [ ] **1** A row\n")
    SPEC.write_text(spec)
    test_open_tasks_pair_every_queue_row_with_its_rank()
    SPEC.write_text(spec.replace("**1** A row", f"**1** {title}"))
    with pytest.raises(AssertionError, match="Tasks rank 1 does not name"):
        test_open_tasks_pair_every_queue_row_with_its_rank()


@pytest.mark.parametrize("title", ["a row", "A row."])
def test_queue_link_titles_keep_case_and_punctuation(law_tree, title):
    QUEUE.write_text("1. **A row**\n")
    readme = law_tree / "README.md"
    readme.write_text("See `.agent/deferred.md` → *A row*.\n")
    test_every_queue_link_resolves_to_a_live_row()
    readme.write_text(f"See `.agent/deferred.md` → *{title}*.\n")
    with pytest.raises(AssertionError, match="law points at queue rows"):
        test_every_queue_link_resolves_to_a_live_row()


@pytest.mark.parametrize(
    ("sentence", "misquote"),
    [
        ("`Intent` names `SRC n:`; it also names `REMOVED n:`.", "REMOVED n:"),
        ("`Intent` names `SRC n:` and `REMOVED. n:`.", "REMOVED. n:"),
        ("`Intent` names `SRC n:`; it also names `TGT n:`.", ""),
        ("`Intent` names `SRC n:`. Elsewhere `REMOVED n:`.", ""),
        ("`Intent` names `SRC n:`! Elsewhere `REMOVED n:`.", ""),
        ("`Intent` names `SRC n:`? Elsewhere `REMOVED n:`.", ""),
    ],
)
def test_intent_quotes_stay_in_the_citing_sentence(law_tree, sentence, misquote):
    (law_tree / "README.md").write_text(sentence + "\n")
    if misquote:
        with pytest.raises(AssertionError, match=re.escape(misquote)):
            test_every_intent_citation_quotes_live_intent_text()
    else:
        test_every_intent_citation_quotes_live_intent_text()


@pytest.mark.parametrize(
    ("header", "invalid"),
    [
        ('---\npaths: ["live_stt.py"\n---\n', True),
        ('---\npaths: ["live_stt.py"]\n', True),
        ('---\npaths: "live_stt.py"\n---\n', True),
        ("---\npaths: []\n---\n", True),
        ("---\npaths: [true]\n---\n", True),
        ("---\npaths: [live_stt.py]\n---\n", True),
        ("---\npaths: [null]\n---\n", True),
        ('---\npaths: [""]\n---\n', True),
        ('---\nother: ["live_stt.py"]\n---\n', True),
        ('---\n- "live_stt.py"\n---\n', True),
        ('---\npaths: ["live_stt.py"]\npaths: ["tests/*"]\n---\n', True),
        ('---\n!custom {paths: ["live_stt.py"]}\n---\n', True),
        ('---\npaths: !custom ["live_stt.py"]\n---\n', True),
        ('---\n!custom paths: ["live_stt.py"]\n---\n', True),
        ("", False),
        ('---\npaths: ["live_stt.py", "tests/*"]\n---\n', False),
        ("---\npaths:\n  - \"live_stt.py\"\n  - 'tests/*'\n---\n", False),
    ],
)
def test_rule_frontmatter_is_validated_before_rulings(law_tree, header, invalid):
    (RULES / "scoped.md").write_text(
        header + '\n# Law\n\nTemplate ruling: "contracts + tiers" → **ADAPTED** — test clause.\n'
    )
    if invalid:
        with pytest.raises(AssertionError, match="scoped.md: frontmatter"):
            test_every_template_ruling_keys_on_a_live_template_anchor()
    else:
        test_every_template_ruling_keys_on_a_live_template_anchor()


# One plant per firing of the ruling-tag lock: the rule text and the defect it must name, alone.
_RULING_PLANTS = {
    "broken": ('Template ruling: "contracts + tiers" → **REVERSED** — x', "must parse in full"),
    "stray": ("A ruling **RETIRED** without its key.", "keys on nothing"),
    "short": ('Template ruling: "review" → **ADAPTED** — x', "12+ chars"),
    "dead": ('Template ruling: "a clause no copy carries" → **ADAPTED** — x', "dead clause"),
}


def _ruling_failures() -> list[str]:
    with pytest.raises(AssertionError) as hit:
        test_every_template_ruling_keys_on_a_live_template_anchor()
    lines = (s.strip() for s in str(hit.value).splitlines())  # pytest indents a message's tail
    return [s for s in lines if s.startswith(".claude/rules/")]


@pytest.mark.parametrize("kind", _RULING_PLANTS)
def test_each_ruling_tag_defect_fires_alone(law_tree, kind):
    plant, expected = _RULING_PLANTS[kind]
    clean = 'Template ruling: "contracts + tiers" → **ADAPTED** — x\n'
    (RULES / "a.md").write_text(clean)
    test_every_template_ruling_keys_on_a_live_template_anchor()
    (RULES / "b.md").write_text(clean + plant + "\n")
    [failure] = _ruling_failures()
    assert failure.startswith(".claude/rules/b.md: ") and expected in failure


def test_one_run_names_every_ruling_tag_defect(law_tree):
    """A refresh kills anchors in several files at once; one hidden costs one more gate run."""
    dead = 'Template ruling: "{}" + "{}" → **ADAPTED** — x\n'
    (RULES / "a.md").write_text(dead.format("first dead clause", "second dead clause"))
    (RULES / "b.md").write_text(dead.format("third dead clause", "contracts + tiers"))
    (RULES / "c.md").write_text(
        "---\npaths: []\n---\n" + dead.format("fourth dead clause", "review")
    )
    (RULES / "d.md").write_text("\n".join(plant for plant, _ in _RULING_PLANTS.values()) + "\n")
    named = [
        ("a", "first dead clause"),
        ("a", "second dead clause"),
        ("b", "third dead clause"),
        ("c", "frontmatter"),
        ("c", "fourth dead clause"),
        ("c", "'review'"),
        ("d", "REVERSED"),
        ("d", "**RETIRED**"),
        ("d", "'review'"),
        ("d", "a clause no copy carries"),
    ]
    failures = _ruling_failures()
    assert len(failures) == len(named), failures
    for failure, (stem, text) in zip(failures, named, strict=True):
        assert failure.startswith(f".claude/rules/{stem}.md: ") and text in failure, failure


def test_every_intent_citation_quotes_live_intent_text():
    """A citation of `Intent` must quote wording that section actually carries.

    A unit renames what law quotes and rewrites its own prose with it; a rename that stops at the
    edge of `Intent` leaves the citation attributing the new wording to a section that never said
    it. The SRC/TGT rename did that to the lag bullet, inside the sentence forbidding a relabel of
    the ask, and every gate step stayed green because the two texts were never compared.

    The queue joins the scan here: its rows are acceptance contracts and the EN-lag row cites
    `Intent` the same way, while the rank and title locks read it as their source of truth instead.
    """
    intent = _intent()
    misquotes = [
        f"{path.relative_to(ROOT)}: {fragment}"
        for path in [*_scanned_files(), QUEUE]
        for sentence in _sentences(re.sub(r"\s+", " ", path.read_text(encoding="utf-8")))
        if _INTENT_CITATION in sentence
        for fragment in _FRAGMENT.findall(sentence.split(_INTENT_CITATION, 1)[1])
        if fragment not in intent
    ]
    assert not misquotes, f"law quotes Intent wording that Intent does not carry: {misquotes}"
