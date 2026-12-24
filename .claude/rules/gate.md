---
paths: ["gate.py", "tests/test_gate.py", "tests/test_law_consistency.py", ".agent/spec-lint"]
---

# Gate checks — mechanics, coverage limits, firing records

The law each check enforces lives in `toolchain.md`; this file holds how each check fires and where
it stops seeing.

## Steps

**Every step ships the input that fires it, and the gate runs those inputs on itself.**
`tests/test_gate.py` seeds one defect of each step's own class into a throwaway tree and asserts
`gate FAILED: <step>` — pytest an `assert False`, ruff-check an `F401`, ruff-format bad spacing,
pyright and pyright-tests `x: int = "s"`, secrets an AWS-shaped key, import a module that raises.
The seeds ride the pytest step, so a green gate is simultaneously its own positive control: a step
that stopped being able to fail turns the gate red instead of quietly green. The skip rule seeds
four more pytest trees: `@pytest.mark.skip("flaky")`, the same tree under `addopts = "--no-summary
--runxfail"`, a `PYTEST_ADDOPTS`-suppressed summary the tally still catches, and a
declared-`absent:` twin as the positive control — without that twin, a check that flagged EVERY skip
would pass the seed. A path holding `": "` is locked too, since the location ends at its line
number. One scope hole that seeding cannot see gets its own lock — the seeded tree holds a single
root-level file, so an over-grown exclusion would still catch it while the real tree went unscanned
→ `test_secret_scan_reaches_the_real_tree` pins production, a nested file, a dotdir file and, of
`models/`, the tracked README alone (user ruling 10-16). **The scan reads git's list (tracked + untracked-unignored)
only at a repository's top level** (`git rev-parse --show-prefix` empty) and walks minus
`SCAN_SKIP_DIRS` anywhere else: below the top level git lists nothing ignored, so a seed tree under
`.scratch/` would scan nothing and its seed would go vacuous. Three locks hold that split — a
throwaway repository's list (deleted, ignored and evidence-JSON files out), the seeded key reddening
through git's list beside an ignored copy that does not, and a seed tree under an ignored directory
still reddening — each red under its neutralization (always walk, git below the top level, deleted
or ignored files kept, untracked dropped, evidence JSON kept). **Coverage limit unchanged in kind:
an ignored file holding a key is out of scope by design — a commit cannot carry it.**

The pytest step runs on `PYTEST_WORKERS`=6 pytest-xdist workers (serial ~39 s → ~24 s on this host;
per-test outcomes compared as junit maps, identical: 1229 pass + 1 skip, before the GPU golden) — seed trees included, so
every seed fires through the parallel runner. It runs `-rsxX` and `gate.py`'s
`undeclared_demotions` reads the summary. **The step
owns its effective options, because `--no-summary` and `--runxfail` each empty that input in
silence:** `-o addopts=` drops project-configured ones, `PYTEST_ADDOPTS` is stripped from the step
env, and the closing tally is cross-checked against what the summary named, so whatever else
suppresses the detail turns the step red instead of quiet. The tally comes from the LAST complete
pytest terminal-statistics record: outcome counts + duration, optional separators + long-duration
clock. A count-bearing plugin trailer does not qualify; a missing record fails closed. Committed
numeric-trailer seeds exercise false-green (hidden detail + a zero-count trailer) and false-red
(declared skip + inflated trailer) through the real gate, with direct grouped-count + clean twins.
Restoring substring selection from a `cp` snapshot reddens both real seeds and five direct controls,
restored green. **Coverage limit:** this is syntax attribution, not authenticated reporter data — a
plugin forging a whole pytest-statistics record is indistinguishable here. Unknown report formats
fail closed rather than claiming a clean run. **Other coverage limits, loud or
out of reach rather than silently green:** the checker reads emitted `SKIPPED`/`XFAIL`/`XPASS`
lines, so a DELETED case and a demoted tier leave no trace and stay under the row law alone;
in-tree pytest configuration outranks it, since a `conftest.py` setting `config.option.runxfail`
reconfigures pytest itself, and the repo's one conftest sets no option; and a directory named with a
`:<digits>: ` inside it false-REDS a declared skip, pytest's `location: reason` line being genuinely
ambiguous there.

**`tests/conftest.py` drops git's own environment** (`git rev-parse --local-env-vars`) before any
test imports. A commit from a linked worktree exports `GIT_DIR` + `GIT_INDEX_FILE` to the pre-commit
hook, and the suite's `git init` / `add` / `commit` fixtures then write into the committing
repository: a `seed` commit on its branch and `core.bare = true` in the config every checkout shares,
which fails each later git command there (repair: `git config core.bare false`, then `git reset` the
branch off the `seed` commit). Lock: `test_a_hooks_repository_is_out_of_the_fixtures_reach` runs a
git fixture under such an environment and compares the repository's bytes; red without the conftest.

Two locks own the `ruff-format` Markdown scope: `test_the_format_step_reaches_a_markdown_code_block`
seeds a misformatted block and demands `gate FAILED: ruff-format`, and
`test_the_upstream_files_stay_out_of_the_format_step` copies production's own `pyproject.toml` into
the tree, so the carve-out under test is the shipped one: a misformatted block in one file of each
template copy passes, `doc.md` + `.claude/rules/doc.md` twins redden. Neutralized: either new pattern
dropped, every `.md` excluded, all of `.claude/` excluded → each red.

**The step ledger** (`toolchain.md` owns the law). `Ledger.append` writes one row per step run
under an exclusive `flock`, the header once on an empty file, so the fast gate's parallel `--only`
runs serialize; `open_ledger` hashes a bare `git add -A` into a scratch copy of the index — an
`:(exclude)` pathspec naming the gitignored ledger makes `git add` exit 1 once the ledger exists —
and returns None off a repository's top level.
`test_each_step_run_lands_a_ledger_row_naming_the_tree_it_graded`'s oracle is a real commit's
`HEAD^{tree}` after two reds and a pass, then `--classify` with and without `--only`;
`test_a_tree_below_or_outside_a_repository_keeps_no_ledger` holds the top-level rule. Neutralized
from a `cp` snapshot of `gate.py`, each reddens its lock and restores green: no append, the prefix
check dropped, `--classify` ignoring `--only`, the hash taken from the staged index, no header, no
red listing.

**The refusal** (`main`) counts unclassified reds whose `tree` differs from this run's, before
`steps()` runs any; `Ledger.append` of a green labels the same step's `?` rows on the same tree
`flake`. Every read and write goes through `locked_rows`, one exclusive `flock` over a rewrite in
place. Three locks: `test_an_unclassified_red_stops_a_run_on_any_other_tree` (refused for the red's
step, another step and the full gate, no row landed; `--classify` reopens),
`test_a_green_on_a_reds_own_tree_classifies_that_red_flake` (its seed reads an ignored file, the
one input that changes a verdict on an unchanged tree) and
`test_parallel_appends_keep_every_row_while_reds_are_relabeled` (6 processes × 80 appends, half of
them relabeling). Neutralized from a `cp` snapshot, each reddens its lock and restores green:
refusal off, refusal on the own tree too, refusal printed but not returned, relabel off, on a red,
of any step, of any tree, unprinted, no `flock`, temp file + rename in place of the rewrite.
**Coverage limits:** `tree` names committable files alone, so a red that turned green because the
accelerator prelude, `.venv` or the weights changed is labeled `flake` wrongly → correct that
row's class in the file; without a ledger (off a repository's top level, or a failed tree hash, which prints) nothing is
refused; a row is written after its step ends, so a killed run leaves its step unrecorded.

Each step prints its wall-clock and the run its total; the pytest step runs `--durations=5` and
`slowest_tests` prints that block on a green run (`-v` and a failure print the whole output).
`test_a_green_run_prints_each_wall_clock_and_the_slowest_tests` locks all three, proven red by
neutralization from a `cp` snapshot of `gate.py`: the step clock, the slowest block, the total and
the `--durations` flag each reddened it, restored green. **Coverage limit: pytest hides durations
under its 5 ms `--durations-min` floor**, so an all-fast suite prints no block — the seed sleeps
50 ms for that reason.

`spec-lint` runs `.agent/spec-lint` through `sh`, the template's shape check, a copy each refresh
replaces whole (`orientation.md`). Its seed ends a minimal spec on the phase line `MAINTAIN: …`, and
`test_the_spec_lint_step_reads_the_phase_line` demands the finding text, with a clean twin as the
positive control. Neutralized from a `cp` snapshot of `gate.py`, the step as `true` reddens both
tests and as `sh -c 'exit 1'` reddens the twin. The pre-refresh `.agent/spec.md` drew 6 findings:
the Phase line-1 form, 13 Phase history lines, and the three-line `Tasks` pointer (three non-row
lines plus a last line without the pointer). The template's fence rule skips a fenced block as
Markdown reads it: a closer repeats the opener's character at least as long, and a backtick line
whose info string holds a backtick opens nothing. Against the copy before it, on scratch specs
under gawk and mawk: four defect plants fire on both — the seed's Phase line, a bad Phase line after
an ordinary closed fence, an unclosed fence swallowing the later sections, and a bad Phase line
after a backtick line that opens nothing, where the old copy named missing sections instead — and
three valid twins the old copy reddened pass: a heading-like line inside a four-backtick fence or
inside a tilde fence that a backtick line cannot close, and valid sections after the backtick line
that opens nothing. The `Tasks` pointer = a top-level line that is no task row: a last row naming
`.agent/deferred.md` and an indented sub-line naming it each redden the step where the copy before
passed both, a `Tasks` without any pointer reddens both copies, and the clean twin passes both, under
gawk and mawk.

## Law locks (`tests/test_law_consistency.py`)

Pairing is checked ORDERED because independent rank/title membership passes a swap of two titles;
that swap and the `at rank N` evasion form are both proven red by mutation, restoring from a `cp`
snapshot rather than `git checkout` (L-022). The `Tasks` port is proven red the same way on a swap,
a dropped row, a renamed or run-on title, a stray rank mark, a ranked or sha-less ticked row, an
unranked, indented or two-space/tab-separated open row, a second, ticked, empty, colon-less or
ranked resume note and a missing header, with a legal `- [x] <sha>` row and a top-level and an
indented resume note as the positive controls. The two notes, planted from a `cp` snapshot of
`.agent/spec.md`: a top-level and an indented `- [ ] ROUTE: …` row and one beside a resume note
pass; a second, ticked, empty, colon-less or ranked ROUTE row stays red, as do a second resume note
and a stray open row. An empty queue pairs with pointer-only `Tasks`; the two queue readers reject
numbered malformed rows rather than using nonemptiness as a parse witness. The committed empty-tree
controls still reject ranked and unranked stray open tasks and a dangling link. Restoring the two
nonempty assertions from a `cp` snapshot reddens both empty-tree readers; restored, both pass.
Title matching squashes whitespace alone: case and punctuation stay significant in both Tasks and
queue links. Committed near-misses change one letter's case or append one period beside an exact
positive twin; restoring case-folding + trailing-period stripping from a `cp` snapshot reddens all
four, restored green.

The third, the queue-link lock, is mutation-proven red by planting a pointer at *Maintenance +
security pass*, a row closed long before, into a rules file from a `cp` snapshot (L-022).

None of the five locks needs a seeded fixture — the tree itself was the firing input, red on two
renamed spine titles, three rank references (one already retargeted onto the wrong unit), one
prose-keyed row whose clause upstream had long dropped, and one pointer at a closed queue row. The
fifth fires on a citation of role tags that Intent no longer carries, restored from a `cp` snapshot:
the lag bullet of `translation-leg.md` as it stood before Intent took the role grammar quotes the
two pre-role tags, and it reddens naming both. Prose must not restate that example either, this file
being scanned too. Citation scope crosses semicolons and ends at `.`, `!` or `?` followed by a
space, outside backticked fragments; punctuation within a fragment stays inside its literal quote.
Committed seeds put an absent fragment after a semicolon and across an internal period, beside live
semicolon + separate-sentence twins. Restoring the old delimiter split from a `cp` snapshot reddens
four controls, restored green. Abbreviations remain lexical sentence boundaries, not a natural-language
parser; this check decides the explicit backtick citation grammar alone.

The fourth holds the ruling tags. Mutation-proven red, each mutant planted from a `cp` snapshot and
restored (L-022): a dead anchor, a short anchor (`review`), curly quotes, an unknown verdict, a
suffixed verdict (`ADAPTED — split`), a missing arrow, a capitalised and a hyphenated opener, a
keyless bold verdict, the opener restated in prose, an anchor only the user-level file once carried,
the pre-move capitalisation of the prototype clause, an anchor only the user-level teammate law
carries, a clause reworded inside a `.agent/law/` copy, and a rules dir yielding no tags. The
haystack is the repo's own template copies alone (`CLAUDE.md`, `.agent/law/`, `.claude/agents/`), so
no anchor rests on a user-level file that changes outside the repo; dropping `.agent/law/` from it
reddens the lock and the three valid frontmatter twins.

**One failure names every ruling-tag and frontmatter defect across all rules files**, since a refresh
kills anchors in several at once and each hidden one costs a gate run. `_RULING_PLANTS` = one plant
per firing (broken opener, keyless verdict, short anchor, dead anchor), each alone beside a clean
twin; ten defects over four files must all be named, in file order. Neutralized from a `cp` snapshot:
each check off reddens its own plant, asserting inside the file loop or raising the frontmatter
error at once reddens the ten-defect test. A broken tag whose verdict is a live one is named twice,
as an unparsed opener and as a keyless verdict.

The same loop validates each rule's optional frontmatter through the existing dev stack's PyYAML
safe loader + node parser: a delimited mapping, one `paths` sequence, nonempty quoted string globs.
Construction rejects unsupported tags; nodes preserve quote styles. Bare rules stay valid. Committed
malformed-YAML, missing-delimiter, wrong-type, empty/unquoted-value, duplicate-paths and unsupported-tag
plants each fail with their rule's path; bare, flow-list and block-list twins pass. Neutralizing the
validation call from a `cp` snapshot reddens all fourteen bad-header cases, restored green. Scope
selection and glob meaning stay judgment; this schema checks syntax, types and the quoted-glob
convention, not whether a valid pattern names the intended files.

## Repository surfaces (`tests/test_law_consistency.py`)

One supplemental lock bundles three stable structural laws under the existing pytest step:

- Git probes a copy of `.gitignore` in a fresh repository with user excludes disabled. Seven runtime
  paths must be ignored, the step ledger among them; `live_stt.py` + `models/README.md` must stay
  visible. This avoids walking bulk or traversing a real venv symlink. Committed plants remove the
  transcript ignore and add an app-source ignore, each beside a clean twin; dropping the ledger's
  ignore from a `cp` snapshot of `.gitignore` reddens it (`missing={'gate-ledger.tsv'}`), restored
  byte-equal.
- Git's tracked + untracked-unignored file list contains neither `docs/` nor `.agent/contracts/`.
  Both retired paths have their own committed plant; deleted files and ignored scratch are outside
  the candidate set. The check decides those named structures, not whether a future module boundary
  is cohesive.
- Python comments + module/class/function docstrings cite only D/L ids present in rule text.
  Tokenization + AST extraction leave ordinary string data alone. Committed comment + docstring
  plants cite an absent id; their clean twin cites a live id while carrying the absent spelling as
  string data. Membership alone cannot decide that an id names the right rule or that a rule still
  owns its meaning.

Each predicate is neutralized separately from a `cp` snapshot: its two planted cases redden while
their clean twins stay accepted; restoration is byte-equal and all six plants pass again. These
checks cover the listed repo surfaces, not every mechanically decidable clause in template prose.
