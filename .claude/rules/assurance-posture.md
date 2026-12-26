# Assurance posture

This file owns what assurance the repo actually runs. Each ruling on a template clause below is a
ruling tag keyed on that clause's text (`orientation.md`); where the template and a rules file
disagree, the rules file wins.

**User ruling: personal tool, not an industrial product** — the apparatus reached ~11,100 lines
around a 2,108-line tool and was cut with zero production change (`becc22b`, L-032). Verification =
`python gate.py` (8 blocking steps, invocation → `toolchain.md`) + `replay.py` goldens +
`tests/eval_cer.py` on demand. A unit closes when its acceptance holds under the gate and, where the
unit touches decode quality, a CER number the commit body records.

**Verification integrity binds every check here.** Template ruling: "it lives where `Artifacts`
records it" + "a disposable prototype retires at close" + "a prototype runs under `.agent/law/early.md`"
→ **INAPPLICABLE** — no prototype exists, the CLI itself having been the inspectable artifact since
its first commit → `Artifacts` records no prototype entry, nothing retires, and the carve-out
licenses nothing; a scope routed later to PROTOTYPE or ITERATE takes the template default. Three
things verification integrity fixes locally:

- Template ruling: "A test counts once seen red on the unfixed revision" → **ADAPTED** — **a test
  counts once seen RED, and L-022 neutralization is the witness.** The fix is still uncommitted when
  the lock is written, so "the unfixed revision" is the working tree with the fix neutralized and
  restored from a `cp` snapshot — never `git checkout`, which reverts the fix itself and re-runs the
  un-fixed baseline for every later mutant. The commit body records the mutation and the command
  that reddened. A `tester` suite written before its fix exists counts by its red-first run on the
  pre-unit revision, the real unfixed code (user ruling); a red against a stub proves only that the
  test runs, so such a test takes L-022 once the fix lands. A test pinning behavior that already
  passes has no unfixed revision → `.agent/law/late.md`'s `Engineering` credits it by the stack's
  mutation tool, as written (user ruling): tool-picked mutants over the files the test imports or
  calls, scope + command + every survivor in the commit body. Hand-picked L-022 mutants never credit
  such a pin. Each survivor takes a ruling against the unit's queue row from someone other than the
  test's author — a `reviewer` inside the unit, or the user.
- Template ruling: "a threshold, case or gate changes only in its own unit" → **ADAPTED** —
  **the grading check is FIXED for the unit running under it.** Its own unit = a funded
  `.agent/deferred.md` row whose acceptance names the move, so a threshold, case or gate moves only
  there, the commit body carrying the evidence that the check errs against the contract plus the
  original check's firing. A mid-unit wish to move one becomes that row, its evidence written in at
  deferral time; funding it is the user's call. The graders this holds: the `replay.py` goldens, `gate.py`'s step inventory,
  `test_backpressure.py`'s `AUDIO_HEADROOM_S` and `SEGMENT_QUEUE_MAX` bounds, the
  `CAPTION_REPEAT_*` locks, the retention CER 0.0532 (whisper-ja-760M; turbo read 0.0609) a decode change must re-derive, and every
  `eval_*.py` threshold that exits or raises — `eval_cer.py`'s `MAX_CER` 0.15 and
  `MAX_EXCESS_DEL_RATE` 0.04, `eval_long_form.py`'s `SURFACE_BUDGET` 0.10, `eval_backpressure.py`'s
  bounds. Read that list as a starting point and check the script: where an evaluator only REPORTS,
  moving its number is a claim to re-measure rather than a grader to escape.
- Template ruling: "A skipped, xfailed, deleted or tier-demoted case" → **ADAPTED** — **a skip is a
  demotion unless a resource is absent, and `gate.py` decides which** — a resource gate opens its
  reason with `absent: ` and keeps its case live with no row, an xfail fails outright
  (`toolchain.md`). Writing that prefix is the declaration itself, not an L-032 escape; the escape
  is a demotion, and that is exactly the moment its queue row is owed, first: its reason + the check
  that restores it. A deleted case and a demoted tier leave no trace the gate reads → both stay
  under that row law alone. `green` names the checks run AND passed, with skipped, not-run and missing ones named or
  `none`.

Template ruling: "Each contract predicate over the input domain" + "also a coverage-guided fuzz
target" → **ADAPTED** (user ruling 11-04) — forward-binding: a contract predicate a unit writes from
now on gets a property-based test, its generator seed fixed in the test so a red reruns from
committed state; the suite's seeded `random.Random` generators with oracles stand as written. No
fuzz target exists, because the repo writes no parser, decoder, deserializer or native code: room
audio, the untrusted input (D-017), reaches repo code as stdlib-parsed JSON
(`CodexTranslator._read_loop`), stdlib `wave` frames + libsndfile-decoded Opus (`replay.py`, a
third-party decoder, not repo code) and typed text through the `_CONTROL_CHARS` sinks — typed logic
a property test covers. The fuzz half binds the first unit that writes its own parser, decoder or
native code. The two untrusted-input sites' property tests: `tests/test_line_grammar.py` (the
`_CONTROL_CHARS` sinks) + `tests/test_translator.py` (`_read_loop`).

**L-004 — a person, a room and a plug are agent-unverifiable; the capture path and a real terminal are not.**
`tests/eval_live_session.py` drives the shipped CLI on the host, through a virtual microphone and a pty. A change
touching `sd.InputStream`, `audio_callback`, shutdown, the terminal or a level's startup → run the sessions it
reaches, at a time the user names (they take his audio defaults + the NPU for ~30 s each), and close with a "**Did
not verify (L-004)**" list naming what stays his: how the delay feels, voices in a real room, a mute key, a pulled
plug, real headphones, a real call, multi-hour behaviour; never claim "done" without it. The procedure those items
point at is `live-smoke.md`. Template ruling: "Runnable change
→ run the real app by its recorded command" → **ADAPTED** — a change reaching the live audio path is
driven through `replay.py` (the real `worker` on a WAV, D-014), the CLI invocations that need no
mic (`--list-devices`, parse-time errors) and those host sessions; the rest goes on that list.

**L-031 — size work by the decisions it forces, not by its line count.** Measured over six closed
M11 units: Spearman **-0.395** between insertions and context cost, and the extremes invert — the
smallest unit by lines overran its window, the largest was the cheapest. The predictor is decisions
ORIGINATED inside the work: a unit whose whole surface was enumerated before it started is cheap; one
that hits unmapped collisions at the gate is not. Rule: one independently closable deliverable at a
time, split when a piece would force more than a couple of its own design rulings, and never write a
"close on partial acceptance if you run out of room" clause — that relabels a known overrun as a plan.

**L-032 — keep assurance proportional to the artifact; measure the ratio periodically.** Ask what
re-checks a defect for free and at what cost (`.agent/law/late.md`'s assurance tiers): for a single-user
tool a fast suite, a replay golden answering "did the output change", and an on-demand scoring
script cover it, while provenance machinery costs more than the defects it catches. The tell was
mechanical and visible three units before it was acted on — **the contract fingerprint needed a
hand-written, individually-pinned migration clause in three consecutive units**, each waving through
a legitimate code change. *A guard that must be escaped every time it fires is not a guard.* The cut
deleted 21,038 lines and took the suite from 466 tests / 48 s to 207 / 14.6 s with zero production
change.

L-032 binds the items retired below alone: the review ledger `.agent/review.md` and the review pass
it carries bind as `.agent/law/late.md` writes them (user ruling).

Retired — never reintroduce:

- Template ruling: "contracts + tiers" → **ADAPTED** — `.agent/contracts/` retired → a unit writes
  no contract file: **the acceptance contract IS its row in `.agent/deferred.md`**, its tier
  declared there, its outcome the commit body. Close appends no verdict table to the row and tags
  no `archive/…` ref; a `tester` or `reviewer` brief cites the queue row as its contract.
- Contract fingerprints · claim registries · mutation matrices. A mutation-tool run the template
  clause asks for is no matrix: its record is the commit body.
- A separate project-memory file under `.agent/` → its law lives in these rules files, which reach
  MAIN and every teammate on their own. The attached set is **`.agent/spec.md` alone**: a MAIN-owned
  mutable ledger written mid-session, so it stays attached rather than moving here, where a frozen
  snapshot would read as current. Closed-milestone detail lives in `.agent/archive/` and the
  deferral queue in `.agent/deferred.md` — both committed, outside the attached set, read on demand.
  Neither is project memory: the queue is a monotonic funding list, so attaching it would make it a
  permanent growth term on every context.

`CLAUDE.md`'s `Teammates`, `.agent/law/late.md`'s `Teammate depth` + the `.claude/agents/` roles own
the fits; this repo adds no teammate mandate (user ruling) — `scientist` and `reviewer` included,
each dispatched per its fit. A brief whose teammate runs whisper names that teammate as the NPU
holder (`toolchain.md`: two compiles on one cache corrupt it). Template ruling: "A MAINTAIN
request's closing diff reaching `kernel` code, a public interface or persisted data → one `reviewer`
covering every lens" → **ADAPTED** — where a diff earns review (a fit per case, never a repo
mandate, that trigger included; user ruling), the `reviewer` runs inside the unit that authored it
rather than over the request's closing diff, at the template's count. The lenses =
`.agent/law/late.md`'s code diff lenses (`Review`) for code, plus correctness/spec, claim soundness,
guarantee-vs-claim gaps, verification integrity and `CLAUDE.md` + `.agent/law/` conformance.

Template ruling: "one row per check × target" → **ADAPTED** — each report (review-termination rule +
evidence bar: `.agent/law/late.md` `Review`) fixes the check set before reading the diff, then folds
it into **one table of COMPOUND risk-ranked rows**, each carrying its subchecks: adjudicate every
subcheck, and route whatever a tool can decide into `gate.py` rather than a review row. The table's
size follows the check set — a check set too large to read as one table means the unit is oversized
(L-031) → report that and let MAIN split it.

`<window>` in a recorded gauge reading = the loop's compaction trigger, its occupancy = the latest
assistant `usage` sum; `/240K` in every gauge M11-M13 recorded, `/273K` in the later ones, and the
raw `/1M` for MAIN before the trigger became the denominator. Compare units by absolute K; the
percentage is denominator-relative. **Size by WORK above the fresh-session baseline, never by a
`main=` total**, because the baseline moves with the attached state while the work does not. The
analogs = the last three closed M-series units: **106K / 121K / 130K** of work (`main=` 181K / 196K
/ 205K less a ~75K baseline that carried 182 KB attached) against bottom-up estimates of 92K / 100K
/ 40K → ratios 1.15 / 1.21 / 3.25, the outlier being the SMALLEST unit by estimate, where the small
denominator makes the ratio noise and the absolute 130K is the signal. Size a new unit bottom-up
against those work figures, never against a literal written here. **A fresh MAIN session opens at
~47K** (47,334 = 47,328 cache-create + 0 cache-read + 2 input + 4 output) over 95.6 KB attached
— the user-level instruction file 11.9 KB, `CLAUDE.md` 16.2 KB, `.agent/spec.md` 29.0 KB, the three
bare rules files (`orientation.md`, `assurance-posture.md`, `toolchain.md`) 38.5 KB. That is a
print-mode session: an interactive one's first request read 51.5K, its pasted body included, and
`.agent/law/late.md` adds 13.9 KB at orientation. Re-measure once that set moves by ~10 KB, a
smaller move being a few K tokens against work figures of 100K+: on a clean tree at the repo root,
`claude -p "Reply with the single word OK." --output-format stream-json --verbose` → sum the
assistant `usage` fields, plus `wc -c` over the set.
MAIN's trigger sits far past any unit here, so the budget that binds is a teammate's: a brief's
bottom-up work plus that teammate's own opening baseline (unmeasured here) must land under that
teammate's context hand-off point.
