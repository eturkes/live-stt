# live-stt — deferral queue

The funding menu, read on demand. Unattached → `.agent/spec.md` stays the sole attached state, and
its `Tasks` = one open `- [ ]` row per row below, same rank and title, then the pointer here. Rank =
funding order. Acceptance is written at deferral time while the evidence is fresh, and the funded row
is that unit's whole contract (`assurance-posture.md`). A `steered/maintain.md` Queue body names
the rows it funds, and the `auto/maintain.md` Queue body funds every row in rank order; closing a
row deletes it from this file and from `.agent/spec.md`'s `Tasks` in one
commit. `tests/test_law_consistency.py` locks that pairing and rejects naming a row by `rank N`
anywhere else, since a rank retargets onto a different unit the moment an earlier row dies.

1. **Live-mic validation pass** — user-only (L-004): M14's `_respawn` arm, the degrade marker and
   the SIGHUP shutdown have never met a mic (`_probe` has); standing debt = `live-smoke.md` items 1,
   3, 4 (latency feel), 7 (Ctrl+C mid-decode), 8 (`-o`), 9 (quiet far speech + empty room), 10 (GPU
   mode), 11 (`--playback` in a real call) and a multi-hour soak.
   **Accept:** the user runs `live-smoke.md` and reports; each item lands verified or defective.

2. **Playback leveling across digital silence** — `--playback` hears EXACT zeros whenever nothing
   plays, and `LeveledVad` admits no window <= `VAD_LEVEL_FLOOR_DBFS`, so its 10 s history never
   ages and a quiet talker after a loud one is heard at the loud one's gain 1.0: live, 5 quiet CV
   clips (speech p90 −37..−43 dBFS) between loud ones with 10 s zero gaps, 3 plays each — cv489 lost
   whole, cv894 lost `先月`, cv904 gained `はい。`; loud clips kept every caption, none landing past a clip's 4 s tail. Every arm tried
   trades quiet against loud (`asr-pipeline.md`); `LeveledVad` is a user ruling → the fix
   needs the user's ruling first. Tier `kernel` (decode-quality mechanism, no downstream re-check).
   **Re-open condition (user ruling):** a real call recorded with `--save-audio` (`live-smoke.md`
   item 11) holds digital-silence runs between talkers (exact zeros at capture; ~−240 dBFS
   decoded from the Opus recording) — the regime this row fixes; until then the row
   waits, unfunded.
   **Accept:** a playback-mode-only change (mic path byte-identical by construction: the replay
   goldens and retention CER 0.0532 unmoved) recovers cv489, cv894 and cv904 in
   `tests/eval_playback_silence.py`'s shipped arm with no loud clip losing a character against
   today's shipped arm, confirmed by one `tests/eval_playback_routing.py --e2e probe` and one
   `--e2e pinned` run; the user rules the shape before it ships.

3. **Python 3.15 interpreter** — `.python-version` pins `3.14` while CPython 3.15.1 is the latest
   release: onnxruntime publishes no cp315 wheel at its latest release (1.32.0); openvino and
   openvino-genai publish one only from 2026.5.0, above the wheel cap
   (`.agent/deferred.md` → *OpenVINO past 2026.4 re-qualified*); sherpa-onnx only from 2.0, a major
   version past the lock's 1.13.
   **Accept:** every package in `uv.lock` resolves a cp315 wheel → `.python-version` 3.15, `.venv`
   re-synced, `tests/fetch_fleurs_parallel.py` rerun so its Python stamp re-qualifies on a
   byte-identical rebuild, the full gate green under the accelerator prelude with zero skips,
   retention CER 0.0532 re-derived on the NPU.

4. **Export recipe at the latest transformers and Python** — `models/README.md`'s whisper-ja-760M
   export pins `transformers==4.57.6` in a Python 3.13 venv. optimum-intel 2.3.0 (the latest)
   caps `transformers<5.16` against transformers 5.24.1; under optimum-intel 2.2.0's cap
   (`<5.6`) the newest admitted, 5.5.4, exported a model whose retention hypothesis differs from
   the shipped weights' by one inserted `。` (CER 0.0532 either way). Under Python 3.14
   optimum 2.3.0's exporter raises `TypeError: NormalizedConfig.__init__() got multiple values for
   argument 'allow_new'` (a `functools.partial` class attribute binds as a method from 3.14 on).
   The pinned recipe decodes byte-identically to the shipped weights on 150 + 150 FLEURS clips and
   on retention.
   **Accept:** each unblock moves its own pin — an optimum-intel release admitting the latest
   transformers moves `transformers==`, an optimum stack running under the latest Python moves
   `--python` — once an export under the moved pin into scratch, run through
   `tests/eval_asr_screen.py --arms fleurs,retention --device NPU` (private `OPENVINO_CACHE_DIR`),
   decodes every hypothesis byte-identically to the shipped weights; any differing hypothesis → a
   re-export ruling for the user with the D-016 JA legs re-measured.

5. **Ruling-tag lock reports every dead anchor** — `tests/test_law_consistency.py`'s
   `test_every_template_ruling_keys_on_a_live_template_anchor` asserts inside its per-file loop, so a
   template refresh that kills anchors in two rules files names only the first: the refresh that
   reworded the closing-diff review and portability clauses failed on `assurance-posture.md` alone,
   `toolchain.md`'s dead anchor surfacing only through a scratch run of the test's own regexes. Each
   hidden anchor costs one more gate run to discover. Tier `kernel` (a gate lock; nothing downstream
   re-checks it).
   **Accept:** one run of the lock names every broken opener, stray verdict, short anchor and dead
   anchor across all `.claude/rules/` files — a dead anchor planted in two files at once, both named
   in one failure — and each of the four firings still fires alone on its own planted input (L-022).

6. **Queue rows declare their tier** — `assurance-posture.md` makes a unit's queue row its acceptance
   contract, "its tier declared there", and `.agent/law/late.md`'s `Teammate depth` assesses a unit's
   depth with its tier; three open rows carry none, so a session funding one opens without the depth
   decision. Tier `docs` (queue prose; a consistency pass re-checks it).
   **Accept:** every open row in this file declares `Tier kernel|data|docs` with the reason that
   decides it (where a defect is re-checked, at what cost); a user-only row states its tier or that
   none applies.

7. **Fresh-session baseline re-measured** — `assurance-posture.md` records a fresh MAIN session
   opening at ~47K over 99.8 KB attached (user-level instruction file 10.9 KB, `CLAUDE.md` 34.8 KB,
   `.agent/spec.md` 22.3 KB, the three bare rules files 31.9 KB) and orders a re-measure whenever
   that set moves; the set now reads 11.9 / 16.2 / 29.2 / 37.9 KB (`wc -c`) while the recorded
   figures still describe the old set, so the baseline a work figure subtracts from a `main=` total
   is unmeasured for today's set, as is the 13.9 KB `.agent/law/late.md` MAIN reads at orientation.
   Tier `docs` (rule prose; the next re-measure re-checks it).
   **Accept:** the rule's own recipe runs on a clean tree at the repo root — `claude -p "Reply with
   the single word OK." --output-format stream-json --verbose`, assistant `usage` summed, `wc -c`
   over the set — and `assurance-posture.md`'s baseline figures equal that run's, command and numbers
   in the commit body.

8. **Landed teammate worktrees removed** — `git worktree list` holds 45 linked worktrees under
   `.scratch/worktrees/` past their close, which the user-level teammate law ends by removing worktrees
   + branches: `wt/reviewer-1..35` (each tip an ancestor of `main`), `wt/general-purpose-1..9` (every
   commit patch-equivalent on `main` by `git cherry`, save `d40fdba`, landed conflict-resolved as
   `37a398f`) and a detached `main-gate` (`d7b329a` ≡ `ee387e4`). 30 reviewer worktrees hold 35
   untracked review-probe paths alone and no tracked edit: test files under `tests/`, one
   `.reviewer27/` scratch dir, `reviewer34-neutralize.py`. Tier `data`
   (the landing proof re-validates each branch at removal, and is the last check: a deleted branch
   takes its reflog with it).
   **Accept:** each removal follows its own landing proof (ancestor, `git cherry` all `-`, or the
   named equivalent) and an inspection of its worktree's untracked files; then `git worktree list`
   names the primary tree alone, `git branch --list 'wt/*'` prints nothing, and
   `attempt/p009-audio-time-cut` stays (user ruling, `b906ce0`).

9. **Control-char screen and JSON-RPC reader property tests** — `assurance-posture.md`'s test-form
   ruling (user ruling 11-04) gives new contract predicates property-based tests, and the two sites
   where room audio's text meets repo code carry example locks alone: `tests/test_line_grammar.py`
   for the `_CONTROL_CHARS` sinks, `tests/test_translator.py` for `CodexTranslator._read_loop`.
   The reader assumes every JSON line is an object: its dispatch expression raises `TypeError` on a
   non-object line (`123`, `null`), which escapes the loop instead of being skipped (the expression
   evaluated alone, the loop unrun). Tier `kernel` (the terminal-injection guard, D-017; nothing
   downstream re-checks a sink).
   **Accept:** property-based tests, generator seed fixed in the test, drive arbitrary text through
   `emit_line`, `caption_body` and `drop_caption` — no C0/DEL/C1 character reaches a sink beyond
   `_DIM`/`_UNDIM`, and control-free text passes byte-identical — and arbitrary lines through
   `_read_loop` — a malformed or non-object line is skipped, a well-formed response still resolves
   its pending request, EOF still runs the cleanup; each property seen red by L-022 neutralization
   of the guard it covers.

10. **Gate refuses a rerun past an unclassified red** — `toolchain.md`'s step ledger lists the
    unclassified reds at every run's start, yet nothing stops a rerun to green past one, which
    `.agent/law/late.md`'s `Gate` counts only once its red sits classified in the ledger + the fix is
    queued. A refusal forces rulings of its own — the
    flake probe reruns an unchanged tree by definition, parallel `--only` runs share one ledger, and
    `tests/test_gate.py` reruns the gate inside one seed tree — so the refresh that built the ledger
    left it out. Tier `kernel` (a gate lock; nothing downstream re-checks it).
    **Accept:** a gate run on a tree that differs from an unclassified red's exits non-zero before
    any step, naming that red and the `--classify` command; a rerun on the red's own tree runs, and
    a green there classifies the red `flake` by itself; parallel `--only` runs never lose or
    interleave a row; every `tests/test_gate.py` seed still reddens; each firing on its planted
    input (L-022).

11. **Translator prompt payload accounted** — every translation turn sends ~10.5K input tokens
    (`tests/eval_translator_ab.py` screen, luna:low JA→EN p50 10,533 in / 10,240 cached; terra
    ~10.9K), where `translation-leg.md` prices a turn at ~180 in, the caption alone. Suspects: codex's
    base instructions and the catalog-owned tool schemas config cannot remove (`apply_patch`, the MCP
    readers, `collaboration.*`). The ~5.4 s fresh-thread bare-turn residual and the ~1.5 s warm turn
    stay unattributed, and a prompt the server must still read is the one untested lever on both.
    Tier `data` (a measurement; a config change it motivates = its own row).
    **Accept:** one turn's request under `RUST_LOG=trace` accounted to the token by component (base
    instructions, tool schemas, `developerInstructions`, history, caption), the ~180 figure restated
    against it, and each component a config or thread option can remove measured for latency
    through `tests/eval_translator_ab.py` (control vs trimmed arm), or recorded unremovable with
    its reason.

12. **Start-up stall with translation in GPU mode** — `tests/eval_playback_routing.py --e2e
    two-way --asr-device GPU --translate` puts the first utterance, played 3 s after `Listening`,
    behind a blocking span of `q=4.79-5.03s` (2 runs) where the same session without translation
    reads 1.52-1.75 s (2 runs) and a 30 s quiet lead-in reads 2.09 s (1 run): something codex does
    right after its start-up warm-up turn contends with the first GPU decodes. Inside the 8 s
    headroom, no `drop=`, start-up only on these runs; root cause unattributed (codex's own CPU, a
    shared core with the LID or OpenCL, or the warm-up turn's tail). Tier `data` (a measurement; a
    fix it motivates = its own row).
    **Accept:** the stall attributed by a discriminating run (e.g. the app-server's CPU over the
    first 10 s, or the warm-up moved before the GPU compile), then either a change that brings the
    first-play peak within 0.5 s of the no-translation run's on the same harness, or the cause
    recorded unremovable with its reason.

13. **Haas-ja-v1.0 screened on the GPU** — a Japanese ASR model released after the 10-18 GPU screen
    (`asr-pipeline.md` `## GPU mode`): third-intelligence/Haas-ja-v1.0, 615.8M NeMo transducer
    (encoder 608.9M, prediction network 3.9M), Apache-2.0, native token timing; its card reports
    the best open-model CER strict (6.12 % weighted) on asr-ja-bench v1.1, which holds SpeechBSD
    business dialogue and TEDxJP talks beside read speech, ahead of Whisper large-v3 — no
    whisper-ja-760M comparison. Its official runtime needs Triton + CUDA (flash-linear-attention
    in the prediction network) → no Intel path today. Trained partly on Common Voice 26 → the CV
    arm may overlap its training data. Tier `data` (a screen; integrating a winner = its own row).
    **Re-open (user ruling 11-05: queue for later):** the user funds it, or an OpenVINO / ONNX port
    of Haas appears.
    **Accept:** Haas runs on the Arc 140V through OpenVINO (exported encoder + a Triton-free
    prediction network), reproducing the card's FLEURS subset CER within 0.3 points through its
    `examples/evaluate_asr_ja_bench.py`; then scored with `tests/eval_asr_screen.py`'s inputs and
    metrics (fleurs, retention, long_form, cv; char + reading-level CER) against whisper-ja-760M
    on the GPU, decode cost per update and forced-runaway span recorded; verdict = adopt for GPU
    mode only on a reading-level win on the continuous-speech legs (retention, long-form) inside
    the 8 s capture headroom, else refused with its numbers.

14. **OpenVINO past 2026.4 re-qualified** — `pyproject.toml` caps `openvino` + `openvino-genai`
    `<2026.5` (user ruling 12-01): 2026.5.0 qualified on both layers yet decoded slower on the NPU
    at equal accuracy — live-path update p50 Japanese 0.507 → 0.565 s, English 0.461 → 0.608 s
    (max 0.615 → 1.149 s), turbo ~3× per decoded token (`openvino-accel.md` `## Wheel version`) —
    measured with the 1.38 compiler pin, the only pair that decodes whisper on this NPU. It also
    re-opened the GPU beam-search lever (`asr-pipeline.md`). Tier `data`: the replay goldens and
    the CER cells re-check every decode.
    **Re-open:** a newer OpenVINO release, or an NPU driver whose own compiler passes a cold whisper
    decode.
    **Accept:** the candidate wheels in a scratch venv per layer, empty private caches, the pin
    of that day (a cold whisper decode qualifies it, never a warm hit):
    both models decode on NPU + GPU on both layers (the `long` golden matches, turbo decodes
    English); `tests/eval_asr_screen.py` (`--arms fleurs,retention` for 760M, `fleurs,envac` for
    turbo, NPU + GPU) against the capped wheels' run gives NPU retention byte-identical and no NPU
    char-CER cell (FLEURS ja + en, retention, `envac`) worse by more than 0.001; speed, anchored to
    the regression the cap answers (6 rotations cannot resolve 0.02 s: the 2026.4.1 bump read
    CI upper bounds +0.03-0.08 s on 10 rotations): a paired per-call 760M NPU A/B (6 rotations in
    ABBA order × 12 calls on 5 / 12 / 25 s retention prefixes, bootstrap 95 % CI of the median
    candidate − capped) gives at 12 s and 25 s a median <= +0.02 s with the CI upper bound below the
    median of 2026.5.0 there (+0.061 / +0.127 s), and turbo's `envac` update p50 stays within
    +0.02 s of the capped wheels' (2026.5.0: +0.147 s); any cell failing keeps the cap → the cap
    moves, `cache/NPU` is refreshed on the user's command (container compile), and the GPU beam
    lever becomes its own row.

15. **Template copies leave the format step** — `pyproject.toml`'s `extend-exclude` skips `CLAUDE.md`
    since "a block it carries must never redden a gate the repo is forbidden to fix", while the other
    Markdown template copies ride `ruff-format`: `.agent/law/*.md`, which now holds text `CLAUDE.md`
    held, and `.claude/agents/*.md`. No copy carries a fenced python block today, so the step is
    green. An exclusion changes what the step grades, so it stayed out of the refresh that step graded
    (`toolchain.md` names the interim). Tier `data`: a misformatted block reddens the gate at the
    refresh that brings it.
    **Accept:** the exclusion, its comment and `toolchain.md`'s paragraph cover all three;
    `test_the_upstream_files_stay_out_of_the_format_step` plants a misformatted python block in one
    file of each: red on today's exclusion, green on the new one, its `doc.md` twin red on both
    (L-022).

16. **Driver-farm pointers name the OpenVINO doc** — the user-level instruction file names no farm
    dir and no device-selection law; it links the OpenVINO doc that holds both. Nine pointers still
    name that file as their home: `toolchain.md` (the prelude paragraph + the cite-by-scope ruling),
    `openvino-accel.md` (its opening + the prelude block), the docstrings of `replay.py`,
    `tests/eval_asr_screen.py`, `tests/eval_retention.py`, `tests/build_vac_trace.py` and
    `tests/build_caption_trace.py`. Tier `docs` (a reader reaches the doc one hop later).
    **Accept:** each of the nine names the user-level OpenVINO doc, by scope and never by path
    (`toolchain.md`), and `rg --hidden -n 'user-level' .claude/rules replay.py tests` leaves no hit
    that places the farm dir or the device law in the instruction file.
