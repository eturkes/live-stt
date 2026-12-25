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
   mode), 11 (`--playback` in a real call), 12 + 13 (`--level best`, `--level medium` in the room) and a multi-hour soak. No tier applies: the row ships
   nothing, and a defect it finds becomes its own row with its own tier.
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

3. **Python 3.15 interpreter** — `.python-version` pins `3.14` while CPython 3.15 is the latest
   release: onnxruntime publishes no cp315 wheel at its latest release (1.32.0); sherpa-onnx only from 2.0, a major
   version past the lock's 1.13. Tier `data`: the full gate re-checks the
   interpreter at every commit, the whisper replay goldens and retention CER on demand.
   **Accept:** every package in `uv.lock` resolves a cp315 wheel → `.python-version` 3.15, `.venv`
   re-synced, `tests/fetch_fleurs_parallel.py` rerun so its Python stamp re-qualifies on a
   byte-identical rebuild, the full gate green under the accelerator prelude with zero skips,
   retention CER 0.0532 re-derived on the NPU.

4. **Export recipe at the latest transformers** — `models/README.md`'s whisper-ja-760M export pins
   `transformers==4.57.6` under Python 3.15. optimum-intel 2.4.1 (the latest) caps
   `transformers<5.16` against transformers 5.27.1; under optimum-intel 2.2.0's cap (`<5.6`) the
   newest admitted, 5.5.4, exported a model whose retention hypothesis differs from the shipped
   weights' by one inserted `。` (CER 0.0532 either way). The pinned recipe decodes
   byte-identically to the shipped weights on 150 + 150 FLEURS clips and on retention. Tier `data`:
   the export serves no run until its decode compares byte-identical to the shipped weights'.
   **Accept:** an optimum-intel release admitting the latest transformers moves `transformers==`
   once an export under the moved pin into scratch, run through
   `tests/eval_asr_screen.py --arms fleurs,retention --device NPU` (private `OPENVINO_CACHE_DIR`),
   decodes every hypothesis byte-identically to the shipped weights; any differing hypothesis → a
   re-export ruling for the user with the D-016 JA legs re-measured.

5. **Cloud hearing beside the local recogniser** — `--level best` (gpt-6.3-astra in the cloud) and
   `--level medium` (Cohere Transcribe 2.0 on this machine's GPU, user ruling 12-25) are built + locked
   (`levels.md`); each owes one run of the real thing. Best: two runs void so far, the audio lost to the
   laptop's power cut (`openvino-accel.md`). Medium: never ran on the GPU; the user says when (12-25: "I
   will tell you when"). Tier `kernel`.
   **Accept, Best:** `tests/eval_levels.py` exits 0, started under 63 °C with no other heavy job (both legs: `drop` 0, a
   `TGT` per `SRC`, reading CER within 0.005 of astra's clip record — narration 0.0412, FLEURS-ja 0.0167 — English
   no worse than turbo's 0.0247, settled → `TGT` p50 <= 4 s, p90 <= 6 s).
   **Accept, Medium:** `tests/eval_levels.py --level medium` exits 0 under the same conditions, over the same legs, CER
   within 0.005 of Cohere's record on the same pieces (narration 0.0484, FLEURS-ja 0.0192), whisper's NPU update p90
   inside its 1 s cadence beside it. A miss on latency → `FRAME_STEP` + a warm-up of each padded length first,
   then the fallback build `levels.md` names; a miss that stands → the level goes back to the user.

6. **Beam search on the GPU** — openvino-genai decodes `num_beams=2` on the GPU from 2026.5.0,
   timestamps on and off (invocation alone; the NPU still raises, and `repetition_penalty` is forbidden
   beside beams), so GPU mode's one refused lever can be measured (`asr-pipeline.md` `## GPU mode`).
   Loads the GPU → the user says when
   (12-25: "I will tell you when"). Tier `data` (a screen; shipping it = the same row's verdict).
   **Accept:** `tests/eval_asr_screen.py`'s Japanese legs + `envac` on the GPU with `num_beams` 2 and 4
   against greedy, whisper-ja-760M and turbo, loops counted (`caption_defect`), since beams drop the
   repetition penalty: beams ship in GPU mode only on a reading-level win on both continuous legs with no
   loop more and update p90 inside the 1 s cadence, else refused with the numbers.

7. **A failure under --save-log shows on no screen** — `--save-log` (and `2> file`) moves every log
   line off the terminal, and `emit_note` skips stdout because "the logger already carries the same event
   there" → the power cut, translation off/on and hearing off/on reach the log alone; README's rehearsal
   command carries that flag. Also mute: up to 30 s of drain after Ctrl+C, where a second Ctrl+C kills the
   last lines. Tier `kernel`.
   **Accept:** with stdout a terminal and stderr elsewhere, each of those events prints one `-- …` line on
   the screen, once per transition; both on one terminal, or stdout redirected → today's bytes; a drain
   past 2 s says so on the terminal.

8. **Translation that fails at startup stays off** — `run_session` drops a `CodexTranslator` whose
   `start()` returned False, so a network that comes up a minute later never translates, while the hearers
   beside it recover and D-011's recovery holds for the whole session. Tier `kernel`.
   **Accept:** startup fails with codex present → the leg stays, the first captions are source-only, and the
   leg translates once codex answers; codex missing → source-only for the session, no recovery attempt.

9. **Best refuses a piece that holds both languages** — `heard_lines` under `--two-way` calls a line
   Japanese or English as a whole: gpt-6.3-astra's right answer to one clip with "See you tomorrow. また
   明日。" was refused 2 of 2, and so are "What is 症例数?" → "症例数とは何ですか?" and "OpenVINO GPU設定" →
   "OpenVINO GPU settings". Each refusal costs a second turn, two strikes and the local text. Tier `kernel`.
   **Accept:** those three pairs and every pair accepted today pass; a pair with both lines in one language
   (either) is still refused.

10. **English words fill the glossary under --two-way** — every published line feeds `observe_ja`, whose
    latin term rule exists for loanwords inside Japanese: six English sentences put `plan, team, the, is` in the
    translator's brief, evicting real terms and rotating the thread. Tier `kernel`.
    **Accept:** an English line changes neither the terms nor their lease, at every level; Japanese lines
    with loanwords learn as today.

11. **A muted or dead microphone looks like a quiet room** — a muted source delivers zeros and a stream
    that stopped delivers nothing; both leave the screen blank, and the recording too. Tier `kernel`.
    **Accept:** 3 s without a callback, or 3 s of audio under one 16-bit step from a microphone, is named
    once, its end once; `--playback` (zeros between sounds are normal) names the missing callback alone.

12. **Time-sensitive tests** — on a starved machine
    `test_no_line_waits_past_the_deadline_of_its_own_piece` reddened with the code it guards intact (bound
    at 1.8 times the real wait). A reading of all 1,788 tests found 20 more whose margin is under
    25x, and five that a slow machine turns green without their property. Tier `data`.
    **Accept:** each of those keeps its property, red under its neutralization, with no bound within 25x of the
    healthy time in either direction, or an event in place of the clock.

13. **Medium after a slow decode, a long piece and in the report** — reviewer-2's red reproducers on
    `690fac5`: a decode that never returns holds the interpreter's exit and is reported as an audio fault after
    15 s; an answer 12-13 s after its piece settled clears the strikes, so a too slow GPU costs every line its
    deadline for good; a backoff left over from an old recovery blocks the next one; a slow load leaves no wait
    before the next; a clip past 29.7 s can run past the decoder's 512 positions; a piece past 35 s costs two
    strikes; `session_report.py` drops every translation of a `medium` session; `eval_levels.py` reaches the GPU
    without naming the OpenCL vendors and does not grade the NPU's p90. Best: a clip past ~25 s outlasts the fixed
    stall bound. Tier `kernel`.
    **Accept:** each reproducer green, red under its neutralization; Local + Best otherwise unchanged; the
    documents say what the code does.
