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
   mode), 11 (`--playback` in a real call) and a multi-hour soak. No tier applies: the row ships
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

5. **Haas-ja-v1.0 judged on the user's own recordings** — Haas lost GPU mode's screen on the
   long-form narration alone (0.0739 vs 760M's 0.0500 reading level, one character's name carrying a
   third of the gap) while it won FLEURS, CV8 and the retention probe (`asr-pipeline.md` `## GPU
   mode`). No scored leg holds what the tool is used for, live Japanese meetings, and the narration is
   a 1930s children's story read by one voice → the refusal rests on the leg furthest from use. v1.0
   over v1.5: the one that keeps the retention probe through the shipped VAC path. Tier `data` (a
   screen; integration = its own row behind the user's ruling).
   **Accept:** at least 60 min of Japanese speech from at least 3 of the user's `--save-audio`
   recordings, nothing leaving the machine but the text a judge reads, no recording's words in git;
   both models run on the GPU through the shipped VAC path on the same spans, rule fixed before the
   first run: (1) blind reading of a seeded sample of at least 100 reading-level disagreements, sides
   shuffled, context shown → which side is the likelier speech, or a tie; sign test; (2) distance of
   each side to a recogniser of neither family (Cohere Transcribe) over whole VAD cuts, per
   recording; (3) speech one side drops whole, counted per side. Haas wins (1) at p < 0.05, wins (2) on
   most recordings and drops no more speech → the integration row + the adoption question to the user;
   else the refusal stands with these numbers.

6. **Cloud hearing beside the local recogniser** — the user's own meetings show whisper-ja-760M
   mishearing the content words that gpt-6.3-astra hears through the ChatGPT subscription
   (`asr-pipeline.md` `## Cloud hearing`: blind 47 to 3, half the FLEURS errors), at ~2 s more per
   translated piece and no partials. **Owed by the user:** the shape, since it changes the product:
   stay local | local captions as today with each settled piece's audio sent to one astra turn
   that returns the heard Japanese + its English, local text + today's text turn on any failure
   (recommended) | a keyed streaming API. `.agent/spec.md` `Intent` still reads `no cloud fallback
   ever` → the ruling rewrites that line with it. Tier `kernel` (decides what is published).
   **Accept (the recommended shape):** a default-off flag; with it off the process is byte-identical
   in behaviour (replay goldens + suite); on, over the long-form sections through the real worker
   and app-server: a `TGT` per `SRC`, reading-level CER of the heard Japanese within 0.005 of the clip
   record (0.0412), piece settled → `TGT` p50 <= 4 s, p90 <= 6 s; a cut uplink (`translation-leg.md`'s
   network-namespace recipe) loses no `SRC` line and falls back within one turn timeout; every
   failure path locked by a red-first test; README + `live-smoke.md` name the flag.

7. **Recovery budget against a long network outage** — `TRANSLATE_MAX_RECOVERIES`=5 is per session and
   never refunded, so an outage past ~3.5 min (45 s of strikes, 5 probes of 16 s, waits 5 + 10 + 20 +
   40 s: arithmetic, not a run) or a few short ones switch translation off until live-stt restarts,
   although the first probe after the uplink returns recovers in under 3 s
   (`translation-leg.md`, 48 of 48). The live session of 12-24 met such an outage and spent 2 of its 5
   in ~50 s. **User ruling 12-24:** keep trying for the whole session, the wait doubling up to a 60 s ceiling
   and back to 5 s after a recovery, a missing codex binary still final. Tier `kernel` (degrade contract).
   **Accept:** red-first tests: a leg failing more than 5 times recovers once a turn succeeds; the wait
   never passes the ceiling and resets on recovery; the missing-binary and shutdown latches hold; on
   the real app-server in the network-namespace recipe a 5 min outage → a `TGT` within 65 s of the
   uplink's return; README's two constants + `translation-leg.md` + the `Decisions` line say the same.

8. **Beam search on the GPU** — openvino-genai decodes `num_beams=2` on the GPU from 2026.5.0,
   timestamps on and off (invocation alone; the NPU still raises, and `repetition_penalty` is forbidden
   beside beams), so GPU mode's one refused lever can be measured (`asr-pipeline.md` `## GPU mode`).
   Tier `data` (a screen; shipping it = the same row's verdict).
   **Accept:** `tests/eval_asr_screen.py`'s Japanese legs + `envac` on the GPU with `num_beams` 2 and 4
   against greedy, whisper-ja-760M and turbo, loops counted (`caption_defect`), since beams drop the
   repetition penalty: beams ship in GPU mode only on a reading-level win on both continuous legs with no
   loop more and update p90 inside the 1 s cadence, else refused with the numbers.
