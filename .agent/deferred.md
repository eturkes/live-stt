# live-stt — deferral queue

The funding menu, read on demand. Unattached → `.agent/spec.md` stays the sole attached state, and
its `Tasks` = one open `- [ ]` row per row below, same rank and title, then the pointer here. Rank =
funding order. Acceptance is written at deferral time while the evidence is fresh, and the funded row
is that unit's whole contract (`assurance-posture.md`). A `steered/maintain.md` Queue body names
the rows it funds, and the `auto/maintain.md` Queue body funds every row in rank order; closing a
row deletes it from this file and from `.agent/spec.md`'s `Tasks` in one
commit. `tests/test_law_consistency.py` locks that pairing and rejects naming a row by `rank N`
anywhere else, since a rank retargets onto a different unit the moment an earlier row dies.

1. **Live-mic validation pass** — user-only (L-004): M14's `_respawn` arm and the SIGHUP shutdown have
   never met a mic (`_probe`, the degrade marker and the stale skip have); standing debt = `live-smoke.md` items 1,
   3, 4 (latency feel), 7 (Ctrl+C mid-decode), 8 (`-o`), 9 (the empty room), 10 (GPU
   mode), 11 (headphones plugged in mid-call), 12 + 13 (`--level best`, `--level medium` in the room), 14 (a silent microphone)
   and the memory of a multi-hour soak. No tier applies: the row ships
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
   laptop's power cut (`openvino-accel.md`). Medium: never ran on the GPU. The user names the time of both (12-25: "I
   will tell you when"). Its speed there is a guess, and the likely causes of a slow decode are already coded as arms.
   Tier `kernel`.
   **Accept, Best:** `tests/eval_levels.py` exits 0 (2 = void, the power cut), started under 63 °C with no other heavy job (both legs: `drop` 0, a
   `TGT` per `SRC`, reading CER within 0.005 of astra's clip record — narration 0.0412, FLEURS-ja 0.0167 — English
   no worse than turbo's 0.0247, settled → `TGT` p50 <= 4 s, p90 <= 6 s).
   **Accept, Medium:** first `tests/eval_cohere_gpu.py` (~6 min): each arm it calls `ships` goes into
   `cohere_asr.py`, one whose text differs from the CPU's stays out; then `tests/eval_levels.py --level medium` exits 0 under the same conditions, over the same legs, CER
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

7. **Heat sensor named by its number** — `tests/eval_power_cut.py` read `thermal_zone1` as SEN1; since the boot
   of 12-26 that zone is `INT3400`, a constant 20 °C, and SEN1 is `thermal_zone2`: the kernel numbers the zones
   anew at each boot. The void verdicts of `eval_levels.py` + `eval_cohere_gpu.py` read the power limit and
   stand; the temperature they record and "started under 63 °C" (the row above on cloud hearing) were blind. Tier `data`.
   **Accept:** the reading comes from the zone whose `type` is SEN1 whatever its number (a test with SEN1 at
   three places, red on the numbered path), agrees with that zone on this machine, and no rule names a zone by number.

8. **Speech the detector misses at the microphone** — silero's recurrent state after loud speech holds a quiet
   talker under the threshold at the right gain (found on `--playback`, where a silence now offers the moment to
   restart it): behind 30 s of −60 dBFS room noise at the microphone's gain, one of three quiet clips keeps 7 windows
   over the threshold against 65 from a clean state. A room never falls silent, so the playback rule cannot act there. What it
   costs is unmeasured: the meetings recorded at the microphone keep the detector closed for 6-39 % of their time.
   Tier `kernel`; the microphone's leveling is a user ruling → a change of it goes to the user.
   **Accept:** every stretch of 1 s or more that the shipped detector leaves closed in at least three
   `--save-audio` microphone meetings goes to gpt-6.3-astra; the words it hears there, as a share of the
   characters published, are the size of the loss. Under 1 % → refused with the number. Over it → a restart of
   the state inside long closed stretches is measured on the same audio, and it ships on the user's ruling only
   where it recovers those words with the pinned clips' segments and retention CER 0.0532 unmoved.
