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
   mode), 11 (`--playback` in a real call), 12 (`--level best` in the room) and a multi-hour soak. No tier applies: the row ships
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

5. **Cloud hearing beside the local recogniser** — Medium of D-009 is unbuilt, Best is built
   (`--level best`, `levels.md`) with one check owed. **Medium's hearer = the user's pick, recommended: Cohere
   Transcribe 2.0 on this machine's GPU**, then terra (2 serious errors on 24 meeting pieces against 9
   today, −33 % distance to astra's text; free, no account, no uplink), over the same `SecondHearer` slot, its
   backend returning the source line alone. Its latency + load here are unmeasured → at a time the user
   names; the hosted model (~$0.09 per hour of audio, API key) spares the GPU. Tier `kernel`.
   **Accept, Best:** `tests/eval_levels.py` exits 0 on a quiet machine (both legs: `drop` 0, a `TGT` per `SRC`, reading
   CER within 0.005 of astra's clip record — narration 0.0412, FLEURS-ja 0.0167 — English no worse than
   turbo's 0.0247, settled → `TGT` p50 <= 4 s, p90 <= 6 s). Measured so far under a foreign load of 11-13 on
   8 cores: latency 2.66 | 3.39 s, 71 of 71 pieces, the CER void (audio lost to the row below).
   **Accept, Medium:** a `--level medium`; with Local + Best byte-identical; on, over the same legs: a `TGT` per
   `SRC`, reading CER within 0.005 of Cohere's clip record (0.0651), p50 <= 4 s, p90 <= 6 s, the GPU decode
   keeping up beside whisper on the NPU; a hearer that dies or lags → the local text inside the deadline;
   red-first tests per failure path; README + `live-smoke.md` name it.

6. **NPU decodes stall under full CPU load** — while other processes hold all 8 cores (load 11-14), single
   whisper decodes on the NPU take 14-43 s where 0.75 s is normal, 1-3 per 90 s of plain `decode_segments`
   calls, no other NPU client: the NPU sits at 650 MHz (950+ otherwise), `npu_busy_time_us` at 100 % throughout.
   Live, each one outlasts the 8 s headroom: 116-215 s of a 7 min session lost. `Intent` calls the NPU setup the
   "multitasking mode" → this is that mode failing. Unknown: the cause (shared power limit, memory
   bandwidth, a starved host thread), whether OpenVINO 2026.4.1 did it too, whether one free core is enough.
   Tier `kernel`.
   **Accept:** a committed reproducer (NPU decode loop beside N busy-loop processes, N 0-8) names the load at
   which stalls start and separates the candidate causes; then either a mitigation inside live-stt's reach
   holds the longest decode under 3.5 s at that load, or README + `live-smoke.md` name the limit.

7. **Beam search on the GPU** — openvino-genai decodes `num_beams=2` on the GPU from 2026.5.0,
   timestamps on and off (invocation alone; the NPU still raises, and `repetition_penalty` is forbidden
   beside beams), so GPU mode's one refused lever can be measured (`asr-pipeline.md` `## GPU mode`).
   Loads the GPU → at a time
   the user names. Tier `data` (a screen; shipping it = the same row's verdict).
   **Accept:** `tests/eval_asr_screen.py`'s Japanese legs + `envac` on the GPU with `num_beams` 2 and 4
   against greedy, whisper-ja-760M and turbo, loops counted (`caption_defect`), since beams drop the
   repetition penalty: beams ship in GPU mode only on a reading-level win on both continuous legs with no
   loop more and update p90 inside the 1 s cadence, else refused with the numbers.
