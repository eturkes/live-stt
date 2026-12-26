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
   **Accuracy pre-screen passed** (whisper-ja-760M, public audio, OpenVINO CPU on Colab, reading | char CER, beams 4 against
   greedy's GPU record): retention 0.0117 | 0.0463 vs 0.0137 | 0.0523, narration §01+§03 0.0460 | 0.2185 vs 0.0500 | 0.2203,
   0 loops. A small gain (3 of 1,535 + 10 of 2,502 kana), greedy on the CPU not run (GPU = NPU at reading level) → the GPU
   run decides. Loads the GPU → the user says when (12-25: "I will tell you when"). Tier `data` (a screen; shipping it = the same row's verdict).
   **Accept:** `tests/eval_asr_screen.py --num-beams` 2 and 4 against greedy on the GPU, its Japanese legs + `envac`,
   whisper-ja-760M and turbo, loops counted (`caption_defect`), since beams drop the
   repetition penalty: beams ship in GPU mode only on a reading-level win on both continuous legs with no
   loop more and update p90 inside the 1 s cadence, else refused with the numbers.

7. **Speech the detector misses at the microphone** — a quiet talker right after a loud one is not heard: the gain follows
   the loudest tenth of the last 10 s, and silero's recurrent state holds a quiet voice under the threshold at the right gain
   too. **The loss** = gpt-6.3-astra's words in every stretch of 1 s or more the shipped detector leaves closed, four
   `--save-audio` microphone meetings, 253 min, 247 stretches: 18.9 | 0.4 | 6.2 | 1.7 % of the characters published → over the 1 % bar
   in three. **The candidates** on the same audio: the share of the missed characters whose stretch opens, then
   whisper-ja-760M's text (whole segments, OpenVINO CPU) at each place where a rule differs from the shipped one by 0.6 s or more (chains past 60 s
   left out), in reading-level edits against astra's:

   | rule | opens | places | edits, shipped → rule | nearer / further | captions on 21 min of room sound (shipped 4) |
   | --- | --- | --- | --- | --- | --- |
   | H3: `VAD_LEVEL_WINDOW_S` 10 → 3 | 55 % | 215 | 10,482 → 9,784 (−698, 95 % by place 430-977) | 120 / 58 | 4 |
   | G3: H3 + the state restarted after 2 s closed at a gain over 1, its last 1 s heard again | 79 % | 260 | 12,264 → 11,517 (−747, 447-1,051) | 143 / 74 | 19 |

   Both leave every window of the 21 pinned clips as it is (goldens + retention CER 0.0532 by construction). Refused before
   whisper: a restart led by silence (opens on noise), a restart whatever the gain (5-13 pins move), a second detector (pins
   move, twice the cost). H3 = the recommendation: the gain of G3 without its captions on noise.
   Tier `kernel`; the microphone's leveling is a user ruling (10-09) → the shape waits on his.
   **Accept:** the ruled shape ships with the pinned clips' segments and retention CER 0.0532 unmoved, `tests/eval_playback_silence.py`
   no worse, `tests/lid_census.json` regenerated on his word (the FLEURS cut moves, as on 10-09) at 0 false routes at 2 s; or
   the user leaves the rule and the row closes refused.
