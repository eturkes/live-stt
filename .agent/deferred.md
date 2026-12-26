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

2. **Python 3.15 interpreter** — `.python-version` pins `3.14` while CPython 3.15 is the latest
   release: onnxruntime publishes no cp315 wheel at its latest release (1.32.0); sherpa-onnx only from 2.0, a major
   version past the lock's 1.13. Tier `data`: the full gate re-checks the
   interpreter at every commit, the whisper replay goldens and retention CER on demand.
   **Accept:** every package in `uv.lock` resolves a cp315 wheel → `.python-version` 3.15, `.venv`
   re-synced, `tests/fetch_fleurs_parallel.py` rerun so its Python stamp re-qualifies on a
   byte-identical rebuild, the full gate green under the accelerator prelude with zero skips,
   retention CER 0.0532 re-derived on the NPU.

3. **Export recipe at the latest transformers** — `models/README.md`'s whisper-ja-760M export pins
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

4. **Cloud hearing beside the local recogniser** — `--level best` (gpt-6.3-astra in the cloud) and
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

5. **Beam search on the GPU** — openvino-genai decodes `num_beams=2` on the GPU from 2026.5.0,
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

6. **Level trials that grade the machine** — two trials of `levels.md` answer another question than their bars ask.
   `eval_levels.py`'s bilingual leg joins FLEURS clips as recorded: 27 of 30 Japanese ones lie at −13..−24 dBFS (window-RMS p90),
   24 of 30 English ones at −45..−64, 1.5 s of exact zeros between. The detector follows the loud one: of 253 s of English
   speech (each clip alone) it opens 146 s at a 10 s level history, 212 s at 3 s → Best's run read English CER 0.4641 against
   a bar of 0.0247 taken from whole clips, heads and whole clips missing. `eval_cohere_gpu.py` runs
   each arm once: the same arm run twice differs by 7-22 % with the machine's heat, against a margin of 5 % → 3 of 3 runs void; no wait
   for one board temperature mends it (the idle board reads 54 °C one hour and 60 °C the next).
   Tier `data`.
   **Accept:** the leg brings every clip to one loudness (the detector's own target), references, bars and gaps unmoved; the GPU arms
   run in rounds, there and back, each judged on its mean saving over the rounds with that mean's error, the margin unmoved, an unresolved one void; both red without the change.
